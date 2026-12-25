use std::io::Write;
use std::process::ExitCode;
use std::str::FromStr;

use burn::prelude::*;
use luffy::data::CharData;
use luffy::lang::interp::Interpreter;
use luffy::lang::parser;
use luffy::model::TinyGptConfig;
use luffy::train::{TrainConfig, generate, train};

const USAGE: &str = "\
luffy (prototype) - run Luffy programs and train a tiny character-level language model

USAGE:
    luffy run FILE
    luffy train [OPTIONS]

OPTIONS:
    FILE             Luffy source file to run
    --data PATH      Plain-text training corpus (default: data/tinyshakespeare.txt)
    --device NAME    auto, cuda or flex (default: auto)
    --steps N        Optimizer steps (default: 3000)
    --batch N        Batch size (default: 32)
    --block N        Context length in characters (default: 128)
    --dim N          Model width (default: 128)
    --heads N        Attention heads (default: 4)
    --layers N       Transformer blocks (default: 4)
    --lr F           Learning rate (default: 0.001)
    --seed N         Random seed (default: 1337)
    --sample N       Characters to generate after training (default: 400)
    --checkpoint-dir DIR  Folder for checkpoints (default: checkpoints)
    --save-every N   Save a checkpoint every N steps; 0 turns saving off (default: 500)
    --resume DIR     Load model and optimizer state from DIR, then keep training
    -h, --help       Show this help
";

struct Args {
    data: String,
    device: String,
    steps: usize,
    batch: usize,
    block: usize,
    dim: usize,
    heads: usize,
    layers: usize,
    lr: f64,
    seed: u64,
    sample: usize,
    checkpoint_dir: String,
    save_every: usize,
    resume: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            data: "data/tinyshakespeare.txt".to_string(),
            device: "auto".to_string(),
            steps: 3000,
            batch: 32,
            block: 128,
            dim: 128,
            heads: 4,
            layers: 4,
            lr: 1e-3,
            seed: 1337,
            sample: 400,
            checkpoint_dir: "checkpoints".to_string(),
            save_every: 500,
            resume: None,
        }
    }
}

fn next_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_flag<T: FromStr>(value: &str, flag: &str) -> Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| format!("invalid value '{value}' for {flag}"))
}

fn parse_train_args(mut it: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut args = Args::default();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--data" => args.data = next_value(&mut it, "--data")?,
            "--device" => args.device = next_value(&mut it, "--device")?,
            "--steps" => args.steps = parse_flag(&next_value(&mut it, "--steps")?, "--steps")?,
            "--batch" => args.batch = parse_flag(&next_value(&mut it, "--batch")?, "--batch")?,
            "--block" => args.block = parse_flag(&next_value(&mut it, "--block")?, "--block")?,
            "--dim" => args.dim = parse_flag(&next_value(&mut it, "--dim")?, "--dim")?,
            "--heads" => args.heads = parse_flag(&next_value(&mut it, "--heads")?, "--heads")?,
            "--layers" => args.layers = parse_flag(&next_value(&mut it, "--layers")?, "--layers")?,
            "--lr" => args.lr = parse_flag(&next_value(&mut it, "--lr")?, "--lr")?,
            "--seed" => args.seed = parse_flag(&next_value(&mut it, "--seed")?, "--seed")?,
            "--sample" => args.sample = parse_flag(&next_value(&mut it, "--sample")?, "--sample")?,
            "--checkpoint-dir" => args.checkpoint_dir = next_value(&mut it, "--checkpoint-dir")?,
            "--save-every" => {
                args.save_every = parse_flag(&next_value(&mut it, "--save-every")?, "--save-every")?
            }
            "--resume" => args.resume = Some(next_value(&mut it, "--resume")?),
            other => return Err(format!("unknown option '{other}' (try --help)")),
        }
    }
    Ok(args)
}

fn select_device(name: &str) -> Result<Device, String> {
    match name {
        "auto" => Ok(Device::default()),
        "cuda" => Ok(Device::cuda(0)),
        "flex" => Ok(Device::flex()),
        other => Err(format!(
            "unknown device '{other}' (expected auto, cuda or flex)"
        )),
    }
}

fn run_training(args: Args) -> Result<(), String> {
    let text = std::fs::read_to_string(&args.data)
        .map_err(|err| format!("could not read dataset '{}': {err}", args.data))?;
    let data = CharData::from_text(&text);
    if data.len() <= args.block + 1 {
        return Err(format!(
            "dataset is too small ({} tokens) for --block {}",
            data.len(),
            args.block
        ));
    }
    let device = select_device(&args.device)?;
    let train_device = device.clone().autodiff();
    train_device.seed(args.seed);

    let model_config = TinyGptConfig::new(data.vocab_size(), args.dim)
        .with_n_heads(args.heads)
        .with_n_layers(args.layers)
        .with_block_size(args.block);
    let model = model_config.init(&train_device);
    println!(
        "luffy prototype: device={} vocab={} dim={} heads={} layers={} block={} params={}",
        args.device,
        data.vocab_size(),
        args.dim,
        args.heads,
        args.layers,
        args.block,
        model.num_params()
    );

    let config = TrainConfig {
        steps: args.steps,
        batch_size: args.batch,
        learning_rate: args.lr,
        seed: args.seed,
        checkpoint_dir: if args.save_every == 0 {
            None
        } else {
            Some(std::path::PathBuf::from(&args.checkpoint_dir))
        },
        checkpoint_every: args.save_every,
        resume_from: args.resume.as_deref().map(std::path::PathBuf::from),
        ..TrainConfig::default()
    };
    let (model, history) = train(model, &data, &config, &device)?;

    let first = history.train_losses.first().map_or(f32::NAN, |e| e.1);
    let last = history.train_losses.last().map_or(f32::NAN, |e| e.1);
    println!(
        "done: {} steps in {:.1}s, train loss {:.4} -> {:.4}",
        args.steps,
        history.elapsed.as_secs_f32(),
        first,
        last
    );
    if let Some((step, value)) = history.eval_losses.last() {
        println!("validation loss at step {step}: {value:.4}");
    }

    let prompts = ["", &text.chars().take(16).collect::<String>()];
    for prompt in prompts {
        let sample = generate(
            &model,
            &data,
            prompt,
            args.sample,
            0.8,
            args.seed ^ 0xA11CE,
            &device,
        );
        println!("\n--- sample (prompt: {prompt:?}) ---\n{sample}");
    }
    Ok(())
}

fn run_train(args: impl Iterator<Item = String>) -> ExitCode {
    match parse_train_args(args).and_then(run_training) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            eprintln!("try 'luffy train --help'");
            ExitCode::FAILURE
        }
    }
}

fn run_program(mut args: impl Iterator<Item = String>) -> ExitCode {
    let Some(path) = args.next() else {
        eprintln!("error: missing FILE for 'luffy run'");
        eprintln!("usage: luffy run FILE");
        return ExitCode::FAILURE;
    };
    if let Some(extra) = args.next() {
        eprintln!("error: unexpected argument '{extra}'");
        eprintln!("usage: luffy run FILE");
        return ExitCode::FAILURE;
    }
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("error: could not read '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };
    let program = match parser::parse(&source) {
        Ok(program) => program,
        Err(err) => {
            eprintln!("{}", err.render(&source));
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = luffy::types::check_compile_time(&program) {
        eprintln!("{}", err.with_default_suggestion().render(&source));
        return ExitCode::FAILURE;
    }
    let mut interpreter = Interpreter::new();
    let result = interpreter.execute(&program);
    print!("{}", interpreter.output());
    let _ = std::io::stdout().flush();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{}", err.with_default_suggestion().render(&source));
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    if std::env::args().any(|a| a == "-h" || a == "--help" || a == "help") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("run") => run_program(args),
        Some("train") => run_train(args),
        Some(first) if first.starts_with('-') => {
            run_train(std::iter::once(first.to_string()).chain(args))
        }
        Some(other) => {
            eprintln!("error: unknown command '{other}' (try --help)");
            ExitCode::FAILURE
        }
        None => run_train(args),
    }
}
