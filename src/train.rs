use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::{CrossEntropyLoss, CrossEntropyLossConfig};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::Int;
use burn::tensor::activation::softmax;

use crate::data::CharData;
use crate::model::TinyGpt;
use crate::rng::Rng;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub log_every: usize,
    pub eval_every: usize,
    pub eval_batches: usize,
    /// Folder for checkpoints. `None` turns saving off.
    pub checkpoint_dir: Option<PathBuf>,
    /// Save a checkpoint after every N steps. `0` turns saving off.
    pub checkpoint_every: usize,
    /// Load model and optimizer state from this folder before training.
    pub resume_from: Option<PathBuf>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 3000,
            batch_size: 32,
            learning_rate: 1e-3,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 1337,
            log_every: 50,
            eval_every: 250,
            eval_batches: 4,
            checkpoint_dir: Some(PathBuf::from("checkpoints")),
            checkpoint_every: 500,
            resume_from: None,
        }
    }
}

pub const MODEL_CHECKPOINT_FILE: &str = "model.bpk";
pub const OPTIMIZER_CHECKPOINT_FILE: &str = "optimizer.bpk";

/// Save the model weights and the optimizer state as burnpack files in `dir`.
pub fn save_checkpoint(
    model: &TinyGpt,
    optimizer: &ModuleOptimizer,
    dir: &Path,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|err| {
        format!(
            "could not create checkpoint folder '{}': {err}",
            dir.display()
        )
    })?;
    model
        .clone()
        .into_record()
        .save(dir.join(MODEL_CHECKPOINT_FILE))
        .map_err(|err| format!("could not save model checkpoint: {err}"))?;
    optimizer
        .save(dir.join(OPTIMIZER_CHECKPOINT_FILE))
        .map_err(|err| format!("could not save optimizer checkpoint: {err}"))?;
    Ok(())
}

/// Load the model weights and the optimizer state from `dir`.
pub fn load_checkpoint(
    model: TinyGpt,
    optimizer: ModuleOptimizer,
    dir: &Path,
) -> Result<(TinyGpt, ModuleOptimizer), String> {
    let record = ModuleRecord::load(dir.join(MODEL_CHECKPOINT_FILE))
        .map_err(|err| format!("could not read model checkpoint: {err}"))?;
    let model = model
        .try_load_record(record)
        .map_err(|err| format!("could not apply model checkpoint: {err}"))?;
    let optimizer = optimizer
        .load(dir.join(OPTIMIZER_CHECKPOINT_FILE))
        .map_err(|err| format!("could not read optimizer checkpoint: {err}"))?;
    Ok((model, optimizer))
}

#[derive(Debug, Default)]
pub struct TrainHistory {
    /// Training loss sampled before each logged update: `(step, loss)`.
    pub train_losses: Vec<(usize, f32)>,
    /// Validation loss: `(step, loss)`.
    pub eval_losses: Vec<(usize, f32)>,
    pub elapsed: Duration,
}

fn batch_loss(
    model: &TinyGpt,
    loss_fn: &CrossEntropyLoss,
    inputs: Tensor<2, Int>,
    targets: Tensor<2, Int>,
) -> Tensor<1> {
    let [batch, block] = inputs.dims();
    let logits = model
        .forward(inputs)
        .reshape([batch * block, model.vocab_size()]);
    let targets = targets.reshape([batch * block]);
    loss_fn.forward(logits, targets)
}

fn evaluate(
    model: &TinyGpt,
    data: &CharData,
    range: &Range<usize>,
    batch_size: usize,
    batches: usize,
    device: &Device,
) -> f32 {
    let eval_model = model.valid();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let mut rng = Rng::new(0xE7A1);
    let blocks = batches.max(1);
    let mut total = 0.0;
    for _ in 0..blocks {
        let (inputs, targets) =
            data.batch(range, batch_size, eval_model.block_size(), &mut rng, device);
        let loss = batch_loss(&eval_model, &loss_fn, inputs, targets);
        total += loss.into_scalar::<f32>();
    }
    total / blocks as f32
}

/// Train `model` (initialized on the autodiff device) on `data`.
///
/// `device` is the plain device behind the model's autodiff device.
pub fn train(
    mut model: TinyGpt,
    data: &CharData,
    config: &TrainConfig,
    device: &Device,
) -> Result<(TinyGpt, TrainHistory), String> {
    assert_eq!(
        model.vocab_size(),
        data.vocab_size(),
        "model vocabulary size must match the dataset"
    );
    let started = Instant::now();
    let train_device = device.clone().autodiff();
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(config.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(config.grad_clip)))
        .init();
    if let Some(dir) = &config.resume_from {
        (model, optimizer) = load_checkpoint(model, optimizer, dir)?;
        println!("resumed from checkpoint in {}", dir.display());
    }
    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);
    let mut rng = Rng::new(config.seed ^ 0x5EED);
    let mut history = TrainHistory::default();
    let train_range = data.train_range();
    let val_range = data.val_range();
    let total = config.steps;

    for step in 1..=total {
        let (inputs, targets) = data.batch(
            &train_range,
            config.batch_size,
            model.block_size(),
            &mut rng,
            &train_device,
        );
        let loss = batch_loss(&model, &loss_fn, inputs, targets);
        let is_logged = step == 1 || step == total || step % config.log_every == 0;
        if is_logged {
            let value = loss.clone().into_scalar::<f32>();
            history.train_losses.push((step, value));
            println!(
                "step {step:>6}/{total}  train loss {value:.4}  ({:.1}s)",
                started.elapsed().as_secs_f32()
            );
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(config.learning_rate, model, grads);

        if let Some(dir) = &config.checkpoint_dir
            && config.checkpoint_every > 0
            && step % config.checkpoint_every == 0
        {
            save_checkpoint(&model, &optimizer, dir)?;
            println!(
                "step {step:>6}/{total}  saved checkpoint to {}",
                dir.display()
            );
        }

        let is_eval = config.eval_every > 0 && (step % config.eval_every == 0 || step == total);
        if is_eval {
            let value = evaluate(
                &model,
                data,
                &val_range,
                config.batch_size,
                config.eval_batches,
                device,
            );
            history.eval_losses.push((step, value));
            println!("step {step:>6}/{total}    val loss {value:.4}");
        }
    }
    history.elapsed = started.elapsed();
    Ok((model, history))
}

fn sample_from_probs(probs: &[f32], rng: &mut Rng) -> usize {
    let total: f32 = probs.iter().sum();
    let mut target = rng.next_f64() as f32 * total;
    for (i, &p) in probs.iter().enumerate() {
        target -= p;
        if target <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

/// Continue `prompt` for `max_new` characters, sampling from the model at `temperature`.
pub fn generate(
    model: &TinyGpt,
    data: &CharData,
    prompt: &str,
    max_new: usize,
    temperature: f32,
    seed: u64,
    device: &Device,
) -> String {
    assert!(
        temperature > 0.0,
        "temperature must be positive for sampling"
    );
    assert_eq!(
        model.vocab_size(),
        data.vocab_size(),
        "model vocabulary size must match the dataset"
    );
    let eval_model = model.valid();
    let vocab = eval_model.vocab_size();
    let block = eval_model.block_size();
    let mut rng = Rng::new(seed);
    let mut ids = data.encode(prompt);
    if ids.is_empty() {
        ids.push(rng.below(vocab));
    }
    for _ in 0..max_new {
        let start = ids.len().saturating_sub(block);
        let context = &ids[start..];
        let len = context.len();
        let input = Tensor::<2, Int>::from_data(
            burn::tensor::TensorData::new(
                context.iter().map(|&id| id as i32).collect::<Vec<i32>>(),
                [1, len],
            ),
            device,
        );
        let logits = eval_model.forward(input);
        let last = logits
            .slice([0..1, len - 1..len, 0..vocab])
            .reshape([vocab]);
        let scaled = last.div_scalar(temperature);
        let probs = softmax(scaled, 0)
            .into_data()
            .try_to_vec::<f32>()
            .expect("softmax output should be readable f32 data");
        ids.push(sample_from_probs(&probs, &mut rng));
    }
    data.decode(&ids)
}
