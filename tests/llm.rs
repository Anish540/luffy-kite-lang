//! Phase 4 tests: byte token files, GPT preset, train checkpoints, resume, sample.

use std::fs;
use std::path::{Path, PathBuf};

use luffy::lang::interp::run;
use luffy::llm::{BYTE_VOCAB, LlmConfig, ModelHandle, TOKEN_MAGIC, TokenData, TrainOptions, train};

fn temp_case_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("luffy_llm_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn write_token_file(path: &Path, text: &str) {
    let mut bytes = Vec::with_capacity(10 + text.len());
    bytes.extend_from_slice(TOKEN_MAGIC);
    bytes.extend_from_slice(&(BYTE_VOCAB as u32).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
    fs::write(path, bytes).expect("write token file");
}

fn luffy_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn toy_text() -> String {
    "once upon a time a small cat sat on a mat and looked at the moon. ".repeat(12)
}

#[test]
fn train_resume_continues_loss_without_jump() {
    let dir = temp_case_dir("resume");
    let token_path = dir.join("story.bin");
    write_token_file(&token_path, &toy_text());
    let config = LlmConfig::new(BYTE_VOCAB, 8, 16, 1, Some(2)).expect("valid config");
    let data = TokenData::open(&token_path, 8).expect("open tokens");

    // First run ends at step 6 after saving checkpoints.
    let ckpt = dir.join("ckpt");
    let first_opts = TrainOptions {
        steps: 6,
        batch_size: 2,
        learning_rate: 0.01,
        checkpoint_every: 2,
        checkpoint_dir: Some(ckpt.clone()),
        log_every: 1,
        ..TrainOptions::default()
    };
    let mut first_model = ModelHandle::new(config, 1337);
    let mut first_logs = Vec::new();
    train(&mut first_model, &data, &first_opts, &mut |line| {
        first_logs.push(line.to_string())
    })
    .expect("first half training");
    let last_loss_first: f32 = first_logs
        .iter()
        .rev()
        .find_map(|line| {
            line.split("loss ")
                .nth(1)
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|v| v.parse::<f32>().ok())
        })
        .expect("first half loss");

    // A fresh model loads the checkpoint and continues from step 7.
    let resume_opts = TrainOptions {
        steps: 12,
        checkpoint_every: 2,
        checkpoint_dir: Some(ckpt.clone()),
        ..first_opts.clone()
    };
    let mut resumed_model = ModelHandle::new(config, 1337);
    let mut resume_logs = Vec::new();
    train(&mut resumed_model, &data, &resume_opts, &mut |line| {
        resume_logs.push(line.to_string())
    })
    .expect("resume training");
    assert!(
        resume_logs
            .first()
            .is_some_and(|line| line.contains("resumed from checkpoint") && line.contains("step 6")),
        "resume log should mention step 6: {:?}",
        resume_logs.first()
    );
    let first_loss_resumed: f32 = resume_logs
        .iter()
        .find_map(|line| {
            line.split("loss ")
                .nth(1)
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|v| v.parse::<f32>().ok())
        })
        .expect("resumed loss");
    assert!(
        (first_loss_resumed - last_loss_first).abs() < 0.5,
        "loss should continue without a jump: before={last_loss_first}, after={first_loss_resumed}"
    );
    assert!(
        resume_logs
            .iter()
            .any(|line| line.starts_with("step 12/12")),
        "resumed run should finish at step 12: {resume_logs:?}"
    );

    let resumed_sample = luffy::llm::sample_text(
        &resumed_model.inner,
        &resumed_model.config,
        "once",
        12,
        0.8,
        42,
    )
    .expect("sample");
    assert!(
        resumed_sample.starts_with("once"),
        "unexpected resumed sample: {resumed_sample:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn luffy_tokens_train_sample_builtins_work() {
    let dir = temp_case_dir("builtins");
    let token_path = dir.join("story.bin");
    write_token_file(&token_path, &toy_text());
    let ckpt = dir.join("ckpt");
    let source = format!(
        "data = tokens(\"{path}\", context=8)\n\
model = GPT(context=8, dim=16, layers=1, heads=2)\n\
train(model, data, steps=4, batch=2, lr=0.01, checkpoint=4, checkpoint_dir=\"{ckpt}\", log_every=2)\n\
text = sample(model, prompt=\"once\", length=8, seed=3)\n\
print(len(text))\n\
print(text[:4])\n",
        path = luffy_path(&token_path),
        ckpt = luffy_path(&ckpt),
    );
    let output = run(&source).expect("tokens/train/sample program should run");
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines, vec!["12", "once"], "unexpected output: {output:?}");
    assert!(
        ckpt.join("model.bpk").exists(),
        "checkpoint should be saved"
    );
    assert!(ckpt.join("optimizer.bpk").exists());
    assert!(ckpt.join("state.txt").exists());

    // Bad header gives a clear error with a fix.
    let bad = dir.join("bad.bin");
    fs::write(&bad, b"not a token file").expect("write bad file");
    let bad_source = format!("tokens(\"{}\", context=8)\n", luffy_path(&bad));
    let err = run(&bad_source).expect_err("bad token file must fail");
    let rendered = err.render(&bad_source);
    assert!(rendered.contains("LUFFY1"), "error: {rendered}");
    assert!(rendered.contains("fix:"), "error: {rendered}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn checkpoint_with_wrong_model_config_gives_clear_error() {
    let dir = temp_case_dir("mismatch");
    let token_path = dir.join("story.bin");
    write_token_file(&token_path, &toy_text());
    let ckpt = dir.join("ckpt");
    let first = format!(
        "data = tokens(\"{path}\", context=8)\n\
model = GPT(context=8, dim=16, layers=1, heads=2)\n\
train(model, data, steps=2, batch=2, lr=0.01, checkpoint=1, checkpoint_dir=\"{ckpt}\")\n",
        path = luffy_path(&token_path),
        ckpt = luffy_path(&ckpt),
    );
    run(&first).expect("first run");
    let second = format!(
        "data = tokens(\"{path}\", context=8)\n\
model = GPT(context=8, dim=32, layers=1, heads=2)\n\
train(model, data, steps=4, batch=2, lr=0.01, checkpoint=1, checkpoint_dir=\"{ckpt}\")\n",
        path = luffy_path(&token_path),
        ckpt = luffy_path(&ckpt),
    );
    let err = run(&second).expect_err("different model config must fail");
    let rendered = err.render(&second);
    assert!(
        rendered.contains("was saved for GPT(context=8, dim=16"),
        "error: {rendered}"
    );
    assert!(rendered.contains("fix:"), "error: {rendered}");
    let _ = fs::remove_dir_all(&dir);
}
