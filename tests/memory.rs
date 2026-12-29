//! Phase 5 tests: budget parsing, memory planner, `batch=auto`, accumulation,
//! gradient checkpointing and the out-of-memory message.

use std::fs;
use std::path::{Path, PathBuf};

use luffy::lang::interp::run;
use luffy::llm::{BYTE_VOCAB, LlmConfig, ModelHandle, TOKEN_MAGIC, TokenData, TrainOptions, train};

fn temp_case_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("luffy_memory_{name}_{}", std::process::id()));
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
    "once upon a time a small cat sat on a mat and looked at the moon. ".repeat(20)
}

fn collect_logs(model: &mut ModelHandle, data: &TokenData, options: &TrainOptions) -> Vec<String> {
    let mut logs = Vec::new();
    train(model, data, options, &mut |line| {
        logs.push(line.to_string())
    })
    .expect("training should succeed");
    logs
}

const MIB: u64 = 1024 * 1024;

#[test]
fn auto_batch_uses_largest_divisor_and_accumulation() {
    let dir = temp_case_dir("auto");
    let token_path = dir.join("story.bin");
    write_token_file(&token_path, &toy_text());
    let config = LlmConfig::new(BYTE_VOCAB, 64, 64, 2, Some(2)).expect("valid config");
    let data = TokenData::open(&token_path, 64).expect("open tokens");
    let mut model = ModelHandle::new(config, 1337);
    let options = TrainOptions {
        steps: 1,
        auto_batch: true,
        effective_batch: Some(8),
        budget_ram: Some(8 * 1024 * MIB),
        // capacity between micro-batch 2 and 4 for this model.
        budget_vram: Some(25 * MIB),
        checkpoint_every: 0,
        checkpoint_dir: None,
        log_every: 1,
        ..TrainOptions::default()
    };
    let logs = collect_logs(&mut model, &data, &options);
    let plan = logs
        .iter()
        .find(|line| line.starts_with("memory plan"))
        .unwrap_or_else(|| panic!("missing memory plan in {logs:?}"));
    assert!(
        plan.contains("micro_batch=2 accumulate=4 effective_batch=8"),
        "unexpected plan: {plan}"
    );
    assert!(plan.contains("gradient_checkpointing=off"), "plan: {plan}");
    assert!(
        logs.iter()
            .any(|line| line.starts_with("memory: estimated peak")),
        "missing memory result in {logs:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gradient_checkpointing_turns_on_when_batch_does_not_fit() {
    let dir = temp_case_dir("ckpt");
    let token_path = dir.join("story.bin");
    write_token_file(&token_path, &toy_text());
    let config = LlmConfig::new(BYTE_VOCAB, 64, 64, 2, Some(2)).expect("valid config");
    let data = TokenData::open(&token_path, 64).expect("open tokens");
    let mut model = ModelHandle::new(config, 1337);
    let options = TrainOptions {
        steps: 1,
        batch_size: 4,
        auto_batch: false,
        effective_batch: None,
        budget_ram: Some(8 * 1024 * MIB),
        // Fits batch=4 only with checkpointing.
        budget_vram: Some(26 * MIB + MIB / 2),
        checkpoint_every: 0,
        checkpoint_dir: None,
        log_every: 1,
        ..TrainOptions::default()
    };
    let logs = collect_logs(&mut model, &data, &options);
    let plan = logs
        .iter()
        .find(|line| line.starts_with("memory plan"))
        .unwrap_or_else(|| panic!("missing memory plan in {logs:?}"));
    assert!(
        plan.contains("micro_batch=4 accumulate=1 effective_batch=4 gradient_checkpointing=on"),
        "unexpected plan: {plan}"
    );
    assert!(
        logs.iter().any(|line| line.starts_with("step 1/1")),
        "missing step log in {logs:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn system_budget_is_used_when_no_budget_line_exists() {
    let dir = temp_case_dir("system");
    let token_path = dir.join("story.bin");
    write_token_file(&token_path, &toy_text());
    let config = LlmConfig::new(BYTE_VOCAB, 32, 32, 1, Some(2)).expect("valid config");
    let data = TokenData::open(&token_path, 32).expect("open tokens");
    let mut model = ModelHandle::new(config, 1337);
    let options = TrainOptions {
        steps: 1,
        batch_size: 2,
        auto_batch: false,
        effective_batch: None,
        budget_ram: None,
        budget_vram: None,
        checkpoint_every: 0,
        checkpoint_dir: None,
        log_every: 1,
        ..TrainOptions::default()
    };
    let logs = collect_logs(&mut model, &data, &options);
    assert!(
        logs.iter()
            .any(|line| line.starts_with("memory plan (system):")),
        "expected system budget plan, got {logs:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn budget_line_is_parsed_and_enforced_in_luffy() {
    let dir = temp_case_dir("luffy_budget");
    let token_path = dir.join("story.bin");
    let bin = luffy_path(&token_path);
    write_token_file(&token_path, &toy_text());

    // A normal budget line runs training with batch=auto.
    let ok_source = format!(
        "budget ram=8GB, vram=4GB\n\
data = tokens(\"{bin}\", context=32)\n\
model = GPT(context=32, dim=32, layers=1, heads=2)\n\
train(model, data, steps=1, batch=auto, effective=4, lr=0.003, checkpoint=0, log_every=1)\n\
print(sample(model, prompt=\"Once\", length=4, seed=1)[:4])\n"
    );
    let output = run(&ok_source).expect("budget program should run");
    assert!(output.trim().ends_with("Once"), "output: {output:?}");

    // A budget too small gives a breakdown and two suggestions.
    let oom_source = format!(
        "budget ram=8GB, vram=1MB\n\
data = tokens(\"{bin}\", context=32)\n\
model = GPT(context=32, dim=32, layers=1, heads=2)\n\
train(model, data, steps=1, batch=4, lr=0.003, checkpoint=0, log_every=1)\n"
    );
    let err = run(&oom_source).expect_err("tiny budget must fail");
    let rendered = err.render(&oom_source);
    for needle in [
        "model does not fit in the memory budget",
        "weights:",
        "gradients:",
        "optimizer state:",
        "activations",
        "batch=4",
        "checkpointing=",
        "budget capacity:",
        "estimated total:",
        "fix:",
        "smaller model",
        "raise the budget",
    ] {
        assert!(
            rendered.contains(needle),
            "missing {needle:?} in:\n{rendered}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
