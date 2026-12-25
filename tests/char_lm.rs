use burn::prelude::*;
use luffy::data::CharData;
use luffy::model::{TinyGpt, TinyGptConfig};
use luffy::train::{TrainConfig, generate, train};

fn toy_text() -> String {
    "hello luffy\n".repeat(80)
}

fn toy_model(vocab: usize, device: &Device) -> TinyGpt {
    TinyGptConfig::new(vocab, 32)
        .with_n_heads(2)
        .with_n_layers(1)
        .with_block_size(16)
        .init(device)
}

#[test]
fn loss_falls_on_tiny_text() {
    let device = Device::flex();
    let train_device = device.clone().autodiff();
    train_device.seed(7);
    let data = CharData::from_text(&toy_text());
    let model = toy_model(data.vocab_size(), &train_device);
    let config = TrainConfig {
        steps: 60,
        batch_size: 8,
        learning_rate: 3e-3,
        weight_decay: 0.01,
        grad_clip: 1.0,
        seed: 1,
        log_every: 1,
        eval_every: 0,
        eval_batches: 1,
        checkpoint_dir: None,
        checkpoint_every: 0,
        resume_from: None,
    };

    let Ok((_model, history)) = train(model, &data, &config, &device) else {
        panic!("training on toy text should not fail");
    };
    let first = history.train_losses.first().expect("first loss").1;
    let last = history.train_losses.last().expect("last loss").1;
    assert!(
        history.train_losses.len() >= 2,
        "expected at least two logged losses"
    );
    assert!(first.is_finite() && last.is_finite());
    assert!(
        last < first * 0.8,
        "loss should fall clearly: first {first:.4}, last {last:.4}"
    );
}

#[test]
fn generation_stays_in_vocabulary() {
    let device = Device::flex();
    let data = CharData::from_text(&toy_text());
    let model = toy_model(data.vocab_size(), &device);
    let prompt = "hello ";
    let out = generate(&model, &data, prompt, 24, 1.0, 5, &device);
    assert!(out.starts_with(prompt));
    assert_eq!(out.chars().count(), prompt.chars().count() + 24);
    for c in out.chars() {
        assert!(
            data.encode(&c.to_string()).len() == 1,
            "generated unknown character {c:?}"
        );
    }
}

#[test]
fn checkpoint_save_and_reload_reproduces_sample() {
    let device = Device::flex();
    let train_device = device.clone().autodiff();
    train_device.seed(11);
    let data = CharData::from_text(&toy_text());
    let model = toy_model(data.vocab_size(), &train_device);

    let dir = std::env::temp_dir().join(format!("luffy_ckpt_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let save_config = TrainConfig {
        steps: 20,
        batch_size: 4,
        learning_rate: 3e-3,
        weight_decay: 0.01,
        grad_clip: 1.0,
        seed: 7,
        log_every: 20,
        eval_every: 0,
        eval_batches: 1,
        checkpoint_dir: Some(dir.clone()),
        checkpoint_every: 20,
        resume_from: None,
    };

    let (trained_model, _history) =
        train(model, &data, &save_config, &device).expect("training with checkpoint should pass");
    let before = generate(&trained_model, &data, "hello ", 5, 1.0, 42, &device);

    let fresh_model = toy_model(data.vocab_size(), &train_device);
    let reload_config = TrainConfig {
        steps: 0,
        checkpoint_dir: None,
        checkpoint_every: 0,
        resume_from: Some(dir.clone()),
        ..save_config
    };
    let (reloaded_model, _history) =
        train(fresh_model, &data, &reload_config, &device).expect("checkpoint reload should pass");
    let after = generate(&reloaded_model, &data, "hello ", 5, 1.0, 42, &device);

    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(before, after, "reloaded model should match sample output");
}
