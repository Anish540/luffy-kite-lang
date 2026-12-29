//! Phase 4 built-ins: byte-level token files, a GPT preset with tied weights,
//! AdamW training with checkpoints and resume, and text sampling.
//!
//! All Burn calls for the Luffy training built-ins live in this module.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::nn::attention::{
    MhaInput, MultiHeadAttention, MultiHeadAttentionConfig, generate_autoregressive_mask,
};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::transformer::{PositionWiseFeedForward, PositionWiseFeedForwardConfig};
use burn::nn::{Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::activation::softmax;
use burn::tensor::module::linear;
use burn::tensor::{Bool, Int, TensorData};
use memmap2::Mmap;

use crate::rng::Rng;

/// Token file header magic: `LUFFY1`.
pub const TOKEN_MAGIC: &[u8; 6] = b"LUFFY1";
/// Token file header size: 6 magic bytes plus a 4-byte little-endian vocab size.
pub const TOKEN_HEADER_LEN: usize = 10;
/// Byte-level vocabulary size (all 256 byte values).
pub const BYTE_VOCAB: usize = 256;

const MODEL_FILE: &str = "model.bpk";
const OPTIMIZER_FILE: &str = "optimizer.bpk";
const STATE_FILE: &str = "state.txt";

/// Error from a Phase 4 built-in, with a plain message and a one-line fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmError {
    pub message: String,
    pub fix: String,
}

impl LlmError {
    fn new(message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            fix: fix.into(),
        }
    }
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for LlmError {}

/// Model architecture for `GPT(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmConfig {
    pub vocab_size: usize,
    pub context: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
}

impl LlmConfig {
    pub fn new(
        vocab_size: usize,
        context: usize,
        dim: usize,
        layers: usize,
        heads: Option<usize>,
    ) -> Result<Self, LlmError> {
        if vocab_size != BYTE_VOCAB {
            return Err(LlmError::new(
                format!(
                    "GPT(vocab={vocab_size}) is not supported; the byte-level tokenizer uses vocab=256"
                ),
                "Use the default vocab=256 with a byte-level token file",
            ));
        }
        if context == 0 {
            return Err(LlmError::new(
                "GPT(context=0) has no context window",
                "Use a positive context such as context=256",
            ));
        }
        if dim == 0 {
            return Err(LlmError::new(
                "GPT(dim=0) has no hidden size",
                "Use a positive dim such as dim=384",
            ));
        }
        if layers == 0 {
            return Err(LlmError::new(
                "GPT(layers=0) has no transformer blocks",
                "Use at least one layer, for example layers=2",
            ));
        }
        let heads = match heads {
            Some(0) => {
                return Err(LlmError::new(
                    "GPT(heads=0) has no attention heads",
                    "Use a positive number of heads that divides dim",
                ));
            }
            Some(h) => h,
            None => {
                let target = (dim / 64).max(1);
                (1..=target)
                    .filter(|h| dim.is_multiple_of(*h))
                    .max()
                    .unwrap_or(1)
            }
        };
        if !dim.is_multiple_of(heads) {
            return Err(LlmError::new(
                format!("GPT(dim={dim}, heads={heads}): dim must be divisible by heads"),
                format!("Use heads={} or another divisor of {dim}", 1),
            ));
        }
        Ok(Self {
            vocab_size,
            context,
            dim,
            layers,
            heads,
        })
    }
}

fn gpt_initializer() -> Initializer {
    Initializer::Normal {
        mean: 0.0,
        std: 0.02,
    }
}

/// Pre-norm transformer block with causal self-attention and a feed-forward layer.
#[derive(Module, Debug)]
pub struct LlmBlock {
    norm_1: LayerNorm,
    attn: MultiHeadAttention,
    norm_2: LayerNorm,
    pwff: PositionWiseFeedForward,
}

impl LlmBlock {
    fn new(config: &LlmConfig, device: &Device) -> Self {
        let d_ff = config.dim * 4;
        Self {
            norm_1: LayerNormConfig::new(config.dim).init(device),
            attn: MultiHeadAttentionConfig::new(config.dim, config.heads)
                .with_initializer(gpt_initializer())
                .init(device),
            norm_2: LayerNormConfig::new(config.dim).init(device),
            pwff: PositionWiseFeedForwardConfig::new(config.dim, d_ff)
                .with_initializer(gpt_initializer())
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<3>, mask: Tensor<3, Bool>) -> Tensor<3> {
        let normed = self.norm_1.forward(x.clone());
        let context = self
            .attn
            .forward(MhaInput::self_attn(normed).mask_attn(mask))
            .context;
        let x = x + context;
        let normed = self.norm_2.forward(x.clone());
        let ff = self.pwff.forward(normed);
        x + ff
    }
}

/// Decoder-only transformer with tied input embedding and output projection weights.
#[derive(Module, Debug)]
pub struct LlmGpt {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<LlmBlock>,
    final_norm: LayerNorm,
    block_size: usize,
    vocab_size: usize,
    d_model: usize,
}

impl LlmGpt {
    fn new(config: &LlmConfig, device: &Device) -> Self {
        let token_embedding = EmbeddingConfig::new(config.vocab_size, config.dim)
            .with_initializer(gpt_initializer())
            .init(device);
        let position_embedding = EmbeddingConfig::new(config.context, config.dim)
            .with_initializer(gpt_initializer())
            .init(device);
        let blocks = (0..config.layers)
            .map(|_| LlmBlock::new(config, device))
            .collect();
        let final_norm = LayerNormConfig::new(config.dim).init(device);
        Self {
            token_embedding,
            position_embedding,
            blocks,
            final_norm,
            block_size: config.context,
            vocab_size: config.vocab_size,
            d_model: config.dim,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Map token ids `[batch, seq]` to next-token logits `[batch, seq, vocab]`.
    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [batch, seq] = tokens.dims();
        assert!(
            seq <= self.block_size,
            "sequence length {seq} exceeds context {}",
            self.block_size
        );
        let device = tokens.device();
        let token_emb = self.token_embedding.forward(tokens);
        let positions = Tensor::<1, Int>::arange(0..seq as i64, &device)
            .reshape([1, seq])
            .expand([batch, seq]);
        let position_emb = self.position_embedding.forward(positions);
        let mut x = token_emb + position_emb;
        let mask = generate_autoregressive_mask(batch, seq, &device);
        for block in &self.blocks {
            x = block.forward(x, mask.clone());
        }
        let x = self.final_norm.forward(x);
        // Tied weights: reuse the token embedding matrix `[vocab, dim]` as `[dim, vocab]`.
        let weight = self.token_embedding.weight.val().transpose();
        linear(x, weight, None)
    }
}

/// A byte-level token file mapped into memory.
pub struct TokenData {
    mmap: Mmap,
    path: PathBuf,
    context: usize,
}

impl fmt::Debug for TokenData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenData")
            .field("path", &self.path)
            .field("tokens", &self.len())
            .field("context", &self.context)
            .finish()
    }
}

impl TokenData {
    /// Open a token file and check its header.
    pub fn open(path: &Path, context: usize) -> Result<Self, LlmError> {
        if context == 0 {
            return Err(LlmError::new(
                "tokens() context must be positive",
                "Use context=256 or another positive window size",
            ));
        }
        let file = fs::File::open(path).map_err(|err| {
            LlmError::new(
                format!("could not open token file '{}': {err}", path.display()),
                "Create the file first with scripts/prepare_tokens.py",
            )
        })?;
        // SAFETY: the mapped file is read-only and never changed by this process.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|err| {
            LlmError::new(
                format!("could not map token file '{}': {err}", path.display()),
                "Check that the file is readable and not locked",
            )
        })?;
        if mmap.len() < TOKEN_HEADER_LEN {
            return Err(LlmError::new(
                format!(
                    "token file '{}' is too small to be a Luffy token file",
                    path.display()
                ),
                "Create the file with scripts/prepare_tokens.py",
            ));
        }
        if &mmap[..TOKEN_MAGIC.len()] != TOKEN_MAGIC {
            return Err(LlmError::new(
                format!(
                    "token file '{}' has a wrong header (expected LUFFY1)",
                    path.display()
                ),
                "Create the file with scripts/prepare_tokens.py",
            ));
        }
        let vocab = u32::from_le_bytes([mmap[6], mmap[7], mmap[8], mmap[9]]) as usize;
        if vocab != BYTE_VOCAB {
            return Err(LlmError::new(
                format!(
                    "token file '{}' has vocab={vocab}, but the byte-level tokenizer needs 256",
                    path.display()
                ),
                "Rebuild the token file with scripts/prepare_tokens.py",
            ));
        }
        let data = Self {
            mmap,
            path: path.to_path_buf(),
            context,
        };
        if data.len() <= context + 1 {
            return Err(LlmError::new(
                format!(
                    "dataset '{}' has {} tokens, which is too small for context={context}",
                    path.display(),
                    data.len()
                ),
                "Use more text or a smaller context",
            ));
        }
        Ok(data)
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn vocab_size(&self) -> usize {
        BYTE_VOCAB
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.mmap.len() - TOKEN_HEADER_LEN
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn token(&self, index: usize) -> u8 {
        self.mmap[TOKEN_HEADER_LEN + index]
    }

    fn batch(
        &self,
        batch: usize,
        context: usize,
        rng: &mut Rng,
        device: &Device,
    ) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let available = self.len();
        let max_start = available - context - 1;
        let mut inputs = Vec::with_capacity(batch * context);
        let mut targets = Vec::with_capacity(batch * context);
        for _ in 0..batch {
            let start = rng.below(max_start + 1);
            for t in 0..context {
                inputs.push(i32::from(self.token(start + t)));
                targets.push(i32::from(self.token(start + t + 1)));
            }
        }
        let inputs = Tensor::<2, Int>::from_data(TensorData::new(inputs, [batch, context]), device);
        let targets =
            Tensor::<2, Int>::from_data(TensorData::new(targets, [batch, context]), device);
        (inputs, targets)
    }
}

/// Training settings for `train(model, data, ...)`.
#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub log_every: usize,
    pub checkpoint_every: usize,
    pub checkpoint_dir: Option<PathBuf>,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            steps: 1000,
            batch_size: 8,
            learning_rate: 3e-4,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 1337,
            log_every: 10,
            checkpoint_every: 500,
            checkpoint_dir: Some(PathBuf::from("checkpoints")),
        }
    }
}

/// A Luffy model value: its configuration and current weights.
pub struct ModelHandle {
    pub config: LlmConfig,
    pub inner: LlmGpt,
}

impl fmt::Debug for ModelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelHandle")
            .field("config", &self.config)
            .finish()
    }
}

impl ModelHandle {
    pub fn new(config: LlmConfig, seed: u64) -> Self {
        let device = Device::flex().autodiff();
        device.seed(seed);
        let inner = LlmGpt::new(&config, &device);
        Self { config, inner }
    }

    pub fn parameter_count(&self) -> usize {
        self.inner.num_params()
    }
}

struct CheckpointState {
    step: usize,
    config: LlmConfig,
}

fn save_checkpoint(
    model: &LlmGpt,
    optimizer: &ModuleOptimizer,
    dir: &Path,
    step: usize,
    config: &LlmConfig,
) -> Result<(), LlmError> {
    fs::create_dir_all(dir).map_err(|err| {
        LlmError::new(
            format!(
                "could not create checkpoint folder '{}': {err}",
                dir.display()
            ),
            "Use a folder path that can be written",
        )
    })?;
    model
        .clone()
        .into_record()
        .save(dir.join(MODEL_FILE))
        .map_err(|err| {
            LlmError::new(
                format!("could not save model checkpoint: {err}"),
                "Check that the checkpoint folder has free space",
            )
        })?;
    optimizer.save(dir.join(OPTIMIZER_FILE)).map_err(|err| {
        LlmError::new(
            format!("could not save optimizer checkpoint: {err}"),
            "Check that the checkpoint folder has free space",
        )
    })?;
    let state = format!(
        "step={step}\nvocab={}\ncontext={}\ndim={}\nlayers={}\nheads={}\n",
        config.vocab_size, config.context, config.dim, config.layers, config.heads
    );
    fs::write(dir.join(STATE_FILE), state).map_err(|err| {
        LlmError::new(
            format!("could not save checkpoint state: {err}"),
            "Check that the checkpoint folder has free space",
        )
    })?;
    Ok(())
}

fn read_checkpoint_state(path: &Path) -> Result<CheckpointState, LlmError> {
    let text = fs::read_to_string(path).map_err(|err| {
        LlmError::new(
            format!("could not read checkpoint state: {err}"),
            "Remove the broken checkpoint folder and train again",
        )
    })?;
    let mut step = None;
    let mut vocab = None;
    let mut context = None;
    let mut dim = None;
    let mut layers = None;
    let mut heads = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let parsed = value.trim().parse::<usize>().ok();
        match key.trim() {
            "step" => step = parsed,
            "vocab" => vocab = parsed,
            "context" => context = parsed,
            "dim" => dim = parsed,
            "layers" => layers = parsed,
            "heads" => heads = parsed,
            _ => {}
        }
    }
    let (Some(step), Some(vocab), Some(context), Some(dim), Some(layers), Some(heads)) =
        (step, vocab, context, dim, layers, heads)
    else {
        return Err(LlmError::new(
            format!("checkpoint state '{}' is incomplete", path.display()),
            "Remove the checkpoint folder and train again",
        ));
    };
    Ok(CheckpointState {
        step,
        config: LlmConfig {
            vocab_size: vocab,
            context,
            dim,
            layers,
            heads,
        },
    })
}

fn lr_at(step: usize, total: usize, base: f64) -> f64 {
    let min_lr = base * 0.1;
    let warmup = (total / 20).clamp(1, 100).min(total);
    if step <= warmup {
        base * step as f64 / warmup as f64
    } else if total <= warmup {
        base
    } else {
        let progress = (step - warmup) as f64 / (total - warmup) as f64;
        min_lr + 0.5 * (base - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
    }
}

/// Summary returned by `train`.
#[derive(Debug, Default)]
pub struct TrainSummary {
    pub start_step: usize,
    pub end_step: usize,
    pub losses: Vec<(usize, f32)>,
    pub elapsed: Duration,
}

/// Train `model` on `data` up to `options.steps` total steps.
///
/// If the checkpoint folder has a saved state, training loads the model,
/// optimizer and step count and continues from the next step.
pub fn train(
    model: &mut ModelHandle,
    data: &TokenData,
    options: &TrainOptions,
    log: &mut dyn FnMut(&str),
) -> Result<TrainSummary, LlmError> {
    if options.steps == 0 {
        return Err(LlmError::new(
            "train() steps must be at least 1",
            "Use steps=1000 or another positive number",
        ));
    }
    if options.batch_size == 0 {
        return Err(LlmError::new(
            "train() batch must be at least 1",
            "Use batch=8 or another positive number",
        ));
    }
    if options.learning_rate <= 0.0 {
        return Err(LlmError::new(
            "train() lr must be positive",
            "Use lr=0.0003 or another positive number",
        ));
    }
    if data.context() != model.config.context {
        return Err(LlmError::new(
            format!(
                "tokens() context={} does not match model context={}",
                data.context(),
                model.config.context
            ),
            format!(
                "Use context={} in both tokens() and GPT()",
                model.config.context
            ),
        ));
    }
    if data.vocab_size() != model.config.vocab_size {
        return Err(LlmError::new(
            format!(
                "data vocab={} does not match model vocab={}",
                data.vocab_size(),
                model.config.vocab_size
            ),
            "Use a byte-level token file and GPT() with the default vocab=256",
        ));
    }

    let started = Instant::now();
    let train_device = Device::flex().autodiff();
    let mut inner = model.inner.clone();
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(options.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(options.grad_clip)))
        .init();
    let mut start_step = 0usize;

    if let Some(dir) = &options.checkpoint_dir {
        let state_path = dir.join(STATE_FILE);
        if state_path.exists() {
            let state = read_checkpoint_state(&state_path)?;
            if state.config != model.config {
                return Err(LlmError::new(
                    format!(
                        "checkpoint in '{}' was saved for GPT(context={}, dim={}, layers={}, heads={}), but the model has GPT(context={}, dim={}, layers={}, heads={})",
                        dir.display(),
                        state.config.context,
                        state.config.dim,
                        state.config.layers,
                        state.config.heads,
                        model.config.context,
                        model.config.dim,
                        model.config.layers,
                        model.config.heads
                    ),
                    "Use the same GPT(...) settings or a new checkpoint_dir",
                ));
            }
            let record = ModuleRecord::load(dir.join(MODEL_FILE)).map_err(|err| {
                LlmError::new(
                    format!("could not read model checkpoint: {err}"),
                    "Remove the broken checkpoint folder and train again",
                )
            })?;
            let loaded = inner.clone().try_load_record(record).map_err(|err| {
                LlmError::new(
                    format!("could not apply model checkpoint: {err}"),
                    "Use the same GPT(...) settings or a new checkpoint_dir",
                )
            })?;
            optimizer = optimizer.load(dir.join(OPTIMIZER_FILE)).map_err(|err| {
                LlmError::new(
                    format!("could not read optimizer checkpoint: {err}"),
                    "Remove the broken checkpoint folder and train again",
                )
            })?;
            inner = loaded;
            start_step = state.step;
            log(&format!(
                "resumed from checkpoint in {} at step {start_step}",
                dir.display()
            ));
        }
    }

    if start_step == 0 {
        log(&format!(
            "model: vocab={} context={} dim={} layers={} heads={} params={}",
            model.config.vocab_size,
            model.config.context,
            model.config.dim,
            model.config.layers,
            model.config.heads,
            inner.num_params()
        ));
    }

    let mut summary = TrainSummary {
        start_step,
        end_step: start_step,
        losses: Vec::new(),
        elapsed: Duration::ZERO,
    };
    if start_step >= options.steps {
        log(&format!(
            "already trained to step {start_step} (requested {})",
            options.steps
        ));
        summary.elapsed = started.elapsed();
        model.inner = inner;
        return Ok(summary);
    }

    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);
    let total = options.steps;
    for step in (start_step + 1)..=total {
        let step_seed = options
            .seed
            .wrapping_add((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(step_seed);
        let (inputs, targets) = data.batch(
            options.batch_size,
            model.config.context,
            &mut rng,
            &train_device,
        );
        let [batch, block] = inputs.dims();
        let logits = inner
            .forward(inputs)
            .reshape([batch * block, model.config.vocab_size]);
        let targets = targets.reshape([batch * block]);
        let loss = loss_fn.forward(logits, targets);
        let value = loss.clone().into_scalar::<f32>();
        let lr = lr_at(step, total, options.learning_rate);
        let is_logged =
            step == start_step + 1 || step == total || step % options.log_every.max(1) == 0;
        if is_logged {
            summary.losses.push((step, value));
            log(&format!(
                "step {step}/{total}  loss {value:.4}  lr {lr:.6}  ({:.1}s)",
                started.elapsed().as_secs_f32()
            ));
        }
        let grads = GradientsParams::from_grads(loss.backward(), &inner);
        inner = optimizer.step(lr, inner, grads);

        if let Some(dir) = &options.checkpoint_dir
            && options.checkpoint_every > 0
            && step % options.checkpoint_every == 0
        {
            save_checkpoint(&inner, &optimizer, dir, step, &model.config)?;
            log(&format!(
                "step {step}/{total}  saved checkpoint to {}",
                dir.display()
            ));
        }
        summary.end_step = step;
    }
    summary.elapsed = started.elapsed();
    log(&format!(
        "done: steps {start_step}..{total} in {:.1}s",
        summary.elapsed.as_secs_f32()
    ));
    model.inner = inner;
    Ok(summary)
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

/// Generate `length` new byte tokens after `prompt`.
pub fn sample_text(
    model: &LlmGpt,
    config: &LlmConfig,
    prompt: &str,
    length: usize,
    temperature: f64,
    seed: u64,
) -> Result<String, LlmError> {
    if temperature <= 0.0 || !temperature.is_finite() {
        return Err(LlmError::new(
            "sample() temperature must be positive",
            "Use temperature=0.8",
        ));
    }
    if length > 100_000 {
        return Err(LlmError::new(
            format!("sample() length {length} is too large"),
            "Use length=200 or less",
        ));
    }
    let device = Device::flex();
    let eval_model = model.clone().valid();
    let block = config.context;
    let mut rng = Rng::new(seed);
    let mut ids: Vec<u8> = prompt.as_bytes().to_vec();
    if ids.is_empty() {
        ids.push(b'\n');
    }
    for _ in 0..length {
        let start = ids.len().saturating_sub(block);
        let context = &ids[start..];
        let len = context.len();
        let input = Tensor::<2, Int>::from_data(
            TensorData::new(
                context.iter().map(|&b| i32::from(b)).collect::<Vec<i32>>(),
                [1, len],
            ),
            &device,
        );
        let logits = eval_model.forward(input);
        let last = logits
            .slice([0..1, len - 1..len, 0..config.vocab_size])
            .reshape([config.vocab_size]);
        let scaled = last.div_scalar(temperature as f32);
        let probs = softmax(scaled, 0)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|err| {
                LlmError::new(
                    format!("could not read sample probabilities: {err}"),
                    "Try sampling again with a smaller length",
                )
            })?;
        ids.push(sample_from_probs(&probs, &mut rng) as u8);
    }
    Ok(String::from_utf8_lossy(&ids).into_owned())
}
