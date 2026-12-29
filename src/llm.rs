//! Phase 4 built-ins: byte-level token files, a GPT preset with tied weights,
//! AdamW training with checkpoints and resume, and text sampling.
//!
//! All Burn calls for the Luffy training built-ins live in this module.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, ModuleVisitor, Param};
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
    pub auto_batch: bool,
    pub effective_batch: Option<usize>,
    pub budget_ram: Option<u64>,
    pub budget_vram: Option<u64>,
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
            auto_batch: false,
            effective_batch: None,
            budget_ram: None,
            budget_vram: None,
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

const BYTES_PER_FLOAT: u64 = 4;
const MIB: u64 = 1024 * 1024;
// Planner constants calibrated for Burn 0.22.1 Flex CPU. Recalibrate with the
// gate program and update docs/DECISIONS.md when the backend or hardware changes.
const BASE_OVERHEAD_BYTES: u64 = 20 * MIB;
const PER_LAYER_HIDDEN_FLOATS: u64 = 29;
const CHECKPOINT_ACTIVATION_PERCENT: u64 = 92;

fn human_bytes(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB", b / (1024.0 * 1024.0 * 1024.0))
    } else if b >= 1024.0 * 1024.0 {
        format!("{:.1} MB", b / (1024.0 * 1024.0))
    } else if b >= 1024.0 {
        format!("{:.1} KB", b / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(windows)]
fn detect_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a valid writable buffer with its size field set.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.total_phys > 0).then_some(status.total_phys)
}

#[cfg(unix)]
fn detect_ram_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(not(any(windows, unix)))]
fn detect_ram_bytes() -> Option<u64> {
    None
}

fn detect_vram_bytes() -> Option<u64> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let first = text.lines().next()?.trim();
    let mb: u64 = first.parse().ok()?;
    Some(mb * MIB)
}

/// Peak working-set (Windows) or resident-set (Linux) memory of this process.
#[cfg(windows)]
pub fn peak_memory_bytes() -> Option<u64> {
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }
    let mut counters = ProcessMemoryCounters {
        cb: 0,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    // SAFETY: `counters` is a valid buffer and GetCurrentProcess is a pseudo handle.
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    (ok != 0 && counters.peak_working_set_size > 0).then_some(counters.peak_working_set_size as u64)
}

#[cfg(unix)]
pub fn peak_memory_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(not(any(windows, unix)))]
pub fn peak_memory_bytes() -> Option<u64> {
    None
}

/// Memory plan chosen for one training run.
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub ram_budget: u64,
    pub vram_budget: Option<u64>,
    pub system_budget: bool,
    pub weights_bytes: u64,
    pub grads_bytes: u64,
    pub optimizer_bytes: u64,
    pub activation_bytes_per_sample: u64,
    pub micro_batch: usize,
    pub accumulate: usize,
    pub effective_batch: usize,
    pub gradient_checkpointing: bool,
    pub estimated_peak_bytes: u64,
}

impl MemoryPlan {
    pub fn summary(&self) -> String {
        let vram = match self.vram_budget {
            Some(bytes) => human_bytes(bytes),
            None => "none".to_string(),
        };
        let source = if self.system_budget {
            "system"
        } else {
            "budget"
        };
        format!(
            "memory plan ({source}): ram={} vram={} weights={} gradients={} optimizer={} activations={}/sample micro_batch={} accumulate={} effective_batch={} gradient_checkpointing={} estimated_peak={}",
            human_bytes(self.ram_budget),
            vram,
            human_bytes(self.weights_bytes),
            human_bytes(self.grads_bytes),
            human_bytes(self.optimizer_bytes),
            human_bytes(self.activation_bytes_per_sample),
            self.micro_batch,
            self.accumulate,
            self.effective_batch,
            if self.gradient_checkpointing {
                "on"
            } else {
                "off"
            },
            human_bytes(self.estimated_peak_bytes)
        )
    }
}

fn activation_bytes_per_sample(config: &LlmConfig, checkpointing: bool) -> u64 {
    let ctx = config.context as u64;
    let dim = config.dim as u64;
    let heads = config.heads as u64;
    let layers = config.layers as u64;
    let hidden = ctx * dim;
    let attn_scores = heads * ctx * ctx;
    // Saved activations per block: norms, q/k/v projections, attention output,
    // feed-forward intermediate and residuals. The constants are calibrated
    // against measured peak memory in tests/memory.rs.
    let per_layer_floats = PER_LAYER_HIDDEN_FLOATS * hidden + 2 * ctx * (dim * 4) + attn_scores;
    let mut bytes = layers * per_layer_floats * BYTES_PER_FLOAT;
    if checkpointing {
        // Burn's Balanced strategy recomputes cheap memory-bound ops, which
        // lowers peak activation memory by roughly 8% for this transformer.
        bytes = bytes * CHECKPOINT_ACTIVATION_PERCENT / 100;
    }
    bytes
}

fn memory_error(
    config: &LlmConfig,
    _static_bytes: u64,
    activation_bytes: u64,
    requested_batch: usize,
    needed_bytes: u64,
    capacity: u64,
    checkpointing: bool,
) -> LlmError {
    let weights_bytes: u64 = {
        let vocab_emb: u64 = (config.vocab_size as u64) * (config.dim as u64);
        let pos_emb: u64 = (config.context as u64) * (config.dim as u64);
        let per_block: u64 = (config.dim as u64) * (config.dim as u64) * 4
            + (config.dim as u64) * 3
            + (config.dim as u64);
        (vocab_emb + pos_emb + (config.layers as u64) * per_block) * BYTES_PER_FLOAT
    };
    let grads_bytes = weights_bytes;
    let optimizer_bytes = weights_bytes * 2;
    let actual_activation = activation_bytes.saturating_mul(requested_batch as u64);
    let add = |a: u64, b: u64| a.saturating_add(b);
    let message = format!(
        "model does not fit in the memory budget\n  weights: {}\n  gradients: {}\n  optimizer state: {}\n  activations (batch={}, checkpointing={}): {}\n  budget capacity: {}\n  estimated total: {}",
        human_bytes(weights_bytes),
        human_bytes(grads_bytes),
        human_bytes(optimizer_bytes),
        requested_batch,
        if checkpointing { "on" } else { "off" },
        human_bytes(add(actual_activation, BASE_OVERHEAD_BYTES)),
        human_bytes(capacity),
        human_bytes(needed_bytes)
    );
    let fix = format!(
        "use a smaller model (reduce GPT dim/layers/context from {}, {}, {}) or raise the budget (budget ram=..., vram=...)",
        config.dim, config.layers, config.context
    );
    LlmError::new(message, fix)
}

fn plan_memory(
    config: &LlmConfig,
    params: usize,
    options: &TrainOptions,
) -> Result<MemoryPlan, LlmError> {
    let system_budget = options.budget_ram.is_none() && options.budget_vram.is_none();
    let ram_budget = options
        .budget_ram
        .or_else(detect_ram_bytes)
        .unwrap_or(2 * 1024 * MIB);
    let vram_budget = match options.budget_vram {
        Some(bytes) => Some(bytes),
        None if system_budget => detect_vram_bytes(),
        None => None,
    };
    let capacity = match vram_budget {
        Some(v) if v > 0 => ram_budget.min(v),
        _ => ram_budget,
    };
    let params = params as u64;
    let weights_bytes = params * BYTES_PER_FLOAT;
    let grads_bytes = params * BYTES_PER_FLOAT;
    let optimizer_bytes = params * 2 * BYTES_PER_FLOAT;
    let base_overhead = BASE_OVERHEAD_BYTES;
    let static_bytes = weights_bytes + grads_bytes + optimizer_bytes + base_overhead;
    let act_no = activation_bytes_per_sample(config, false).max(1);
    let act_ck = activation_bytes_per_sample(config, true).max(1);

    let (micro_batch, gradient_checkpointing, accumulate) = if options.auto_batch {
        let effective_req = options.effective_batch.unwrap_or(8);
        if effective_req == 0 {
            return Err(LlmError::new(
                "train() effective batch must be at least 1",
                "Use effective=8 or another positive number",
            ));
        }
        let (fit, ckpt) = if static_bytes + act_no <= capacity {
            ((capacity - static_bytes) / act_no, false)
        } else if static_bytes + act_ck <= capacity {
            ((capacity - static_bytes) / act_ck, true)
        } else {
            return Err(memory_error(
                config,
                static_bytes,
                act_ck,
                1,
                static_bytes + act_ck,
                capacity,
                true,
            ));
        };
        let max_micro = (fit.max(1) as usize).min(effective_req);
        let micro = (1..=max_micro)
            .rev()
            .find(|m| effective_req.is_multiple_of(*m))
            .unwrap_or(1);
        let accumulate = effective_req / micro;
        (micro, ckpt, accumulate)
    } else {
        let micro = options.batch_size;
        if micro == 0 {
            return Err(LlmError::new(
                "train() batch must be at least 1",
                "Use batch=8 or batch=auto",
            ));
        }
        let need_no = static_bytes.saturating_add(act_no.saturating_mul(micro as u64));
        let need_ck = static_bytes.saturating_add(act_ck.saturating_mul(micro as u64));
        let ckpt = if need_no <= capacity {
            false
        } else if need_ck <= capacity {
            true
        } else {
            return Err(memory_error(
                config,
                static_bytes,
                if need_ck < need_no { act_ck } else { act_no },
                micro,
                need_no.min(need_ck),
                capacity,
                need_ck < need_no,
            ));
        };
        let accumulate = match options.effective_batch {
            Some(0) => {
                return Err(LlmError::new(
                    "train() effective batch must be at least 1",
                    "Use effective=8 or another positive number",
                ));
            }
            Some(eff) => eff.div_ceil(micro).max(1),
            None => 1,
        };
        (micro, ckpt, accumulate)
    };
    let effective_batch = micro_batch * accumulate;
    let activation_bytes_per_sample = if gradient_checkpointing {
        act_ck
    } else {
        act_no
    };
    let estimated_peak_bytes =
        static_bytes.saturating_add(activation_bytes_per_sample.saturating_mul(micro_batch as u64));
    Ok(MemoryPlan {
        ram_budget,
        vram_budget,
        system_budget,
        weights_bytes,
        grads_bytes,
        optimizer_bytes,
        activation_bytes_per_sample,
        micro_batch,
        accumulate,
        effective_batch,
        gradient_checkpointing,
        estimated_peak_bytes,
    })
}

struct GradientAdder<'a> {
    incoming: GradientsParams,
    accumulated: &'a mut GradientsParams,
}

impl ModuleVisitor for GradientAdder<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(new_grad) = self.incoming.remove::<D>(param.id) else {
            return;
        };
        if let Some(old_grad) = self.accumulated.remove::<D>(param.id) {
            self.accumulated.register(param.id, old_grad + new_grad);
        } else {
            self.accumulated.register(param.id, new_grad);
        }
    }
}

fn add_gradients(acc: &mut GradientsParams, incoming: GradientsParams, model: &LlmGpt) {
    let mut visitor = GradientAdder {
        incoming,
        accumulated: acc,
    };
    model.visit(&mut visitor);
}

fn log_memory(plan: &MemoryPlan, log: &mut dyn FnMut(&str)) {
    match peak_memory_bytes() {
        Some(measured) => {
            let est = plan.estimated_peak_bytes as f64;
            let meas = measured as f64;
            let error = (est - meas) / meas * 100.0;
            log(&format!(
                "memory: estimated peak {}, measured process peak {} (error {:+.1}%)",
                human_bytes(plan.estimated_peak_bytes),
                human_bytes(measured),
                error
            ));
        }
        None => log(&format!(
            "memory: estimated peak {} (measured peak not available on this OS)",
            human_bytes(plan.estimated_peak_bytes)
        )),
    }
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
    if options.batch_size == 0 && !options.auto_batch {
        return Err(LlmError::new(
            "train() batch must be at least 1",
            "Use batch=8 or batch=auto",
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
    let plan = plan_memory(&model.config, model.inner.num_params(), options)?;
    let train_device = if plan.gradient_checkpointing {
        Device::flex().autodiff().gradient_checkpointing()
    } else {
        Device::flex().autodiff()
    };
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
    if plan.gradient_checkpointing {
        let record = inner.clone().into_record();
        let checkpoint_model = LlmGpt::new(&model.config, &train_device);
        inner = checkpoint_model.try_load_record(record).map_err(|err| {
            LlmError::new(
                format!("could not enable gradient checkpointing: {err}"),
                "Try a smaller model or raise the budget",
            )
        })?;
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
    log(&plan.summary());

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
        log_memory(&plan, log);
        model.inner = inner;
        return Ok(summary);
    }

    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);
    let total = options.steps;
    for step in (start_step + 1)..=total {
        let lr = lr_at(step, total, options.learning_rate);
        let mut loss_total = 0.0f32;
        let mut accumulated_grads = GradientsParams::new();
        for micro in 0..plan.accumulate {
            let step_seed = options
                .seed
                .wrapping_add((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add((micro as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let mut rng = Rng::new(step_seed);
            let (inputs, targets) = data.batch(
                plan.micro_batch,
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
            loss_total += loss.clone().into_scalar::<f32>();
            let scaled = loss.div_scalar(plan.accumulate as f32);
            let grads = GradientsParams::from_grads(scaled.backward(), &inner);
            add_gradients(&mut accumulated_grads, grads, &inner);
        }
        let value = loss_total / plan.accumulate as f32;
        let is_logged =
            step == start_step + 1 || step == total || step % options.log_every.max(1) == 0;
        if is_logged {
            summary.losses.push((step, value));
            log(&format!(
                "step {step}/{total}  loss {value:.4}  lr {lr:.6}  ({:.1}s)",
                started.elapsed().as_secs_f32()
            ));
        }
        inner = optimizer.step(lr, inner, accumulated_grads);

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
    log_memory(&plan, log);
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
