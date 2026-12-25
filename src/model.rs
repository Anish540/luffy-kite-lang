use burn::config::Config;
use burn::module::Module;
use burn::nn::attention::{
    MhaInput, MultiHeadAttention, MultiHeadAttentionConfig, generate_autoregressive_mask,
};
use burn::nn::transformer::{PositionWiseFeedForward, PositionWiseFeedForwardConfig};
use burn::nn::{
    Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::prelude::*;
use burn::tensor::{Bool, Int};

fn gpt_initializer() -> Initializer {
    Initializer::Normal {
        mean: 0.0,
        std: 0.02,
    }
}

/// Configuration for a small GPT-style character model.
#[derive(Config, Debug)]
pub struct TinyGptConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    #[config(default = 4)]
    pub n_heads: usize,
    #[config(default = 2)]
    pub n_layers: usize,
    #[config(default = 128)]
    pub block_size: usize,
    #[config(default = 0.0)]
    pub dropout: f64,
}

/// Pre-norm transformer block: causal self-attention then a feed-forward network.
#[derive(Module, Debug)]
pub struct GptBlock {
    norm_1: LayerNorm,
    attn: MultiHeadAttention,
    norm_2: LayerNorm,
    pwff: PositionWiseFeedForward,
}

impl GptBlock {
    fn new(config: &TinyGptConfig, device: &Device) -> Self {
        let d_ff = config.d_model * 4;
        Self {
            norm_1: LayerNormConfig::new(config.d_model).init(device),
            attn: MultiHeadAttentionConfig::new(config.d_model, config.n_heads)
                .with_dropout(config.dropout)
                .with_initializer(gpt_initializer())
                .init(device),
            norm_2: LayerNormConfig::new(config.d_model).init(device),
            pwff: PositionWiseFeedForwardConfig::new(config.d_model, d_ff)
                .with_dropout(config.dropout)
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

/// Tiny decoder-only transformer that predicts the next character.
#[derive(Module, Debug)]
pub struct TinyGpt {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<GptBlock>,
    final_norm: LayerNorm,
    head: Linear,
    block_size: usize,
    vocab_size: usize,
}

impl TinyGptConfig {
    pub fn init(&self, device: &Device) -> TinyGpt {
        assert!(self.n_heads > 0, "n_heads must be positive");
        assert!(
            self.d_model.is_multiple_of(self.n_heads),
            "d_model ({}) must be divisible by n_heads ({})",
            self.d_model,
            self.n_heads
        );
        assert!(self.block_size > 0, "block_size must be positive");
        let token_embedding = EmbeddingConfig::new(self.vocab_size, self.d_model)
            .with_initializer(gpt_initializer())
            .init(device);
        let position_embedding = EmbeddingConfig::new(self.block_size, self.d_model)
            .with_initializer(gpt_initializer())
            .init(device);
        let blocks = (0..self.n_layers)
            .map(|_| GptBlock::new(self, device))
            .collect();
        let final_norm = LayerNormConfig::new(self.d_model).init(device);
        let head = LinearConfig::new(self.d_model, self.vocab_size)
            .with_bias(false)
            .with_initializer(gpt_initializer())
            .init(device);
        TinyGpt {
            token_embedding,
            position_embedding,
            blocks,
            final_norm,
            head,
            block_size: self.block_size,
            vocab_size: self.vocab_size,
        }
    }
}

impl TinyGpt {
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
            "sequence length {seq} exceeds block size {}",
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
        self.head.forward(x)
    }
}
