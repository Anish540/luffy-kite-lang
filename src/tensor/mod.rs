//! Burn tensor wrapper for Luffy.
//!
//! All Burn types and calls for Luffy's tensor runtime live in this module so
//! the rest of the compiler and interpreter stays backend-independent.

use std::fmt;

use burn::nn::loss::CrossEntropyLossConfig;
use burn::prelude::*;
use burn::tensor::activation::softmax as burn_softmax;
use burn::tensor::module::{embedding as burn_embedding, layer_norm as burn_layer_norm};
use burn::tensor::{Gradients, Int};

/// Error produced by tensor creation, shape validation, or gradient lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorError {
    pub message: String,
    pub fix: String,
}

impl TensorError {
    fn new(message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            fix: fix.into(),
        }
    }
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for TensorError {}

/// Execution device for Luffy tensors.
#[derive(Debug, Clone)]
pub struct TensorDevice {
    inner: Device,
    autodiff: bool,
}

impl TensorDevice {
    /// CPU device with autodiff enabled so `backward()` can compute gradients.
    pub fn cpu_autodiff() -> Self {
        Self {
            inner: Device::flex().autodiff(),
            autodiff: true,
        }
    }

    /// CPU device without autodiff overhead for inference-only tensors.
    pub fn cpu_eval() -> Self {
        Self {
            inner: Device::flex(),
            autodiff: false,
        }
    }

    pub fn is_autodiff(&self) -> bool {
        self.autodiff
    }
}

#[derive(Debug, Clone)]
enum FloatInner {
    D1(Tensor<1>),
    D2(Tensor<2>),
    D3(Tensor<3>),
    D4(Tensor<4>),
}

/// Rank-erased float tensor (ranks 1..=4) backed by Burn.
#[derive(Debug, Clone)]
pub struct FloatTensor {
    inner: FloatInner,
    device: TensorDevice,
}

#[derive(Debug, Clone)]
enum IntInner {
    D1(Tensor<1, Int>),
    D2(Tensor<2, Int>),
}

/// Rank-erased integer tensor (ranks 1..=2) backed by Burn, used for token IDs and targets.
#[derive(Debug, Clone)]
pub struct IntTensor {
    inner: IntInner,
    device: TensorDevice,
}

/// Gradient store produced by `FloatTensor::backward()`.
pub struct GradStore {
    inner: Gradients,
}

impl fmt::Debug for GradStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GradStore(..)")
    }
}

fn format_shape(shape: &[usize]) -> String {
    let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn validate_shape_data(shape: &[usize], data_len: usize) -> Result<usize, TensorError> {
    if !(1..=4).contains(&shape.len()) {
        return Err(TensorError::new(
            format!(
                "tensor rank {} is not supported (expected 1 to 4)",
                shape.len()
            ),
            "Use a tensor with 1 to 4 dimensions",
        ));
    }
    if shape.contains(&0) {
        return Err(TensorError::new(
            format!(
                "tensor shape {} cannot contain a 0 dimension",
                format_shape(shape)
            ),
            "Make every dimension at least 1",
        ));
    }
    let expected: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            TensorError::new(
                format!("tensor shape {} is too large", format_shape(shape)),
                "Use smaller dimensions that fit in memory",
            )
        })?;
    if expected != data_len {
        return Err(TensorError::new(
            format!(
                "cannot build tensor of shape {} from {} values (expected {})",
                format_shape(shape),
                data_len,
                expected
            ),
            "Match the number of values to the product of the shape",
        ));
    }
    Ok(expected)
}

fn normalize_dim(dim: isize, rank: usize, op: &str) -> Result<usize, TensorError> {
    let rank_i = rank as isize;
    let resolved = if dim < 0 { rank_i + dim } else { dim };
    if resolved < 0 || resolved >= rank_i {
        return Err(TensorError::new(
            format!("{op} dimension {dim} is out of range for rank-{rank} tensor"),
            format!("Use a dimension between -{rank} and {}", rank - 1),
        ));
    }
    Ok(resolved as usize)
}

fn check_same_device(a: &TensorDevice, b: &TensorDevice, op: &str) -> Result<(), TensorError> {
    if a.autodiff != b.autodiff {
        return Err(TensorError::new(
            format!("{op}: tensors must be on the same device mode"),
            "Create both tensors on the same TensorDevice",
        ));
    }
    Ok(())
}

fn check_broadcast_shapes(a: &[usize], b: &[usize], op: &str) -> Result<(), TensorError> {
    if a.len() != b.len() {
        return Err(TensorError::new(
            format!(
                "{op} rank mismatch: left has shape {} (rank {}), right has shape {} (rank {})",
                format_shape(a),
                a.len(),
                format_shape(b),
                b.len()
            ),
            "Reshape or unsqueeze one tensor so both have the same rank",
        ));
    }
    for (axis, (&da, &db)) in a.iter().zip(b.iter()).enumerate() {
        if da != db && da != 1 && db != 1 {
            return Err(TensorError::new(
                format!(
                    "{op} shape mismatch at axis {axis}: {} vs {}",
                    format_shape(a),
                    format_shape(b)
                ),
                "Make matching dimensions equal or size 1 for broadcasting",
            ));
        }
    }
    Ok(())
}

impl FloatTensor {
    /// Create a float tensor from flat row-major `data` and `shape` (ranks 1..=4).
    pub fn from_f32(
        data: Vec<f32>,
        shape: &[usize],
        requires_grad: bool,
        device: &TensorDevice,
    ) -> Result<Self, TensorError> {
        validate_shape_data(shape, data.len())?;
        let d = &device.inner;
        let inner = match shape {
            [d0] => {
                let t = Tensor::<1>::from_data(TensorData::new(data, [*d0]), d);
                FloatInner::D1(if requires_grad { t.require_grad() } else { t })
            }
            [d0, d1] => {
                let t = Tensor::<2>::from_data(TensorData::new(data, [*d0, *d1]), d);
                FloatInner::D2(if requires_grad { t.require_grad() } else { t })
            }
            [d0, d1, d2] => {
                let t = Tensor::<3>::from_data(TensorData::new(data, [*d0, *d1, *d2]), d);
                FloatInner::D3(if requires_grad { t.require_grad() } else { t })
            }
            [d0, d1, d2, d3] => {
                let t = Tensor::<4>::from_data(TensorData::new(data, [*d0, *d1, *d2, *d3]), d);
                FloatInner::D4(if requires_grad { t.require_grad() } else { t })
            }
            _ => unreachable!("rank checked in validate_shape_data"),
        };
        Ok(Self {
            inner,
            device: device.clone(),
        })
    }

    /// Create an all-zeros float tensor of `shape`.
    pub fn zeros(
        shape: &[usize],
        requires_grad: bool,
        device: &TensorDevice,
    ) -> Result<Self, TensorError> {
        let len = validate_shape_data(shape, shape.iter().product())?;
        Self::from_f32(vec![0.0; len], shape, requires_grad, device)
    }

    /// Create an all-ones float tensor of `shape`.
    pub fn ones(
        shape: &[usize],
        requires_grad: bool,
        device: &TensorDevice,
    ) -> Result<Self, TensorError> {
        let len = validate_shape_data(shape, shape.iter().product())?;
        Self::from_f32(vec![1.0; len], shape, requires_grad, device)
    }

    /// Mark this tensor as requiring gradients.
    pub fn require_grad(self) -> Self {
        let inner = match self.inner {
            FloatInner::D1(t) => FloatInner::D1(t.require_grad()),
            FloatInner::D2(t) => FloatInner::D2(t.require_grad()),
            FloatInner::D3(t) => FloatInner::D3(t.require_grad()),
            FloatInner::D4(t) => FloatInner::D4(t.require_grad()),
        };
        Self {
            inner,
            device: self.device,
        }
    }

    pub fn is_require_grad(&self) -> bool {
        match &self.inner {
            FloatInner::D1(t) => t.is_require_grad(),
            FloatInner::D2(t) => t.is_require_grad(),
            FloatInner::D3(t) => t.is_require_grad(),
            FloatInner::D4(t) => t.is_require_grad(),
        }
    }

    pub fn shape(&self) -> Vec<usize> {
        match &self.inner {
            FloatInner::D1(t) => t.dims().to_vec(),
            FloatInner::D2(t) => t.dims().to_vec(),
            FloatInner::D3(t) => t.dims().to_vec(),
            FloatInner::D4(t) => t.dims().to_vec(),
        }
    }

    pub fn rank(&self) -> usize {
        match &self.inner {
            FloatInner::D1(_) => 1,
            FloatInner::D2(_) => 2,
            FloatInner::D3(_) => 3,
            FloatInner::D4(_) => 4,
        }
    }

    pub fn device(&self) -> &TensorDevice {
        &self.device
    }

    /// Copy tensor contents out as row-major `f32` values.
    pub fn to_vec(&self) -> Result<Vec<f32>, TensorError> {
        let data = match &self.inner {
            FloatInner::D1(t) => t.to_data(),
            FloatInner::D2(t) => t.to_data(),
            FloatInner::D3(t) => t.to_data(),
            FloatInner::D4(t) => t.to_data(),
        };
        data.try_into_vec::<f32>().map_err(|err| {
            TensorError::new(
                format!("failed to read float tensor: {err:?}"),
                "Check tensor dtype",
            )
        })
    }

    /// Reshape while keeping total element count unchanged.
    pub fn reshape(&self, new_shape: &[usize]) -> Result<Self, TensorError> {
        let cur_elems: usize = self.shape().iter().product();
        validate_shape_data(new_shape, cur_elems)?;
        let inner = match (&self.inner, new_shape) {
            (FloatInner::D1(t), [d0]) => FloatInner::D1(t.clone().reshape([*d0])),
            (FloatInner::D1(t), [d0, d1]) => FloatInner::D2(t.clone().reshape([*d0, *d1])),
            (FloatInner::D1(t), [d0, d1, d2]) => FloatInner::D3(t.clone().reshape([*d0, *d1, *d2])),
            (FloatInner::D1(t), [d0, d1, d2, d3]) => {
                FloatInner::D4(t.clone().reshape([*d0, *d1, *d2, *d3]))
            }
            (FloatInner::D2(t), [d0]) => FloatInner::D1(t.clone().reshape([*d0])),
            (FloatInner::D2(t), [d0, d1]) => FloatInner::D2(t.clone().reshape([*d0, *d1])),
            (FloatInner::D2(t), [d0, d1, d2]) => FloatInner::D3(t.clone().reshape([*d0, *d1, *d2])),
            (FloatInner::D2(t), [d0, d1, d2, d3]) => {
                FloatInner::D4(t.clone().reshape([*d0, *d1, *d2, *d3]))
            }
            (FloatInner::D3(t), [d0]) => FloatInner::D1(t.clone().reshape([*d0])),
            (FloatInner::D3(t), [d0, d1]) => FloatInner::D2(t.clone().reshape([*d0, *d1])),
            (FloatInner::D3(t), [d0, d1, d2]) => FloatInner::D3(t.clone().reshape([*d0, *d1, *d2])),
            (FloatInner::D3(t), [d0, d1, d2, d3]) => {
                FloatInner::D4(t.clone().reshape([*d0, *d1, *d2, *d3]))
            }
            (FloatInner::D4(t), [d0]) => FloatInner::D1(t.clone().reshape([*d0])),
            (FloatInner::D4(t), [d0, d1]) => FloatInner::D2(t.clone().reshape([*d0, *d1])),
            (FloatInner::D4(t), [d0, d1, d2]) => FloatInner::D3(t.clone().reshape([*d0, *d1, *d2])),
            (FloatInner::D4(t), [d0, d1, d2, d3]) => {
                FloatInner::D4(t.clone().reshape([*d0, *d1, *d2, *d3]))
            }
            _ => unreachable!("rank checked in validate_shape_data"),
        };
        Ok(Self {
            inner,
            device: self.device.clone(),
        })
    }

    /// Sum all elements into a `[1]` scalar-like tensor.
    pub fn sum(&self) -> Self {
        let t = match &self.inner {
            FloatInner::D1(t) => t.clone().sum(),
            FloatInner::D2(t) => t.clone().sum(),
            FloatInner::D3(t) => t.clone().sum(),
            FloatInner::D4(t) => t.clone().sum(),
        };
        Self {
            inner: FloatInner::D1(t),
            device: self.device.clone(),
        }
    }

    /// Mean of all elements into a `[1]` scalar-like tensor.
    pub fn mean(&self) -> Self {
        let t = match &self.inner {
            FloatInner::D1(t) => t.clone().mean(),
            FloatInner::D2(t) => t.clone().mean(),
            FloatInner::D3(t) => t.clone().mean(),
            FloatInner::D4(t) => t.clone().mean(),
        };
        Self {
            inner: FloatInner::D1(t),
            device: self.device.clone(),
        }
    }

    /// Elementwise addition (same shape or same-rank broadcasting).
    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        check_same_device(&self.device, &other.device, "add")?;
        check_broadcast_shapes(&self.shape(), &other.shape(), "add")?;
        let inner = match (&self.inner, &other.inner) {
            (FloatInner::D1(a), FloatInner::D1(b)) => FloatInner::D1(a.clone() + b.clone()),
            (FloatInner::D2(a), FloatInner::D2(b)) => FloatInner::D2(a.clone() + b.clone()),
            (FloatInner::D3(a), FloatInner::D3(b)) => FloatInner::D3(a.clone() + b.clone()),
            (FloatInner::D4(a), FloatInner::D4(b)) => FloatInner::D4(a.clone() + b.clone()),
            _ => unreachable!("ranks checked above"),
        };
        Ok(Self {
            inner,
            device: self.device.clone(),
        })
    }

    /// Matrix multiplication for rank-2 `[M, K] @ [K, N]` or batched rank-3/rank-4 tensors.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        check_same_device(&self.device, &other.device, "matmul")?;
        let a_shape = self.shape();
        let b_shape = other.shape();
        if a_shape.len() != b_shape.len() || a_shape.len() < 2 {
            return Err(TensorError::new(
                format!(
                    "matmul requires two tensors of the same rank >= 2, got {} and {}",
                    format_shape(&a_shape),
                    format_shape(&b_shape)
                ),
                "Reshape both operands to at least 2D with matching batch rank",
            ));
        }
        let rank = a_shape.len();
        let k_left = a_shape[rank - 1];
        let k_right = b_shape[rank - 2];
        if k_left != k_right {
            return Err(TensorError::new(
                format!(
                    "matmul inner dimension mismatch: {} vs {} ({} != {})",
                    format_shape(&a_shape),
                    format_shape(&b_shape),
                    k_left,
                    k_right
                ),
                format!(
                    "Ensure the last axis of the left tensor ({k_left}) equals the second-to-last axis of the right tensor ({k_right})"
                ),
            ));
        }
        for axis in 0..(rank - 2) {
            if a_shape[axis] != b_shape[axis] && a_shape[axis] != 1 && b_shape[axis] != 1 {
                return Err(TensorError::new(
                    format!(
                        "matmul batch mismatch at axis {axis}: {} vs {}",
                        format_shape(&a_shape),
                        format_shape(&b_shape)
                    ),
                    "Make batch dimensions equal or size 1",
                ));
            }
        }
        let inner = match (&self.inner, &other.inner) {
            (FloatInner::D2(a), FloatInner::D2(b)) => FloatInner::D2(a.clone().matmul(b.clone())),
            (FloatInner::D3(a), FloatInner::D3(b)) => FloatInner::D3(a.clone().matmul(b.clone())),
            (FloatInner::D4(a), FloatInner::D4(b)) => FloatInner::D4(a.clone().matmul(b.clone())),
            _ => unreachable!("ranks checked above"),
        };
        Ok(Self {
            inner,
            device: self.device.clone(),
        })
    }

    /// Softmax along `dim` (supports negative indexing such as `-1`).
    pub fn softmax(&self, dim: isize) -> Result<Self, TensorError> {
        let axis = normalize_dim(dim, self.rank(), "softmax")?;
        let inner = match &self.inner {
            FloatInner::D1(t) => FloatInner::D1(burn_softmax(t.clone(), axis)),
            FloatInner::D2(t) => FloatInner::D2(burn_softmax(t.clone(), axis)),
            FloatInner::D3(t) => FloatInner::D3(burn_softmax(t.clone(), axis)),
            FloatInner::D4(t) => FloatInner::D4(burn_softmax(t.clone(), axis)),
        };
        Ok(Self {
            inner,
            device: self.device.clone(),
        })
    }

    /// Layer normalization over the last dimension.
    ///
    /// `gamma` (and optional `beta`) must have shape `[last_dim]`.
    pub fn layer_norm(
        &self,
        gamma: &Self,
        beta: Option<&Self>,
        eps: f64,
    ) -> Result<Self, TensorError> {
        check_same_device(&self.device, &gamma.device, "layer_norm")?;
        let x_shape = self.shape();
        let last_dim = *x_shape.last().expect("shape is non-empty");
        let g_shape = gamma.shape();
        let FloatInner::D1(g) = &gamma.inner else {
            return Err(TensorError::new(
                format!(
                    "layer_norm gamma must be 1D [{}], got {}",
                    last_dim,
                    format_shape(&g_shape)
                ),
                format!("Pass a 1D gamma tensor of shape [{last_dim}]"),
            ));
        };
        if g_shape != [last_dim] {
            return Err(TensorError::new(
                format!(
                    "layer_norm gamma shape mismatch: expected [{}], got {}",
                    last_dim,
                    format_shape(&g_shape)
                ),
                format!("Create gamma with shape [{last_dim}]"),
            ));
        }
        let b = match beta {
            Some(beta_tensor) => {
                check_same_device(&self.device, &beta_tensor.device, "layer_norm")?;
                let b_shape = beta_tensor.shape();
                let FloatInner::D1(b_inner) = &beta_tensor.inner else {
                    return Err(TensorError::new(
                        format!(
                            "layer_norm beta must be 1D [{}], got {}",
                            last_dim,
                            format_shape(&b_shape)
                        ),
                        format!("Pass a 1D beta tensor of shape [{last_dim}]"),
                    ));
                };
                if b_shape != [last_dim] {
                    return Err(TensorError::new(
                        format!(
                            "layer_norm beta shape mismatch: expected [{}], got {}",
                            last_dim,
                            format_shape(&b_shape)
                        ),
                        format!("Create beta with shape [{last_dim}]"),
                    ));
                }
                Some(b_inner.clone())
            }
            None => None,
        };

        let inner = match &self.inner {
            FloatInner::D1(x) => FloatInner::D1(burn_layer_norm(x.clone(), g.clone(), b, eps)),
            FloatInner::D2(x) => FloatInner::D2(burn_layer_norm(x.clone(), g.clone(), b, eps)),
            FloatInner::D3(x) => FloatInner::D3(burn_layer_norm(x.clone(), g.clone(), b, eps)),
            FloatInner::D4(x) => FloatInner::D4(burn_layer_norm(x.clone(), g.clone(), b, eps)),
        };
        Ok(Self {
            inner,
            device: self.device.clone(),
        })
    }

    /// Embedding lookup: `weights` of shape `[vocab, dim]` and 2D `indices` of shape `[batch, seq]`.
    pub fn embedding(weights: &Self, indices: &IntTensor) -> Result<Self, TensorError> {
        check_same_device(&weights.device, &indices.device, "embedding")?;
        let w_shape = weights.shape();
        let FloatInner::D2(w) = &weights.inner else {
            return Err(TensorError::new(
                format!(
                    "embedding weights must be 2D [vocab, dim], got {}",
                    format_shape(&w_shape)
                ),
                "Pass a 2D weight matrix [vocab, dim]",
            ));
        };
        let i_shape = indices.shape();
        let IntInner::D2(idx) = &indices.inner else {
            return Err(TensorError::new(
                format!(
                    "embedding indices must be 2D [batch, seq], got {}",
                    format_shape(&i_shape)
                ),
                "Reshape indices to [batch, seq]",
            ));
        };
        let vocab = w_shape[0];
        let raw_ids = indices.to_vec()?;
        for &id in &raw_ids {
            if id < 0 || (id as usize) >= vocab {
                return Err(TensorError::new(
                    format!("embedding index {id} is out of range for vocab size {vocab}"),
                    format!("Use token indices in 0..{vocab}"),
                ));
            }
        }
        let out = burn_embedding(w.clone(), idx.clone());
        Ok(Self {
            inner: FloatInner::D3(out),
            device: weights.device.clone(),
        })
    }

    /// Mean cross-entropy loss for `logits` of shape `[N, C]` and 1D `targets` of shape `[N]`.
    pub fn cross_entropy(logits: &Self, targets: &IntTensor) -> Result<Self, TensorError> {
        check_same_device(&logits.device, &targets.device, "cross_entropy")?;
        let l_shape = logits.shape();
        let FloatInner::D2(l) = &logits.inner else {
            return Err(TensorError::new(
                format!(
                    "cross_entropy logits must be 2D [N, C], got {}",
                    format_shape(&l_shape)
                ),
                "Reshape logits to [batch * seq, vocab]",
            ));
        };
        let t_shape = targets.shape();
        let IntInner::D1(t) = &targets.inner else {
            return Err(TensorError::new(
                format!(
                    "cross_entropy targets must be 1D [N], got {}",
                    format_shape(&t_shape)
                ),
                "Reshape targets to [N]",
            ));
        };
        if l_shape[0] != t_shape[0] {
            return Err(TensorError::new(
                format!(
                    "cross_entropy batch size mismatch: logits has {} rows, targets has {}",
                    l_shape[0], t_shape[0]
                ),
                "Match the first dimension of logits and targets",
            ));
        }
        let classes = l_shape[1];
        for &target in &targets.to_vec()? {
            if target < 0 || (target as usize) >= classes {
                return Err(TensorError::new(
                    format!("cross_entropy target {target} is out of range for {classes} classes"),
                    format!("Use target class indices in 0..{classes}"),
                ));
            }
        }
        let loss_fn = CrossEntropyLossConfig::new().init(&logits.device.inner);
        let loss = loss_fn.forward(l.clone(), t.clone());
        Ok(Self {
            inner: FloatInner::D1(loss),
            device: logits.device.clone(),
        })
    }

    /// Run reverse-mode autodiff from a scalar `[1]` tensor.
    pub fn backward(&self) -> Result<GradStore, TensorError> {
        if !self.device.autodiff {
            return Err(TensorError::new(
                "backward() requires an autodiff device",
                "Create tensors on TensorDevice::cpu_autodiff()",
            ));
        }
        let shape = self.shape();
        let elems: usize = shape.iter().product();
        if elems != 1 {
            return Err(TensorError::new(
                format!(
                    "backward() requires a scalar tensor with 1 element, got shape {}",
                    format_shape(&shape)
                ),
                "Reduce to a scalar first with .sum() or .mean()",
            ));
        }
        let inner = match &self.inner {
            FloatInner::D1(t) => t.backward(),
            FloatInner::D2(t) => t.backward(),
            FloatInner::D3(t) => t.backward(),
            FloatInner::D4(t) => t.backward(),
        };
        Ok(GradStore { inner })
    }
}

impl IntTensor {
    /// Create an integer tensor from row-major `i32` values and `shape` (ranks 1..=2).
    pub fn from_i32(
        data: Vec<i32>,
        shape: &[usize],
        device: &TensorDevice,
    ) -> Result<Self, TensorError> {
        if !(1..=2).contains(&shape.len()) {
            return Err(TensorError::new(
                format!(
                    "int tensor rank {} is not supported (expected 1 or 2)",
                    shape.len()
                ),
                "Use a 1D or 2D integer tensor",
            ));
        }
        validate_shape_data(shape, data.len())?;
        let d = &device.inner;
        let inner = match shape {
            [d0] => IntInner::D1(Tensor::<1, Int>::from_data(TensorData::new(data, [*d0]), d)),
            [d0, d1] => IntInner::D2(Tensor::<2, Int>::from_data(
                TensorData::new(data, [*d0, *d1]),
                d,
            )),
            _ => unreachable!("rank checked above"),
        };
        Ok(Self {
            inner,
            device: device.clone(),
        })
    }

    pub fn shape(&self) -> Vec<usize> {
        match &self.inner {
            IntInner::D1(t) => t.dims().to_vec(),
            IntInner::D2(t) => t.dims().to_vec(),
        }
    }

    pub fn rank(&self) -> usize {
        match &self.inner {
            IntInner::D1(_) => 1,
            IntInner::D2(_) => 2,
        }
    }

    pub fn to_vec(&self) -> Result<Vec<i32>, TensorError> {
        let data = match &self.inner {
            IntInner::D1(t) => t.to_data(),
            IntInner::D2(t) => t.to_data(),
        };
        data.convert::<i32>().try_into_vec::<i32>().map_err(|err| {
            TensorError::new(
                format!("failed to read int tensor: {err:?}"),
                "Check tensor dtype",
            )
        })
    }
}

impl GradStore {
    /// Retrieve the gradient computed for `tensor`, or `None` if it did not participate.
    pub fn grad(&self, tensor: &FloatTensor) -> Result<Option<FloatTensor>, TensorError> {
        if !tensor.device.autodiff {
            return Err(TensorError::new(
                "cannot read gradients from a non-autodiff tensor",
                "Create tensors on TensorDevice::cpu_autodiff()",
            ));
        }
        let inner = match &tensor.inner {
            FloatInner::D1(t) => t.grad(&self.inner).map(FloatInner::D1),
            FloatInner::D2(t) => t.grad(&self.inner).map(FloatInner::D2),
            FloatInner::D3(t) => t.grad(&self.inner).map(FloatInner::D3),
            FloatInner::D4(t) => t.grad(&self.inner).map(FloatInner::D4),
        };
        Ok(inner.map(|g| FloatTensor {
            inner: g,
            device: TensorDevice::cpu_eval(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], rtol: f32, atol: f32) {
        assert_eq!(actual.len(), expected.len(), "length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let tol = atol + rtol * e.abs();
            assert!(
                (a - e).abs() <= tol,
                "index {i}: actual {a} != expected {e} (tol {tol})"
            );
        }
    }

    #[test]
    fn create_and_shape_errors() {
        let dev = TensorDevice::cpu_autodiff();
        let z = FloatTensor::zeros(&[2, 3], false, &dev).unwrap();
        assert_eq!(z.shape(), vec![2, 3]);
        assert_eq!(z.to_vec().unwrap(), vec![0.0; 6]);

        let o = FloatTensor::ones(&[3], true, &dev).unwrap();
        assert!(o.is_require_grad());
        assert_eq!(o.to_vec().unwrap(), vec![1.0, 1.0, 1.0]);

        let err = FloatTensor::from_f32(vec![1.0, 2.0], &[2, 2], false, &dev).unwrap_err();
        assert!(err.message.contains("cannot build tensor of shape [2, 2]"));
    }

    #[test]
    fn matmul_and_add_forward_and_gradients() {
        let dev = TensorDevice::cpu_autodiff();
        let a = FloatTensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], &[2, 2], true, &dev).unwrap();
        let b = FloatTensor::from_f32(vec![5.0, 6.0, 7.0, 8.0], &[2, 2], true, &dev).unwrap();
        let bias = FloatTensor::from_f32(vec![0.5, -0.5], &[1, 2], true, &dev).unwrap();

        let out = a.matmul(&b).unwrap().add(&bias).unwrap();
        assert_eq!(out.shape(), vec![2, 2]);
        assert_close(
            &out.to_vec().unwrap(),
            &[19.5, 21.5, 43.5, 49.5],
            1e-5,
            1e-5,
        );

        let loss = out.sum();
        let grads = loss.backward().unwrap();

        // d(sum(A @ B + bias))/dA = ones(2, 2) @ B^T = [[5+6, 7+8], [5+6, 7+8]] = [[11, 15], [11, 15]]
        let ga = grads.grad(&a).unwrap().unwrap().to_vec().unwrap();
        assert_close(&ga, &[11.0, 15.0, 11.0, 15.0], 1e-4, 1e-4);

        // d(sum(A @ B + bias))/dB = A^T @ ones(2, 2) = [[1+3, 1+3], [2+4, 2+4]] = [[4, 4], [6, 6]]
        let gb = grads.grad(&b).unwrap().unwrap().to_vec().unwrap();
        assert_close(&gb, &[4.0, 4.0, 6.0, 6.0], 1e-4, 1e-4);

        // bias [1, 2] broadcast across 2 rows -> gradient is [2, 2]
        let gbias = grads.grad(&bias).unwrap().unwrap().to_vec().unwrap();
        assert_close(&gbias, &[2.0, 2.0], 1e-4, 1e-4);
    }

    #[test]
    fn matmul_and_add_report_clear_shape_mismatch() {
        let dev = TensorDevice::cpu_eval();
        let a = FloatTensor::ones(&[2, 3], false, &dev).unwrap();
        let b = FloatTensor::ones(&[4, 2], false, &dev).unwrap();
        let mm_err = a.matmul(&b).unwrap_err();
        assert!(mm_err.message.contains("matmul inner dimension mismatch"));

        let add_err = a.add(&b).unwrap_err();
        assert!(add_err.message.contains("add shape mismatch"));
    }

    #[test]
    fn softmax_layer_norm_embedding_and_cross_entropy_with_backward() {
        let dev = TensorDevice::cpu_autodiff();

        // 1. Embedding + LayerNorm + linear projection + CrossEntropy
        let emb_w =
            FloatTensor::from_f32(vec![0.2, -0.4, 0.6, 0.8, -0.1, 0.3], &[3, 2], true, &dev)
                .unwrap();
        let ids = IntTensor::from_i32(vec![0, 2], &[1, 2], &dev).unwrap();
        let embedded = FloatTensor::embedding(&emb_w, &ids).unwrap();
        assert_eq!(embedded.shape(), vec![1, 2, 2]);
        assert_close(
            &embedded.to_vec().unwrap(),
            &[0.2, -0.4, -0.1, 0.3],
            1e-5,
            1e-5,
        );

        let gamma = FloatTensor::ones(&[2], true, &dev).unwrap();
        let beta = FloatTensor::zeros(&[2], true, &dev).unwrap();
        let normed = embedded.layer_norm(&gamma, Some(&beta), 1e-5).unwrap();
        let normed_2d = normed.reshape(&[2, 2]).unwrap();

        let proj = FloatTensor::from_f32(vec![0.5, -0.2, 0.3, 0.7, -0.4, 0.1], &[2, 3], true, &dev)
            .unwrap();
        let logits = normed_2d.matmul(&proj).unwrap();
        let probs = logits.softmax(-1).unwrap();
        let p_vec = probs.to_vec().unwrap();
        assert_close(
            &[
                p_vec[0] + p_vec[1] + p_vec[2],
                p_vec[3] + p_vec[4] + p_vec[5],
            ],
            &[1.0, 1.0],
            1e-5,
            1e-5,
        );

        let targets = IntTensor::from_i32(vec![1, 2], &[2], &dev).unwrap();
        let loss = FloatTensor::cross_entropy(&logits, &targets).unwrap();
        let grads = loss.backward().unwrap();

        let g_proj = grads.grad(&proj).unwrap().unwrap().to_vec().unwrap();
        let g_emb = grads.grad(&emb_w).unwrap().unwrap().to_vec().unwrap();
        let g_gamma = grads.grad(&gamma).unwrap().unwrap().to_vec().unwrap();

        // Finite-difference check on proj[0]
        let eps = 1e-3f32;
        let eval_loss = |proj_delta: f32| -> f32 {
            let mut pv = vec![0.5, -0.2, 0.3, 0.7, -0.4, 0.1];
            pv[0] += proj_delta;
            let d = TensorDevice::cpu_eval();
            let ew =
                FloatTensor::from_f32(vec![0.2, -0.4, 0.6, 0.8, -0.1, 0.3], &[3, 2], false, &d)
                    .unwrap();
            let id = IntTensor::from_i32(vec![0, 2], &[1, 2], &d).unwrap();
            let em = FloatTensor::embedding(&ew, &id).unwrap();
            let ga = FloatTensor::ones(&[2], false, &d).unwrap();
            let be = FloatTensor::zeros(&[2], false, &d).unwrap();
            let nm = em
                .layer_norm(&ga, Some(&be), 1e-5)
                .unwrap()
                .reshape(&[2, 2])
                .unwrap();
            let pr = FloatTensor::from_f32(pv, &[2, 3], false, &d).unwrap();
            let lg = nm.matmul(&pr).unwrap();
            let tg = IntTensor::from_i32(vec![1, 2], &[2], &d).unwrap();
            FloatTensor::cross_entropy(&lg, &tg)
                .unwrap()
                .to_vec()
                .unwrap()[0]
        };
        let num_grad_0 = (eval_loss(eps) - eval_loss(-eps)) / (2.0 * eps);
        assert_close(&[g_proj[0]], &[num_grad_0], 1e-3, 1e-3);

        // Embedding row 1 was unused -> zero (or None) gradient; rows 0 and 2 non-zero
        assert!(g_emb[0].abs() > 1e-5 || g_emb[4].abs() > 1e-5);
        assert_close(&[g_emb[2], g_emb[3]], &[0.0, 0.0], 1e-6, 1e-6);
        assert_eq!(g_gamma.len(), 2);
    }
}
