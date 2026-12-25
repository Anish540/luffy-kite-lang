use std::collections::HashMap;
use std::ops::Range;

use burn::prelude::*;
use burn::tensor::{Int, TensorData};

use crate::rng::Rng;

/// A plain-text corpus with a character vocabulary and integer token ids.
#[derive(Debug, Clone)]
pub struct CharData {
    itos: Vec<char>,
    stoi: HashMap<char, usize>,
    ids: Vec<usize>,
    train_len: usize,
}

impl CharData {
    /// Build the vocabulary from the text and reserve the last 10% for validation.
    pub fn from_text(text: &str) -> Self {
        let mut itos: Vec<char> = text.chars().collect();
        itos.sort_unstable();
        itos.dedup();
        let stoi: HashMap<char, usize> = itos.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let ids: Vec<usize> = text.chars().map(|c| stoi[&c]).collect();
        let train_len = ids.len() * 9 / 10;
        Self {
            itos,
            stoi,
            ids,
            train_len,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.itos.len()
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn train_range(&self) -> Range<usize> {
        0..self.train_len
    }

    pub fn val_range(&self) -> Range<usize> {
        self.train_len..self.ids.len()
    }

    /// Characters not present in the corpus are skipped.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| self.stoi.get(&c).copied())
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&id| {
                *self
                    .itos
                    .get(id)
                    .unwrap_or_else(|| panic!("token id {id} is outside the vocabulary"))
            })
            .collect()
    }

    /// Sample `batch` random windows of `block` tokens from `range`.
    ///
    /// Returns `(inputs, targets)` tensors of shape `[batch, block]`; targets are
    /// the inputs shifted one token to the right.
    pub fn batch(
        &self,
        range: &Range<usize>,
        batch: usize,
        block: usize,
        rng: &mut Rng,
        device: &Device,
    ) -> (Tensor<2, Int>, Tensor<2, Int>) {
        assert!(batch > 0 && block > 0, "batch and block must be positive");
        let available = range.len();
        assert!(
            available > block + 1,
            "range of {available} tokens is too small for a block of {block}"
        );
        let max_offset = available - block - 1;
        let mut inputs = Vec::with_capacity(batch * block);
        let mut targets = Vec::with_capacity(batch * block);
        for _ in 0..batch {
            let start = range.start + rng.below(max_offset + 1);
            for t in 0..block {
                inputs.push(self.ids[start + t] as i32);
                targets.push(self.ids[start + t + 1] as i32);
            }
        }
        let inputs = Tensor::<2, Int>::from_data(TensorData::new(inputs, [batch, block]), device);
        let targets = Tensor::<2, Int>::from_data(TensorData::new(targets, [batch, block]), device);
        (inputs, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::CharData;
    use crate::rng::Rng;
    use burn::prelude::*;

    #[test]
    fn round_trips_text_and_batches() {
        let text = "abcabcabcabcabc\nabcabcabcabcabc\n";
        let data = CharData::from_text(text);
        assert_eq!(data.vocab_size(), 4);
        assert_eq!(data.len(), text.len());

        let ids = data.encode("cab");
        assert_eq!(data.decode(&ids), "cab");
        assert!(data.encode("xyz").is_empty(), "unknown chars are skipped");

        let device = Device::flex();
        let mut rng = Rng::new(3);
        let (inputs, targets) = data.batch(&data.train_range(), 2, 4, &mut rng, &device);
        assert_eq!(inputs.dims(), [2, 4]);
        assert_eq!(targets.dims(), [2, 4]);

        let input_ids = inputs.into_data().try_to_vec::<i32>().expect("input ids");
        let target_ids = targets.into_data().try_to_vec::<i32>().expect("target ids");
        let corpus: Vec<i32> = text
            .chars()
            .map(|c| data.encode(&c.to_string())[0] as i32)
            .collect();
        for row in 0..2 {
            let input_row = &input_ids[row * 4..(row + 1) * 4];
            let target_row = &target_ids[row * 4..(row + 1) * 4];
            let start = corpus
                .windows(4)
                .position(|w| w == input_row)
                .expect("input row should come from the corpus");
            assert_eq!(target_row, &corpus[start + 1..start + 5]);
        }
    }
}
