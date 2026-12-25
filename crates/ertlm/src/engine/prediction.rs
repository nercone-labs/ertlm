use std::collections::HashMap;

use crate::errors::EngineError;
use crate::model::Sequence;
use crate::sampler::Sampler;

/// Greedy decoding on an accelerator can reduce a vocabulary row before
/// downloading it. Never reduce a row used for penalties or random draws.
pub(super) enum Prediction {
    Scores(Vec<f32>),
    Greedy(Option<u32>),
}

impl Prediction {
    pub fn forward(sequence: &mut dyn Sequence, tokens: &[u32], greedy: bool) -> Result<Self, EngineError> {
        if greedy {
            sequence.forward_greedy(tokens).map(Self::Greedy)
        } else {
            sequence.forward(tokens).map(Self::Scores)
        }
    }

    pub fn tentative(
        sequence: &mut dyn Sequence,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<Option<Vec<Self>>, EngineError> {
        Ok(if greedy {
            sequence.forward_tentative_greedy(tokens)?.map(|rows| rows.into_iter().map(Self::Greedy).collect())
        } else {
            sequence.forward_tentative(tokens)?.map(|rows| rows.into_iter().map(Self::Scores).collect())
        })
    }

    pub fn fits(&self, vocabulary: usize) -> bool {
        match self {
            Self::Scores(row) => row.len() == vocabulary,
            Self::Greedy(id) => id.is_none_or(|id| (id as usize) < vocabulary),
        }
    }

    /// The next token. A model whose output holds no number to choose from
    /// is broken (its weights, or its state): an error, not a token.
    pub fn sample(&mut self, sampler: &mut Sampler, counts: Option<&HashMap<u32, usize>>) -> Result<u32, EngineError> {
        match self {
            Self::Scores(row) => sampler.sample_counted(row, counts),
            Self::Greedy(id) => *id,
        }
        .ok_or_else(|| {
            EngineError::Invalid("the model computed no finite logit (its weights or its state are broken)".into())
        })
    }
}
