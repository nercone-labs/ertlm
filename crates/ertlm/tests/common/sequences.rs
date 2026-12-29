//! What every sequence of every model must do.

use std::sync::Arc;

use ertlm::{Model, Sequence};

pub struct Sequences;

/// Small numbers from a seed.
struct Numbers(u64);

impl Numbers {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % limit
    }
}

impl Sequences {
    const CAPACITY: usize = 300;

    /// Sequences that are copied, given tokens in passes of any length, rewound after tentative ones, asked for
    /// guesses and given tokens that do not exist predict what a new one does that is
    /// given their tokens at once.
    pub fn equal_new_ones(model: &Arc<dyn Model>, seeds: std::ops::Range<u64>) {
        let vocabulary = model.info().vocabulary_size;
        for seed in seeds {
            let mut numbers = Numbers(seed * 7919 + 1);
            let drafts = numbers.below(2) == 0;
            let new = || {
                let mut sequence = Arc::clone(model).new_sequence(Sequences::CAPACITY).unwrap();
                sequence.enable_drafts(drafts);
                sequence
            };
            let mut sequences: Vec<(Vec<u32>, Box<dyn Sequence>)> = vec![(Vec::new(), new())];
            for step in 0..25 {
                let longest = [1, 4, 20, 60][numbers.below(4)];
                let length = 1 + numbers.below(longest);
                let tokens: Vec<u32> = (0..length).map(|_| numbers.below(vocabulary) as u32).collect();
                let at = numbers.below(sequences.len());
                let (given, sequence) = &mut sequences[at];
                if given.len() + length + 8 > Sequences::CAPACITY {
                    continue;
                }
                let mut predicted: Option<Vec<f32>> = None;
                let mut kept = length;
                match numbers.below(7) {
                    0 => sequence.advance(&tokens).unwrap(),
                    1 => predicted = Some(sequence.forward(&tokens).unwrap()),
                    2 => predicted = sequence.forward_all(&tokens).unwrap().pop(),
                    3 | 4 => match sequence.forward_tentative(&tokens).unwrap() {
                        Some(mut rows) => {
                            kept = 1 + numbers.below(length);
                            sequence.rewind(kept).unwrap();
                            predicted = Some(rows.swap_remove(kept - 1));
                        }
                        None => kept = 0,
                    },
                    5 => {
                        sequence.draft(tokens[0], length.min(8)).unwrap();
                        assert!(sequence.forward(&[tokens[0], vocabulary as u32]).is_err());
                        kept = 0;
                    }
                    _ => {
                        let copy = (given.clone(), sequence.snapshot().unwrap());
                        if sequences.len() == 4 {
                            sequences.remove(numbers.below(4));
                        }
                        sequences.push(copy);
                        continue;
                    }
                }
                given.extend(&tokens[..kept]);
                assert_eq!(sequence.len(), given.len());
                if let Some(predicted) = predicted {
                    let expected = new().forward(given).unwrap();
                    let largest = expected.iter().fold(0.0f32, |most, v| most.max(v.abs()));
                    let difference = predicted.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                    let what = format!("seed {seed}, step {step}, {} tokens", given.len());
                    assert!(difference <= 0.01 * largest, "{what}: logits differ by {difference} of {largest}");
                }
            }
        }
    }
}
