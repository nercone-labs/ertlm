//! Sampling: each step does what its definition says.

use ertlm::{Sampler, SamplerConfig};

struct Draw;

impl Draw {
    const LOGITS: [f32; 5] = [0.1, 9.0, -2.0, 0.5, 0.3];

    fn counts(config: SamplerConfig, logits: &[f32], draws: usize) -> Vec<usize> {
        let mut sampler: Sampler = Sampler::new(config);
        let mut counts: Vec<usize> = vec![0; logits.len()];
        for _ in 0..draws {
            counts[sampler.sample(&mut logits.to_vec(), &[]) as usize] += 1;
        }
        counts
    }
}

#[test]
fn zero_and_tiny_temperatures_pick_the_most_likely() {
    for temperature in [0.0, 1e-40, 1e-30, 1e-6] {
        for top_p in [1.0, 0.9] {
            let config = SamplerConfig { temperature, top_p, seed: Some(3), ..SamplerConfig::default() };
            let counts: Vec<usize> = Draw::counts(config, &Draw::LOGITS, 50);
            assert_eq!(counts[1], 50, "temperature {temperature}, top_p {top_p}: {counts:?}");
        }
    }
}

#[test]
fn draws_follow_the_softmax() {
    let logits: [f32; 3] = [0.0, (2.0f32).ln(), (3.0f32).ln()];
    let draws: usize = 60_000;
    let counts: Vec<usize> = Draw::counts(SamplerConfig { seed: Some(7), ..SamplerConfig::default() }, &logits, draws);
    for (i, expected) in [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0].iter().enumerate() {
        let observed: f64 = counts[i] as f64 / draws as f64;
        assert!((observed - expected).abs() < 0.01, "token {i}: {observed} vs {expected}");
    }
}

#[test]
fn temperature_two_flattens() {
    // At temperature 2 the probabilities are proportional to sqrt(e^l).
    let logits: [f32; 2] = [0.0, (4.0f32).ln()];
    let draws: usize = 60_000;
    let config = SamplerConfig { temperature: 2.0, seed: Some(11), ..SamplerConfig::default() };
    let counts: Vec<usize> = Draw::counts(config, &logits, draws);
    let observed: f64 = counts[1] as f64 / draws as f64;
    assert!((observed - 2.0 / 3.0).abs() < 0.01, "{observed}");
}

#[test]
fn truncations_keep_only_what_they_allow() {
    let logits: [f32; 4] = [(1.0f32).ln(), (2.0f32).ln(), (3.0f32).ln(), (4.0f32).ln()];
    // top-k 2 keeps tokens 3 and 2.
    let counts = Draw::counts(SamplerConfig { top_k: 2, seed: Some(1), ..SamplerConfig::default() }, &logits, 2000);
    assert_eq!(counts[0] + counts[1], 0);
    // top-p 0.5 keeps token 3 (0.4) and then 2 (0.3), reaching 0.7.
    let counts = Draw::counts(SamplerConfig { top_p: 0.5, seed: Some(1), ..SamplerConfig::default() }, &logits, 2000);
    assert_eq!(counts[0] + counts[1], 0);
    assert!(counts[2] > 0 && counts[3] > 0);
    // min-p 0.6 keeps tokens at least 0.6 times as likely as the best: 3 and 4.
    let counts = Draw::counts(SamplerConfig { min_p: 0.6, seed: Some(1), ..SamplerConfig::default() }, &logits, 2000);
    assert_eq!(counts[0] + counts[1], 0);
}

#[test]
fn a_seed_repeats() {
    let config = SamplerConfig { seed: Some(42), ..SamplerConfig::default() };
    assert_eq!(Draw::counts(config.clone(), &Draw::LOGITS, 200), Draw::counts(config, &Draw::LOGITS, 200));
}

#[test]
fn penalties_apply_to_history() {
    let mut sampler: Sampler = Sampler::new(SamplerConfig { presence_penalty: 100.0, ..SamplerConfig::greedy() });
    assert_eq!(sampler.sample(&mut Draw::LOGITS.to_vec(), &[1]), 3);
    let mut sampler: Sampler = Sampler::new(SamplerConfig { repetition_penalty: 100.0, ..SamplerConfig::greedy() });
    assert_eq!(sampler.sample(&mut Draw::LOGITS.to_vec(), &[1]), 3);
    let mut sampler: Sampler = Sampler::new(SamplerConfig { frequency_penalty: 4.0, ..SamplerConfig::greedy() });
    assert_eq!(sampler.sample(&mut Draw::LOGITS.to_vec(), &[1]), 1);
    assert_eq!(sampler.sample(&mut Draw::LOGITS.to_vec(), &[1, 1, 1]), 3);
}

#[test]
fn invalid_settings_are_refused() {
    for bad in [
        SamplerConfig { temperature: -1.0, ..SamplerConfig::default() },
        SamplerConfig { temperature: f32::NAN, ..SamplerConfig::default() },
        SamplerConfig { top_p: -0.1, ..SamplerConfig::default() },
        SamplerConfig { top_p: 1.5, ..SamplerConfig::default() },
        SamplerConfig { top_p: f32::NAN, ..SamplerConfig::default() },
        SamplerConfig { min_p: -0.1, ..SamplerConfig::default() },
        SamplerConfig { repetition_penalty: 0.0, ..SamplerConfig::default() },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

/// A vocabulary of `n` tokens whose first tokens have the given
/// probabilities and whose other tokens share the rest evenly.
fn vocabulary(n: usize, first: &[f64]) -> Vec<f32> {
    let rest: f64 = (1.0 - first.iter().sum::<f64>()) / (n - first.len()) as f64;
    (0..n).map(|i| first.get(i).copied().unwrap_or(rest).ln() as f32).collect()
}

#[test]
fn top_p_of_zero_and_one_are_the_ends_of_its_range() {
    // The OpenAI and Anthropic APIs take top_p from 0 to 1: 0 leaves the
    // most likely token alone, 1 leaves every token.
    assert!(SamplerConfig { top_p: 0.0, ..SamplerConfig::default() }.validate().is_ok());
    let logits: Vec<f32> = vocabulary(1000, &[0.2, 0.3, 0.1]);
    let counts = Draw::counts(SamplerConfig { top_p: 0.0, seed: Some(5), ..SamplerConfig::default() }, &logits, 500);
    assert_eq!(counts[1], 500);
    let counts = Draw::counts(SamplerConfig { top_p: 1.0, seed: Some(5), ..SamplerConfig::default() }, &logits, 4000);
    assert!(counts[3..].iter().sum::<usize>() > 1000, "the other tokens hold 0.4");
}

#[test]
fn top_p_keeps_the_smallest_set_that_reaches_it_in_a_large_vocabulary() {
    // 0.5 + 0.3 is short of 0.9; with 0.15 it is reached: three tokens
    // stay, drawn in the proportion 0.5 : 0.3 : 0.15.
    let logits: Vec<f32> = vocabulary(5000, &[0.3, 0.5, 0.15]);
    let draws: usize = 12_000;
    for top_k in [0, 5000, 100] {
        let config = SamplerConfig { top_p: 0.9, top_k, seed: Some(9), ..SamplerConfig::default() };
        let counts: Vec<usize> = Draw::counts(config, &logits, draws);
        assert_eq!(counts[3..].iter().sum::<usize>(), 0, "top_k {top_k}");
        for (i, p) in [0.3, 0.5, 0.15].iter().enumerate() {
            let observed: f64 = counts[i] as f64 / draws as f64;
            assert!((observed - p / 0.95).abs() < 0.02, "top_k {top_k}, token {i}: {observed}");
        }
    }
    // A flat distribution: top-p 0.5 keeps half of the tokens, the first by id.
    let flat: Vec<f32> = vec![1.5; 2000];
    let counts = Draw::counts(SamplerConfig { top_p: 0.5, seed: Some(2), ..SamplerConfig::default() }, &flat, 20_000);
    assert_eq!(counts[1000..].iter().sum::<usize>(), 0);
    assert!(counts[..1000].iter().all(|c| *c > 0));
}

#[test]
fn each_truncation_works_on_what_the_one_before_left() {
    // Probabilities 0.5, 0.2, 0.1 and ten of 0.02. min-p 0.15 leaves the
    // first three (0.1 >= 0.15 x 0.5), whose shares are 0.625, 0.25, 0.125;
    // top-p 0.6 of those is reached by the first alone.
    let mut p: Vec<f64> = vec![0.5, 0.2, 0.1];
    p.extend([0.02; 10]);
    let logits: Vec<f32> = p.iter().map(|p| p.ln() as f32).collect();
    for top_k in [0, 13] {
        let config = SamplerConfig { min_p: 0.15, top_p: 0.6, top_k, seed: Some(4), ..SamplerConfig::default() };
        let counts: Vec<usize> = Draw::counts(config, &logits, 2000);
        assert_eq!(counts[0], 2000, "top_k {top_k}: {counts:?}");
        // top-p 0.7 of them needs the second too.
        let config = SamplerConfig { min_p: 0.15, top_p: 0.7, top_k, seed: Some(4), ..SamplerConfig::default() };
        let counts: Vec<usize> = Draw::counts(config, &logits, 4000);
        assert!(counts[0] > 0 && counts[1] > 0 && counts[2..].iter().sum::<usize>() == 0, "top_k {top_k}: {counts:?}");
    }
    // top-k 2 first: min-p and top-p then see two tokens only.
    let config = SamplerConfig { top_k: 2, top_p: 0.99, seed: Some(4), ..SamplerConfig::default() };
    let counts: Vec<usize> = Draw::counts(config, &logits, 4000);
    assert!(counts[0] > 0 && counts[1] > 0 && counts[2..].iter().sum::<usize>() == 0, "{counts:?}");
}

#[test]
fn equally_likely_tokens_are_kept_by_id() {
    let logits: [f32; 6] = [1.0, 2.0, 2.0, 2.0, 2.0, 0.0];
    let counts = Draw::counts(SamplerConfig { top_k: 2, seed: Some(8), ..SamplerConfig::default() }, &logits, 3000);
    assert!(counts[1] > 0 && counts[2] > 0);
    assert_eq!(counts[0] + counts[3] + counts[4] + counts[5], 0, "{counts:?}");
    // top-p 0.4 of four equal tokens (and little else) is reached by two.
    let counts = Draw::counts(SamplerConfig { top_p: 0.4, seed: Some(8), ..SamplerConfig::default() }, &logits, 3000);
    assert!(counts[1] > 0 && counts[2] > 0);
    assert_eq!(counts[0] + counts[3] + counts[4] + counts[5], 0, "{counts:?}");
}

#[test]
fn draws_over_a_large_vocabulary_follow_the_softmax() {
    // Through both ways of drawing: among all tokens, and among a top-k
    // that holds them all.
    let logits: Vec<f32> = vocabulary(5000, &[0.25, 0.05, 0.4]);
    let draws: usize = 15_000;
    for top_k in [0, 4999] {
        let config = SamplerConfig { top_k, temperature: 1.0, seed: Some(3), ..SamplerConfig::default() };
        let counts: Vec<usize> = Draw::counts(config, &logits, draws);
        let top_k_cut: f64 = if top_k == 0 { 0.0 } else { 0.3 / 4997.0 };
        for (i, p) in [0.25, 0.05, 0.4].iter().enumerate() {
            let observed: f64 = counts[i] as f64 / draws as f64;
            assert!((observed - p / (1.0 - top_k_cut)).abs() < 0.02, "top_k {top_k}, token {i}: {observed}");
        }
        let rest: f64 = counts[3..].iter().sum::<usize>() as f64 / draws as f64;
        assert!((rest - 0.3).abs() < 0.02, "top_k {top_k}: {rest}");
    }
    // A low temperature sharpens: p^(1/T) with T = 0.5 squares the odds.
    let logits: Vec<f32> = vocabulary(3, &[0.2, 0.3]);
    let config = SamplerConfig { temperature: 0.5, seed: Some(3), ..SamplerConfig::default() };
    let counts: Vec<usize> = Draw::counts(config, &logits, draws);
    let total: f64 = 0.04 + 0.09 + 0.25;
    for (i, p) in [0.04 / total, 0.09 / total, 0.25 / total].iter().enumerate() {
        assert!((counts[i] as f64 / draws as f64 - p).abs() < 0.02, "token {i}");
    }
}

#[test]
fn values_that_are_not_numbers_are_never_chosen_and_infinity_always() {
    for config in [
        SamplerConfig::greedy(),
        SamplerConfig { seed: Some(1), ..SamplerConfig::default() },
        SamplerConfig { top_k: 3, seed: Some(1), ..SamplerConfig::default() },
        SamplerConfig { top_p: 0.5, min_p: 0.1, seed: Some(1), ..SamplerConfig::default() },
    ] {
        let mut sampler: Sampler = Sampler::new(config.clone());
        for _ in 0..200 {
            let mut logits: Vec<f32> = vec![f32::NAN, 0.5, f32::NAN, 0.25, f32::NEG_INFINITY, f32::NAN];
            let token: u32 = sampler.sample(&mut logits, &[]);
            assert!(token == 1 || token == 3, "{config:?} chose {token}");
            let mut logits: Vec<f32> = vec![f32::NAN, 3.0, f32::INFINITY, 9.0, f32::INFINITY];
            assert_eq!(sampler.sample(&mut logits, &[]), 2, "{config:?}");
        }
        // Nothing to choose from.
        for mut nothing in [vec![], vec![f32::NAN; 5], vec![f32::NEG_INFINITY; 5], vec![f32::NAN, f32::NEG_INFINITY]] {
            assert_eq!(sampler.try_sample(&mut nothing, &[]), None, "{config:?}");
            assert_eq!(sampler.sample(&mut nothing, &[]), 0);
        }
    }
    assert_eq!(Sampler::argmax(&[f32::NAN, 1.0, 2.0, 2.0]), 2);
    assert_eq!(ertlm::Ops::largest(&[f32::NAN, -1.0, f32::NAN]), -1.0);
}

/// The `top_k` most likely of `logits` by the definition: the largest
/// logits, of equal ones the lower ids; NaN and minus infinity never.
fn most_likely(logits: &[f32], top_k: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..logits.len() as u32).filter(|i| logits[*i as usize] > f32::NEG_INFINITY).collect();
    order.sort_by(|a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap().then(a.cmp(b)));
    order.truncate(top_k);
    order.sort_unstable();
    order
}

#[test]
fn the_most_likely_tokens_are_found_in_any_order_of_the_logits() {
    let mut seed: u64 = 17;
    let mut random = move || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 20.0
    };
    let n: usize = 3000;
    let scattered: Vec<f32> = (0..n).map(|_| random()).collect();
    let mut ascending: Vec<f32> = scattered.clone();
    ascending.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let descending: Vec<f32> = ascending.iter().rev().copied().collect();
    // Few distinct values: ties everywhere, zeros of both signs among them.
    let tied: Vec<f32> = (0..n).map(|i| [0.0, -0.0, 1.0, -1.0, 0.5][(i * 7 + i / 3) % 5]).collect();
    // Values that are never chosen, scattered among the others.
    let holes: Vec<f32> = scattered
        .iter()
        .enumerate()
        .map(|(i, v)| match i % 9 {
            2 => f32::NAN,
            5 => f32::NEG_INFINITY,
            _ => *v,
        })
        .collect();
    let few: Vec<f32> = (0..n).map(|i| if i % 400 == 7 { i as f32 } else { f32::NEG_INFINITY }).collect();
    let mut kept: Vec<(u32, f32)> = Vec::new();
    for (name, logits) in [
        ("scattered", &scattered),
        ("ascending", &ascending),
        ("descending", &descending),
        ("tied", &tied),
        ("holes", &holes),
        ("few", &few),
    ] {
        for top_k in [1, 2, 3, 39, 40, 41, 255, 256, 257, 1000, 1499, 1500, 1501, 2999] {
            Sampler::most_likely(logits, top_k, &mut kept);
            let mut ids: Vec<u32> = kept.iter().map(|(id, _)| *id).collect();
            ids.sort_unstable();
            assert_eq!(ids, most_likely(logits, top_k), "{name}, top-k {top_k}");
            assert!(kept.iter().all(|(id, logit)| logits[*id as usize].to_bits() == logit.to_bits()), "{name}");
        }
    }
}

#[test]
fn a_large_top_k_keeps_what_a_small_one_would() {
    // Probabilities 0.4, 0.3 and 0.2 on three tokens and the rest on 2997
    // others, so the best 300 are those three and 297 of the others (by
    // id): no token beyond them is ever drawn, and min-p and top-p work on
    // those 300 as they do on few.
    let logits: Vec<f32> = vocabulary(3000, &[0.4, 0.3, 0.2]);
    let draws: usize = 20_000;
    let counts = Draw::counts(SamplerConfig { top_k: 300, seed: Some(21), ..SamplerConfig::default() }, &logits, draws);
    assert_eq!(counts[300..].iter().sum::<usize>(), 0);
    assert!(counts[3..300].iter().sum::<usize>() > 0, "the others among the best are drawn");
    for (i, p) in [0.4f64, 0.3, 0.2].iter().enumerate() {
        // Among the kept: the three, and 297 of 2997 equal shares of 0.1.
        let kept: f64 = 0.9 + 0.1 * 297.0 / 2997.0;
        let observed: f64 = counts[i] as f64 / draws as f64;
        assert!((observed - p / kept).abs() < 0.015, "token {i}: {observed}");
    }
    // top-p 0.8 of the kept mass is reached by the first three.
    let config = SamplerConfig { top_k: 300, top_p: 0.8, seed: Some(22), ..SamplerConfig::default() };
    let counts = Draw::counts(config, &logits, 4000);
    assert_eq!(counts[3..].iter().sum::<usize>(), 0);
    assert!(counts[..3].iter().all(|c| *c > 0));
    // min-p 0.4 drops what is less than 0.4 x 0.4 likely: the third token too.
    let config = SamplerConfig { top_k: 300, min_p: 0.6, seed: Some(23), ..SamplerConfig::default() };
    let counts = Draw::counts(config, &logits, 4000);
    assert_eq!(counts[2..].iter().sum::<usize>(), 0);
    assert!(counts[0] > 0 && counts[1] > 0);
}

#[test]
fn zeros_of_either_sign_are_equally_likely() {
    // Four tokens as likely as each other (0.0 and -0.0 are one value):
    // top-p 0.5 keeps the first two of them by id, whichever sign their
    // zero has. Among all tokens, and among the four that a top-k of 4
    // keeps of five.
    for (top_k, logits) in [(0, vec![-0.0, 0.0, 0.0, -0.0]), (4, vec![-0.0, 0.0, 0.0, -0.0, -5.0])] {
        let config = SamplerConfig { top_k, top_p: 0.5, seed: Some(6), ..SamplerConfig::default() };
        let counts: Vec<usize> = Draw::counts(config, &logits, 2000);
        assert_eq!(counts[2..].iter().sum::<usize>(), 0, "top-k {top_k}: {counts:?}");
        assert!(counts[0] > 800 && counts[1] > 800, "top-k {top_k}: {counts:?}");
    }
    // top-k itself: of five equal tokens, a top-k of 3 keeps the first three.
    let logits: [f32; 5] = [0.0, -0.0, -0.0, 0.0, 0.0];
    let counts = Draw::counts(SamplerConfig { top_k: 3, seed: Some(8), ..SamplerConfig::default() }, &logits, 3000);
    assert_eq!(counts[3..].iter().sum::<usize>(), 0, "{counts:?}");
    assert!(counts[..3].iter().all(|c| *c > 800), "{counts:?}");
}

#[test]
fn a_draw_takes_time_in_proportion_to_the_vocabulary_whatever_top_k() {
    // Logits in ascending order, where every token is more likely than all
    // before it: 150,000 of them, at a top-k from the usual to most of the
    // vocabulary. Each draw is a few passes over the logits; a method that
    // looked through the kept tokens at every replacement took seconds per
    // draw from a top-k in the thousands.
    let logits: Vec<f32> = (0..150_000).map(|i| i as f32 * 1e-4).collect();
    let started: std::time::Instant = std::time::Instant::now();
    for top_k in [40, 1000, 10_000, 100_000] {
        let mut sampler: Sampler = Sampler::new(SamplerConfig { top_k, seed: Some(1), ..SamplerConfig::default() });
        for _ in 0..3 {
            let token: u32 = sampler.sample(&mut logits.clone(), &[]);
            assert!(token as usize >= logits.len() - top_k, "top-k {top_k}: token {token}");
        }
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(30), "{:?}", started.elapsed());
}

#[test]
fn nucleus_ranks_distinct_logits_even_when_their_weights_round_to_one() {
    for k in [0, 2, 300] {
        let mut logits = vec![f32::NEG_INFINITY; 512];
        logits[0] = 0.0;
        logits[1] = 1.0e-10;
        let mut sampler = Sampler::new(SamplerConfig { top_k: k, top_p: 0.49, seed: Some(0), ..Default::default() });
        for _ in 0..16 {
            assert_eq!(sampler.try_sample(&mut logits, &[]), Some(1));
        }
    }
}

#[test]
fn large_temperature_preserves_mass_across_opposite_finite_extremes() {
    let config = SamplerConfig { temperature: f32::MAX, seed: Some(31), ..Default::default() };
    let counts = Draw::counts(config, &[-f32::MAX, f32::MAX], 8192);
    let expected = 1.0 / (1.0 + 2.0f64.exp());
    assert!((counts[0] as f64 / 8192.0 - expected).abs() < 0.015);
}

#[test]
fn min_p_one_uses_exact_logit_ties_in_every_sampling_path() {
    let mut logits = vec![f32::NEG_INFINITY; 400];
    logits[..3].copy_from_slice(&[0.0, 1.0e-20, 1.0e-20]);
    for top_k in [0, 3, 300] {
        let c = SamplerConfig { min_p: 1.0, top_k, top_p: 1.0, seed: Some(35), ..Default::default() };
        let counts = Draw::counts(c, &logits, 128);
        assert_eq!(counts[0], 0);
        assert!(counts[1] > 0 && counts[2] > 0 && counts[1] + counts[2] == 128);
    }
}

#[test]
fn empty_and_infinite_candidate_sets_do_not_advance_the_seed() {
    for top_k in [0, 1, 2, 40, 256, 257] {
        let config = SamplerConfig { top_k, seed: Some(18), ..Default::default() };
        let mut tested = Sampler::new(config.clone());
        let mut control = Sampler::new(config);
        for n in [257, 258, 287, 288, 289, 4097] {
            let mut row = vec![f32::NAN; n];
            row[32..64].fill(f32::NEG_INFINITY);
            assert_eq!(tested.try_sample(&mut row, &[]), None);
            row[32] = f32::INFINITY;
            row[n - 1] = f32::INFINITY;
            assert_eq!(tested.try_sample(&mut row, &[]), Some(32));
            row.fill(0.0);
            for _ in 0..8 {
                assert_eq!(tested.try_sample(&mut row, &[]), control.try_sample(&mut row, &[]));
            }
        }
    }
}

#[test]
fn sparse_min_p_does_not_reuse_weights_or_skip_a_tied_tail() {
    for floor in [0.5, 0.1, f32::MIN_POSITIVE, f32::from_bits(1)] {
        let config = SamplerConfig { min_p: floor, top_p: 0.95, seed: Some(83), ..Default::default() };
        let mut sampler = Sampler::new(config);
        let mut row = vec![0.0; 4097];
        let mut pair = [0; 2];
        for _ in 0..64 {
            row.fill(0.0);
            sampler.sample(&mut row, &[]);
            row.fill(-160.0);
            row[32..64].fill(f32::NAN);
            row[128] = 0.0;
            row[4096] = -0.0;
            match sampler.try_sample(&mut row, &[]) {
                Some(128) => pair[0] += 1,
                Some(4096) => pair[1] += 1,
                other => panic!("unexpected candidate {other:?}"),
            }
        }
        assert!(pair.iter().all(|&n| n > 0));
    }
}

/// A model file's recommendations (`general.sampling.*`, llama.cpp's keys) are the defaults.
/// What it leaves out truncates nothing; nonsense is refused.
#[test]
fn a_model_file_says_how_to_sample() {
    use ertlm_gguf::{GGUFLimits, GGUFSplit, GGUFValue, GGUFWriter};
    let of = |name: &str, values: &[(&str, GGUFValue)]| {
        let mut writer = GGUFWriter::new();
        writer.set("general.architecture", GGUFValue::String("test".into()));
        for (key, value) in values {
            writer.set(&format!("general.sampling.{key}"), value.clone());
        }
        let mut bytes: Vec<u8> = Vec::new();
        writer.write_to(&mut bytes).unwrap();
        let path = std::env::temp_dir().join(format!("ertlm-sampling-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let split = GGUFSplit::open_paths(std::slice::from_ref(&path), GGUFLimits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        SamplerConfig::of_model(&split)
    };
    assert_eq!(of("none", &[]).unwrap(), SamplerConfig::recommended());
    let given = [("top_k", GGUFValue::I32(20)), ("top_p", GGUFValue::F32(0.95)), ("temp", GGUFValue::F32(0.6))];
    let expected = SamplerConfig { temperature: 0.6, top_k: 20, top_p: 0.95, ..SamplerConfig::default() };
    assert_eq!(of("some", &given).unwrap(), expected);
    // Zero and less keep every token.
    assert_eq!(of("all", &[("top_k", GGUFValue::I32(-1))]).unwrap(), SamplerConfig::default());
    for (name, key, value) in [
        ("p", "top_p", GGUFValue::F32(1.5)),
        ("t", "temp", GGUFValue::F32(f32::NAN)),
        ("s", "top_k", GGUFValue::String("20".into())),
    ] {
        assert!(of(name, &[(key, value)]).is_err(), "{key}");
    }
}
