//! Proposals from this request's own history. Only the target sampler can
//! commit tokens. A short period may repeat inside one verification window.

#[derive(Clone, Copy)]
pub(super) enum Lookup {
    Fixed(usize),
    Adaptive,
}

pub(super) struct Proposer {
    limit: usize,
    width: usize,
    adaptive: bool,
}

impl Lookup {
    pub(super) fn start(self, greedy: bool) -> Proposer {
        let (limit, width) = match self {
            Self::Fixed(n) => (n, n),
            Self::Adaptive if greedy => (7, 2),
            Self::Adaptive => (0, 0),
        };
        Proposer { limit, width, adaptive: matches!(self, Self::Adaptive) }
    }
}

impl Proposer {
    pub(super) fn enabled(&self) -> bool {
        self.limit > 0
    }

    /// The beginning of the window is the token just sampled. Search only
    /// a bounded suffix, favouring longer matches and breaking ties by recency.
    pub(super) fn window(&self, tokens: &[u32], next: u32, room: usize) -> Option<Vec<u32>> {
        const LOOKBACK: usize = 4096;
        const MAX_MATCH: usize = 32;
        let width = self.width.min(room);
        if width == 0 || tokens.len() < 4 {
            return None;
        }
        let recent = &tokens[tokens.len().saturating_sub(LOOKBACK)..];
        let suffix = &recent[recent.len() - 3..];
        let mut best = 3;
        let mut at = None;
        for (i, &id) in recent.iter().enumerate().skip(3).rev() {
            if id != next || &recent[i - 3..i] != suffix {
                continue;
            }
            let matched = 4 + recent[..i - 3]
                .iter()
                .rev()
                .zip(recent[..recent.len() - 3].iter().rev())
                .take(MAX_MATCH - 4)
                .take_while(|(a, b)| a == b)
                .count();
            if matched > best {
                at = Some(i);
                best = matched;
                if best == MAX_MATCH {
                    break;
                }
            }
        }
        let period = &recent[at?..];
        // At the overlap, the next known token is again `next`.
        let mut window = Vec::new();
        window.try_reserve_exact(width.checked_add(1)?).ok()?;
        window.extend(period.iter().copied().cycle().take(width + 1));
        Some(window)
    }

    pub(super) fn observe(&mut self, proposed: usize, accepted: usize) {
        if self.adaptive && proposed > 0 {
            self.width =
                if proposed == accepted { (2 * self.width + 1).min(self.limit) } else { accepted.clamp(1, self.width) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Lookup;
    #[test]
    fn periods_include_the_sample_and_respect_the_budget() {
        let p = Lookup::Fixed(7).start(false);
        assert_eq!(p.window(&[1, 2, 1, 2, 1], 2, 4).unwrap(), [2, 1, 2, 1, 2]);
        assert_eq!(p.window(&[1; 4], 1, 2).unwrap(), [1; 3]);
        assert!(p.window(&[1; 4], 1, 0).is_none());
        assert!(p.window(&[1; 3], 1, 1).is_none());
        assert!(Lookup::Fixed(usize::MAX).start(true).window(&[1; 8], 1, usize::MAX).is_none());
        let mut old = vec![1, 2, 3, 4, 5];
        old.extend([9; 4096]);
        old.extend([1, 2, 3]);
        assert!(p.window(&old, 4, 1).is_none());
    }
    #[test]
    fn prefer_longer_matches_then_the_newest() {
        let p = Lookup::Fixed(1).start(true);
        let history = [9, 1, 2, 3, 4, 5, 8, 1, 2, 3, 4, 6, 9, 1, 2, 3];
        assert_eq!(p.window(&history, 4, 1).unwrap(), [4, 5]);
        assert_eq!(
            p.window(&history[..12].iter().copied().chain([1, 2, 3]).collect::<Vec<_>>(), 4, 1).unwrap(),
            [4, 6]
        );
    }
    #[test]
    fn confidence_belongs_to_one_greedy_request() {
        let mut p = Lookup::Adaptive.start(true);
        for _ in 0..10 {
            p.observe(p.width, p.width);
        }
        assert_eq!(p.width, 7);
        p.observe(7, 0);
        assert_eq!(p.width, 1);
        assert_eq!(Lookup::Adaptive.start(true).width, 2);
        assert!(Lookup::Adaptive.start(false).window(&[1; 8], 1, 7).is_none());
        assert!(Lookup::Fixed(0).start(true).window(&[1; 8], 1, 7).is_none());
    }
}
