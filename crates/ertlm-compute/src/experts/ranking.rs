//! Rank only candidates that can actually move. The cache lock and device
//! events stay in the caller, so planning cannot publish an unfinished copy.

use std::cmp::Ordering;

use super::cache::ExpertCache;

fn shortlist(indices: &mut Vec<usize>, n: usize, order: impl Fn(&usize, &usize) -> Ordering) {
    // Match the former stable sort even at the selection boundary.
    let compare = |a: &usize, b: &usize| order(a, b).then(a.cmp(b));
    if n < indices.len() {
        indices.select_nth_unstable_by(n, compare);
        indices.truncate(n);
    }
    indices.sort_unstable_by(compare);
}

impl ExpertCache {
    pub(super) fn plan(&self, decoding: bool) -> Vec<(usize, usize)> {
        let mut empty = Vec::new();
        let mut moving = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some((expert, _)) = &slot.moving {
                moving.push(*expert);
            } else if slot.holds.is_none() && slot.memory.is_some() {
                empty.push(i);
            }
        }
        // A short answer can end before four rounds have identified its
        // working set. Adapt on each early decode round, then amortize scans.
        let warming = decoding && self.calls <= ExpertCache::WARMUP;
        let room = ExpertCache::MOVES.saturating_sub(moving.len());
        if self.slots.is_empty()
            || (empty.is_empty() && (room == 0 || (!warming && !self.calls.is_multiple_of(ExpertCache::REBALANCE))))
        {
            return Vec::new();
        }
        let counts = &self.counts;
        let mut outside: Vec<_> = (0..counts.len())
            .filter(|&e| counts[e] > 0.0 && self.resident[e].is_none() && !moving.contains(&e))
            .collect();
        shortlist(&mut outside, empty.len().max(room), |a, b| counts[*b].total_cmp(&counts[*a]));
        let mut candidates = outside.into_iter();
        let mut plan: Vec<_> = candidates.by_ref().take(empty.len()).zip(empty).collect();
        if candidates.len() == 0 {
            return plan;
        }
        let mut inside: Vec<_> = (0..self.slots.len()).filter(|&s| self.slots[s].holds.is_some()).collect();
        let held = |s: &usize| counts[self.slots[*s].holds.expect("occupied slot")];
        shortlist(&mut inside, candidates.len(), |a, b| held(a).total_cmp(&held(b)));
        for (best, slot) in candidates.zip(inside) {
            if counts[best] <= held(&slot) * ExpertCache::MARGIN {
                break;
            }
            plan.push((best, slot));
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_matches_stable_sort_including_ties() {
        for size in [0, 1, 4, 9, 256, 512] {
            let scores: Vec<_> = (0..size).map(|i| (i * 37) % 11).collect();
            let by_score = |a: &usize, b: &usize| scores[*b].cmp(&scores[*a]);
            let mut expected: Vec<_> = (0..size).collect();
            expected.sort_by(by_score);
            for n in [0, 1, 3, 4, 8, 64, size, size + 1] {
                let mut actual: Vec<_> = (0..size).collect();
                shortlist(&mut actual, n, by_score);
                assert_eq!(actual, expected[..n.min(size)]);
            }
        }
    }

    #[test]
    fn warmup_respects_pending_moves_and_the_eviction_margin() {
        use crate::experts::cache::Slot;
        use crate::weights::Placement;
        let layout =
            Placement { offset: 0, element_type: ertlm_quant::GGMLType::F32, rows: 1, columns: 1, row_bytes: 4 };
        let mut cache = ExpertCache {
            slots: vec![
                Slot { memory: None, holds: Some(0), moving: None },
                Slot { memory: None, holds: Some(1), moving: None },
                Slot { memory: None, holds: None, moving: Some((2, Default::default())) },
            ],
            resident: vec![Some(0), Some(1), None, None, None],
            counts: vec![4.0, 2.0, 12.0, 5.0, 9.0],
            calls: 1,
            layout: Some([layout; 3]),
            group: 1,
            slot_bytes: 12,
            ahead: Default::default(),
        };
        assert!(cache.plan(false).is_empty());
        assert_eq!(cache.plan(true), [(4, 1)]);
        cache.calls = 25;
        assert!(cache.plan(true).is_empty());
        cache.calls = 28;
        cache.counts[3] += 0.01;
        assert_eq!(cache.plan(true), [(4, 1), (3, 0)]);
    }
}
