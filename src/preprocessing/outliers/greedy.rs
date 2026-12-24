//! Greedy and SmartGreedy outlier detectors (Custers et al., "Maximum Physically Consistent
//! Trajectories", SIGSPATIAL 2019), ported from MoveTK.

use crate::constants::SECONDS_PER_HOUR;
use crate::utils::haversine::haversine_km;
use crate::utils::timestamp::Timestamp;

/// Can point `j` follow point `i`? Only if time moves forward and the speed needed is at most
/// `max_speed_kmh`.
pub(crate) fn is_consistent_pair<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    i: usize,
    j: usize,
    max_speed_kmh: f64,
) -> bool {
    let dt = times[j].to_seconds() - times[i].to_seconds();
    if dt <= 0.0 {
        return false;
    }
    let dist = haversine_km(lats[i], lngs[i], lats[j], lngs[j]);
    dist / dt * SECONDS_PER_HOUR <= max_speed_kmh
}

/// Keeps the first point and every point consistent with the point just before it (whether that
/// one was kept or not).
pub fn greedy_keep_mask<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    max_speed_kmh: f64,
) -> Vec<bool> {
    let n = lats.len();
    let mut keep = vec![false; n];
    if n == 0 {
        return keep;
    }
    keep[0] = true;
    for (i, keep_i) in keep.iter_mut().enumerate().skip(1) {
        *keep_i = is_consistent_pair(lats, lngs, times, i - 1, i, max_speed_kmh);
    }
    keep
}

/// Keeps the longest chain of consistent points that a greedy search finds.
///
/// Each chain is known only by its last point and length. For every point:
///
/// 1. Find the chains it can extend and remember the longest one's end as its predecessor.
/// 2. Replace all of them by one chain ending at this point. Chains sharing an end can be
///    extended by the same points, so only the longest matters. Keeping them all made memory
///    grow without bound on dense traces.
///
/// Finally follow the predecessors back from the longest chain. O(n²) in the worst case.
pub fn smart_greedy_keep_mask<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    max_speed_kmh: f64,
) -> Vec<bool> {
    let n = lats.len();
    let mut keep = vec![false; n];
    if n == 0 {
        return keep;
    }

    // Active chains: parallel arrays of (tail point-index, chain length).
    let mut tails: Vec<usize> = Vec::new();
    let mut tail_len: Vec<usize> = Vec::new();
    let mut pred: Vec<Option<usize>> = vec![None; n];

    for (i, pred_i) in pred.iter_mut().enumerate() {
        let mut best_len_here = 1usize;
        let mut best_pred: Option<usize> = None;
        let mut matched = vec![false; tails.len()];
        let mut any_matched = false;

        for (k, &t) in tails.iter().enumerate() {
            if is_consistent_pair(lats, lngs, times, t, i, max_speed_kmh) {
                matched[k] = true;
                any_matched = true;
                let candidate_len = tail_len[k] + 1;
                if candidate_len > best_len_here {
                    best_len_here = candidate_len;
                    best_pred = Some(t);
                }
            }
        }
        *pred_i = best_pred;

        if any_matched {
            let mut survivors_tails = Vec::with_capacity(tails.len());
            let mut survivors_len = Vec::with_capacity(tail_len.len());
            for (k, &t) in tails.iter().enumerate() {
                if !matched[k] {
                    survivors_tails.push(t);
                    survivors_len.push(tail_len[k]);
                }
            }
            tails = survivors_tails;
            tail_len = survivors_len;
        }
        tails.push(i);
        tail_len.push(best_len_here);
    }

    let best_k = (0..tails.len())
        .max_by_key(|&k| tail_len[k])
        .expect("n > 0, so at least one chain exists");
    let mut cur = tails[best_k];
    loop {
        keep[cur] = true;
        match pred[cur] {
            Some(prev) => cur = prev,
            None => break,
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times_seq(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 * 3600.0).collect()
    }

    #[test]
    fn greedy_keeps_first_point_and_rejects_a_single_teleport() {
        // 1 degree latitude ~= 111 km; each hour step moving 0.001 deg is a
        // ~0.11 km/h pace, well under any reasonable threshold, except the
        // point at index 2 teleports far away.
        let lats = vec![0.0, 0.001, 5.0, 0.003, 0.004];
        let lngs = vec![0.0; 5];
        let times = times_seq(5);

        let keep = greedy_keep_mask(&lats, &lngs, &times, 10.0);
        assert!(keep[0]);
        assert!(
            !keep[2],
            "teleported point breaks the adjacent-pair speed test"
        );
    }

    #[test]
    fn greedy_empty_and_single_point_inputs() {
        assert_eq!(
            greedy_keep_mask::<f64>(&[], &[], &[], 10.0),
            Vec::<bool>::new()
        );
        assert_eq!(greedy_keep_mask(&[0.0], &[0.0], &[0.0], 10.0), vec![true]);
    }

    #[test]
    fn smart_greedy_picks_the_longest_consistent_chain() {
        // Points 0,1,3,4 form a slow, consistent chain; point 2 is a
        // teleport that is inconsistent with its neighbors.
        let lats = vec![0.0, 0.001, 5.0, 0.003, 0.004];
        let lngs = vec![0.0; 5];
        let times = times_seq(5);

        let keep = smart_greedy_keep_mask(&lats, &lngs, &times, 10.0);
        assert_eq!(keep, vec![true, true, false, true, true]);
    }

    #[test]
    fn smart_greedy_empty_and_single_point_inputs() {
        assert_eq!(
            smart_greedy_keep_mask::<f64>(&[], &[], &[], 10.0),
            Vec::<bool>::new()
        );
        assert_eq!(
            smart_greedy_keep_mask(&[0.0], &[0.0], &[0.0], 10.0),
            vec![true]
        );
    }
}
