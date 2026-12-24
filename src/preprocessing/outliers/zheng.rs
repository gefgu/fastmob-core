//! Zheng et al.'s outlier detector, ported from MoveTK.
//!
//! MoveTK's loop compares every point with the first point of the input, apparently by mistake
//! since its documentation says adjacent points. This compares adjacent points.

use super::greedy::is_consistent_pair;
use crate::utils::timestamp::Timestamp;

/// Splits the points into runs whose adjacent pairs are all consistent, and keeps the runs longer
/// than `min_seg_size`. A trajectory of fewer than two points is kept as is.
pub fn zheng_keep_mask<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    max_speed_kmh: f64,
    min_seg_size: usize,
) -> Vec<bool> {
    let n = lats.len();
    let mut keep = vec![false; n];
    if n <= 1 {
        keep.fill(true);
        return keep;
    }

    let mut range_start = 0usize;
    let mut segment_size = 1usize;

    for i in 1..n {
        if is_consistent_pair(lats, lngs, times, i - 1, i, max_speed_kmh) {
            segment_size += 1;
        } else {
            if segment_size > min_seg_size {
                keep[range_start..i].fill(true);
            }
            range_start = i;
            segment_size = 1;
        }
    }
    if segment_size > min_seg_size {
        keep[range_start..n].fill(true);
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
    fn drops_short_segments_and_keeps_long_ones() {
        // A slow run of 4 points, a lone teleport, then a slow run of 3
        // points. With min_seg_size=1 the lone middle point's 1-length
        // "segment" is dropped while both surrounding runs survive.
        let mut lats: Vec<f64> = (0..4).map(|i| i as f64 * 0.001).collect();
        lats.push(5.0); // index 4: teleport, breaks consistency both ways
        lats.extend((0..3).map(|i| 0.004 + i as f64 * 0.001));
        let lngs = vec![0.0; lats.len()];
        let times = times_seq(lats.len());

        let keep = zheng_keep_mask(&lats, &lngs, &times, 10.0, 1);
        assert_eq!(keep, vec![true, true, true, true, false, true, true, true]);
    }

    #[test]
    fn min_seg_size_drops_a_run_at_or_below_threshold() {
        // Two isolated consistent 2-point runs separated by a teleport;
        // with min_seg_size=2, neither 2-point run is long enough to keep.
        let lats = vec![0.0, 0.001, 5.0, 5.001];
        let lngs = vec![0.0; 4];
        let times = times_seq(4);

        let keep = zheng_keep_mask(&lats, &lngs, &times, 10.0, 2);
        assert_eq!(keep, vec![false, false, false, false]);
    }

    #[test]
    fn trivial_sequences_always_kept() {
        assert_eq!(
            zheng_keep_mask::<f64>(&[], &[], &[], 10.0, 1),
            Vec::<bool>::new()
        );
        assert_eq!(zheng_keep_mask(&[0.0], &[0.0], &[0.0], 10.0, 1), vec![true]);
    }
}
