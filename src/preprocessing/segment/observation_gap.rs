//! ObservationGap segmentation, ported from MovingPandas'
//! `ObservationGapSplitter` (`trajectory_splitter.py`).
//!
//! MovingPandas marks a new group whenever the time delta since the
//! previous point strictly exceeds `gap`; this module reproduces the same
//! cumulative-sum-of-boolean-gaps grouping, row-for-row.

use fearless_simd::{Level, dispatch, prelude::*};

use fearless_simd_macros::simd;

#[simd]
fn sequential_diff_cumsum<S: Simd>(simd: S, values: &[f64], threshold: f64, output: &mut [u32]) {
    let n = values.len();
    let width = S::f64s::LEN;
    let threshold_vector = S::f64s::splat(simd, threshold);
    let mut i = 1;
    let mut carry = 0u32;

    while i + width <= n {
        let a = S::f64s::from_slice(simd, &values[i - 1..i + width - 1]);
        let b = S::f64s::from_slice(simd, &values[i..i + width]);
        let bits = (b - a).simd_gt(threshold_vector).to_bitmask();

        for (lane, id) in output[i..i + width].iter_mut().enumerate() {
            carry += ((bits >> lane) & 1) as u32;
            *id = carry;
        }

        i += width;
    }

    while i < n {
        carry += ((values[i] - values[i - 1]) > threshold) as u32;
        output[i] = carry;
        i += 1;
    }
}

/// ObservationGap segment ids for one user's chronologically-sorted slice.
///
/// Point `0` always starts segment `0`. For `i >= 1`, a new segment starts
/// at `i` whenever `times[i] - times[i-1] > gap_s`.
pub fn observation_gap_segment_ids(times: &[f64], gap_s: f64) -> Vec<u32> {
    let mut out = vec![0; times.len()];
    if times.len() > 1 {
        dispatch!(Level::new(), simd => sequential_diff_cumsum(simd, times, gap_s, &mut out));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single_point_inputs() {
        assert_eq!(observation_gap_segment_ids(&[], 60.0), Vec::<u32>::new());
        assert_eq!(observation_gap_segment_ids(&[0.0], 60.0), vec![0]);
    }

    #[test]
    fn a_gap_above_threshold_splits_into_two_segments() {
        // 3 points 60s apart, then a 1-hour gap, then 2 more points 60s apart.
        let times = vec![0.0, 60.0, 120.0, 3720.0, 3780.0];
        let ids = observation_gap_segment_ids(&times, 600.0);
        assert_eq!(ids, vec![0, 0, 0, 1, 1]);
    }

    #[test]
    fn a_gap_at_or_below_threshold_never_splits() {
        let times = vec![0.0, 60.0, 660.0, 720.0];
        let ids = observation_gap_segment_ids(&times, 600.0);
        assert_eq!(ids, vec![0, 0, 0, 0]);
    }
}
