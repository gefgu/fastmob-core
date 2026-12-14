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

/// Implents Hillis–Steele
#[simd]
fn consecutive_diff_scan<S: Simd>(simd: S, values: &[f64], threshold: f64, output: &mut [u32]) {
    assert_eq!(values.len(), output.len());
    assert!(values.len().saturating_sub(1) <= u32::MAX as usize);

    if values.is_empty() {
        return;
    }

    let width = S::f64s::LEN;
    let lanes = S::u32s::LEN;

    assert_eq!(lanes, 2 * width);

    let zero = S::u32s::splat(simd, 0);
    let one = S::u32s::splat(simd, 1);

    let mut carry = 0u32;
    let mut i = 1;

    output[0] = 0;

    while i + lanes <= values.len() {
        // first 64 vector
        let a = S::f64s::from_slice(
            simd, &values[i - 1..i - 1 + width]
        );
        let b = S::f64s::from_slice(
            simd, &values[i..i + width]
        );

        let mask1 = (b - a).simd_gt(threshold);


        // second f64 vector
        let j = i + width;

        let a = S::f64s::from_slice(
            simd, &values[j - 1..j - 1 + width]
        );
        let b = S::f64s::from_slice(
            simd, &values[j..j + width]
        );
        let mask2 = (b - a).simd_gt(threshold);

        // I've used two f64 vectors, because I can combine them into a single u32 mask

        let mask = mask1.narrow(mask2);

        let mut v = mask.select(one, zero); // convert to int 0 and 1

        // Parallel inclusive prefix sum
        v = v + v.shift_elements_right::<1>(0);
        v = v + v.shift_elements_right::<2>(0);

        if lanes >= 8 {
            v = v + v.shift_elements_right::<4>(0);
        }

        if lanes >= 16 {
            v = v + v.shift_elements_right::<8>(0);
        }

        // Add cumulative count from previous vectors
        v += carry;

        v.store_slice(&mut output[i..i + lanes]);

        carry = v[lanes - 1];
        i += lanes;
    }

    // Scalar remainder
    while i < values.len() {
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
        dispatch!(Level::new(), simd => consecutive_diff_scan(simd, times, gap_s, &mut out));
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
