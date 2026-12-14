//! AngleChange segmentation, ported from MovingPandas'
//! `AngleChangeSplitter` (`trajectory_splitter.py`).
//!
//! MovingPandas tracks a running "comparison direction" (`comp_dir`,
//! initialized to the first point's own `direction` column value) and bumps
//! the segment group whenever a point's incoming heading deviates from
//! `comp_dir` by at least `min_angle` degrees *and* the point's incoming
//! speed is at least `min_speed`; `comp_dir` is then reset to that point's
//! heading. This module reproduces that exact state machine, row-for-row.
//!
//! `direction[0]` itself has no incoming heading to compute (there is no
//! point before the first one), but MovingPandas' `add_direction()` does not
//! leave it at that undefined value: it explicitly overwrites row 0's
//! direction with row 1's own computed direction (`Trajectory.add_direction`
//! — "set the direction in the first row to the direction of the second
//! row"), i.e. `direction[0] == direction[1] == bearing_deg(0, 1)`. This
//! module mirrors that exactly, rather than the more "obvious" but wrong
//! `0.0` initial value, so the very first transition's `comp_dir` comparison
//! matches the real library bearing-for-bearing (verified against a real
//! MovingPandas run — an earlier `0.0`-initialized version of this kernel
//! disagreed with the cached MovingPandas reference precisely at each user's
//! first transition).

use crate::utils::angle::{angular_difference, bearing_deg};
use crate::utils::haversine::haversine_km;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::utils::haversine::sequential_haversine_meters;

use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

const BLK: usize = 512;

/// AngleChange segment ids for one user's chronologically-sorted slice.
///
/// Point `0` always starts segment `0` (there is no incoming heading to
/// evaluate). For `i >= 1`, the incoming heading `bearing_deg(i-1, i)` and
/// incoming speed (`haversine_km(i-1, i) / dt * 3600`, `0.0` for non-positive
/// `dt`) are compared against the running `comp_dir` reference bearing,
/// which starts at `bearing_deg(0, 1)` (see this module's docs); deviations
/// of at least `min_angle_deg` while at least `min_speed_kmh` bump the
/// segment id and become the new reference bearing.
pub fn angle_change_segment_ids(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    min_angle_deg: f64,
    min_speed_kmh: f64,
) -> Vec<u32> {
    // The SIMD kernel reproduces the scalar one exactly, but only for the default-style
    // parameters (no speed filter, a meaningful angle); anything else takes the scalar path.
    // if lats.len() >= 2 && min_speed_kmh <= 0.0 && min_angle_deg > 0.0 && min_angle_deg <= 180.0 {
    //     return super::angle_change_simd::angle_change_segment_ids_simd(
    //         lats,
    //         lngs,
    //         times,
    //         min_angle_deg,
    //     );
    // }
    // angle_change_segment_ids_scalar(lats, lngs, times, min_angle_deg, min_speed_kmh)
    angle_change_segment_ids_mine(lats, lngs, times, min_angle_deg, min_speed_kmh)
}

/// The reference implementation: one scalar pass, straight from MovingPandas' state machine.
/// Kept as the exactness oracle for the SIMD kernel and as its fallback.
pub(crate) fn angle_change_segment_ids_scalar(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    min_angle_deg: f64,
    min_speed_kmh: f64,
) -> Vec<u32> {
    let n = lats.len();
    let mut out = vec![0u32; n];
    if n == 0 {
        return out;
    }

    let mut comp_dir = if n >= 2 {
        bearing_deg(lats[0], lngs[0], lats[1], lngs[1])
    } else {
        0.0
    };
    let mut group = 0u32;

    for i in 1..n {
        let dt = times[i] - times[i - 1];
        let dist_km = haversine_km(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
        let speed_kmh = if dt > 0.0 { dist_km / dt * 3600.0 } else { 0.0 };

        if speed_kmh >= min_speed_kmh {
            let direction = bearing_deg(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
            if angular_difference(comp_dir, direction) >= min_angle_deg {
                comp_dir = direction;
                group += 1;
            }
        }

        out[i] = group;
    }

    out
}

#[simd]
fn sequential_f64_diff<S: Simd>(simd: S, values: &[f64], output: &mut [f64]) {
    let n = values.len().saturating_sub(1);
    assert_eq!(output.len(), n);

    let width = S::f64s::LEN;
    let mut i = 0;

    while i + width <= n {
        let a = S::f64s::from_slice(simd, &values[i..i + width]);
        let b = S::f64s::from_slice(simd, &values[i + 1..i + width + 1]);

        (b - a).store_slice(&mut output[i..i + width]);

        i += width;
    }

    while i < n {
        output[i] = values[i + 1] - values[i];
        i += 1;
    }
}

pub(crate) fn angle_change_segment_ids_mine(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    min_angle_deg: f64,
    min_speed_kmh: f64,
) -> Vec<u32> {
    let n = lats.len();
    let mut out = vec![0u32; n];

    if n == 0 {
        return out;
    }

    let mut comp_dir = if n >= 2 {
        bearing_deg(lats[0], lngs[0], lats[1], lngs[1])
    } else {
        0.0
    };

    let mut group = 0u32;

    let min_speed_ms = min_speed_kmh / 3.6; // Converts to m per second

    let level = Level::new();
    let mut time_diffs = [0f64; BLK]; // Fixed 4KB array.
    let mut dist_m: [f64; 512] = [0f64; BLK];
    let mut start = 1;

    while start < n {
        let end = (start + BLK).min(n);
        let m = end - start;

        dispatch!(level, simd => sequential_f64_diff(simd, &times[start - 1..end], &mut time_diffs[..m]));
        sequential_haversine_meters(
            &lats[start - 1..end],
            &lngs[start - 1..end],
            &mut dist_m[..m],
        );

        for k in 0..m {
            let i = start + k;

            let speed_ms = if time_diffs[k] > 0.0 {
                dist_m[k] / time_diffs[k]
            } else {
                0.0
            };

            if speed_ms >= min_speed_ms {
                let direction = bearing_deg(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
                if angular_difference(comp_dir, direction) >= min_angle_deg {
                    comp_dir = direction;
                    group += 1;
                }
            }

            out[i] = group;
        }
        start = end;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times_seq(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 * 60.0).collect()
    }

    #[test]
    fn empty_and_single_point_inputs() {
        assert_eq!(
            angle_change_segment_ids(&[], &[], &[], 45.0, 0.0),
            Vec::<u32>::new()
        );
        assert_eq!(
            angle_change_segment_ids(&[0.0], &[0.0], &[0.0], 45.0, 0.0),
            vec![0]
        );
    }

    #[test]
    fn straight_line_never_splits() {
        // Heading due north the whole way: no angle change at all.
        let lats: Vec<f64> = (0..5).map(|i| 48.0 + i as f64 * 0.01).collect();
        let lngs = vec![2.0; 5];
        let times = times_seq(5);
        let ids = angle_change_segment_ids(&lats, &lngs, &times, 45.0, 0.0);
        assert_eq!(ids, vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn a_ninety_degree_turn_splits_at_the_turn_point() {
        // 0 -> 1 heads due north; 1 -> 2 heads due east: a 90 deg change.
        let lats = vec![48.0, 48.01, 48.01];
        let lngs = vec![2.0, 2.0, 2.02];
        let times = times_seq(3);
        let ids = angle_change_segment_ids(&lats, &lngs, &times, 45.0, 0.0);
        assert_eq!(
            ids,
            vec![0, 0, 1],
            "the turn is registered at the point it lands on"
        );
    }

    #[test]
    fn below_min_speed_never_splits() {
        // Same 90 deg turn, but a very high min_speed_kmh threshold means
        // the (slow) points never qualify for evaluation.
        let lats = vec![48.0, 48.01, 48.01];
        let lngs = vec![2.0, 2.0, 2.02];
        let times = times_seq(3);
        let ids = angle_change_segment_ids(&lats, &lngs, &times, 45.0, 1_000_000.0);
        assert_eq!(ids, vec![0, 0, 0]);
    }
}
