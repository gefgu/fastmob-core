//! Speed segmentation, after MovingPandas' `SpeedSplitter`.
//!
//! Points arriving at a speed outside the "moving" band are non-moving. A run of them lasting at
//! least `duration_s` becomes a segment of its own; a shorter run splits nothing. MovingPandas
//! drops non-moving points instead, but segmentation here keeps every row.

use super::Timestamp;
use crate::utils::haversine::{haversine_km, speed_kmh};

/// Segment ids of one user's time-ordered points.
pub fn speed_segment_ids<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    speed_min_kmh: f64,
    speed_max_kmh: f64,
    duration_s: f64,
) -> Vec<u32> {
    let n = lats.len();
    let mut out = vec![0u32; n];
    if n == 0 {
        return out;
    }

    let is_moving = |i: usize| -> bool {
        let dt = times[i].seconds_since(times[i - 1]);
        let dist_km = haversine_km(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
        let speed = speed_kmh(dist_km, dt);
        speed >= speed_min_kmh && speed <= speed_max_kmh
    };

    let mut group = 0u32;
    let mut i = 1usize;
    while i < n {
        if is_moving(i) {
            out[i] = group;
            i += 1;
            continue;
        }

        let run_start = i;
        let mut run_end = i;
        while run_end + 1 < n && !is_moving(run_end + 1) {
            run_end += 1;
        }
        let run_duration_s = times[run_end].seconds_since(times[run_start]);

        // A long enough run gets an id of its own, between those of its neighbours.
        let own_segment = run_duration_s >= duration_s;
        if own_segment {
            group += 1;
        }
        out[run_start..=run_end].fill(group);
        if own_segment {
            group += 1;
        }

        i = run_end + 1;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single_point_inputs() {
        assert_eq!(
            speed_segment_ids::<f64>(&[], &[], &[], 0.0, f64::INFINITY, 300.0),
            Vec::<u32>::new()
        );
        assert_eq!(
            speed_segment_ids(&[0.0], &[0.0], &[0.0], 0.0, f64::INFINITY, 300.0),
            vec![0]
        );
    }

    #[test]
    fn a_long_non_moving_run_brackets_a_new_segment() {
        // Point 0->1: a fast hop (moving). Points 1,2,3 parked at the same
        // spot for 10 minutes total (above a 5-minute duration threshold).
        // Points 4,5 moving again.
        let lats = vec![48.0, 48.02, 48.02, 48.02, 48.03, 48.04];
        let lngs = vec![2.0; 6];
        let times = vec![0.0, 60.0, 180.0, 480.0, 540.0, 600.0];

        let ids = speed_segment_ids(&lats, &lngs, &times, 5.0, f64::INFINITY, 300.0);
        assert_eq!(ids[0], 0);
        assert_eq!(
            ids[1], 0,
            "the fast hop into the parked spot is still moving"
        );
        assert_eq!(ids[2], 1, "the parked run gets its own bracketing segment");
        assert_eq!(ids[3], 1);
        assert!(ids[4] > ids[1], "moving resumes in a fresh segment");
        assert_eq!(ids[4], ids[5]);
    }

    #[test]
    fn a_short_non_moving_run_does_not_split() {
        // A single stationary point between two moving legs, but the parked
        // duration (60s) is well under the 5-minute threshold.
        let lats = vec![48.0, 48.01, 48.01, 48.02];
        let lngs = vec![2.0; 4];
        let times = vec![0.0, 60.0, 120.0, 180.0];

        let ids = speed_segment_ids(&lats, &lngs, &times, 5.0, f64::INFINITY, 300.0);
        assert_eq!(ids, vec![0, 0, 0, 0]);
    }
}
