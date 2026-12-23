//! Hampel filter on the speed series, matching the `hampel` PyPI package as PTRAIL uses it.

use crate::utils::haversine::{haversine_km, speed_kmh};
use crate::utils::timestamp::Timestamp;

/// Scales the median absolute deviation to a standard deviation, for normal data.
const MAD_TO_STD: f64 = 1.4826;

/// Speed in km/h at which each point was reached; 0 for the first point and when no time passed.
fn consecutive_point_speeds_kmh<T: Timestamp>(lats: &[f64], lngs: &[f64], times: &[T]) -> Vec<f64> {
    let n = lats.len();
    let mut speeds = vec![0.0f64; n];
    for i in 1..n {
        let dt = times[i].to_seconds() - times[i - 1].to_seconds();
        let dist = haversine_km(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
        speeds[i] = speed_kmh(dist, dt);
    }
    speeds
}

/// The middle value of an odd-length window, which this sorts.
fn window_median(window: &mut [f64]) -> f64 {
    window.sort_by(|a, b| a.total_cmp(b));
    window[window.len() / 2]
}

/// Drops a point whose speed is more than `n_sigma` standard deviations (estimated from the MAD)
/// from the median speed of the window of `window_size` points centred on it.
///
/// Points too close to either end for a full window are kept.
pub fn hampel_keep_mask<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    window_size: usize,
    n_sigma: f64,
) -> Vec<bool> {
    let n = lats.len();
    let mut keep = vec![true; n];
    if n == 0 {
        return keep;
    }

    let speeds = consecutive_point_speeds_kmh(lats, lngs, times);
    let half_window = window_size / 2;
    if half_window >= n {
        return keep;
    }

    let mut window = vec![0.0f64; 2 * half_window + 1];
    for i in half_window..(n - half_window) {
        window.copy_from_slice(&speeds[i - half_window..=i + half_window]);
        let median = window_median(&mut window);
        for w in window.iter_mut() {
            *w = (*w - median).abs();
        }
        let mad = window_median(&mut window);
        let threshold = n_sigma * MAD_TO_STD * mad;
        if (speeds[i] - median).abs() > threshold {
            keep[i] = false;
        }
    }

    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times_seq(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 * 60.0).collect()
    }

    #[test]
    fn keeps_everything_when_sequence_shorter_than_window() {
        let lats = vec![0.0, 0.001, 0.002];
        let lngs = vec![0.0, 0.0, 0.0];
        let times = times_seq(3);
        let keep = hampel_keep_mask(&lats, &lngs, &times, 5, 3.0);
        assert_eq!(keep, vec![true, true, true]);
    }

    #[test]
    fn flags_a_single_speed_spike_in_the_middle() {
        // Steady ~1 km/min points, except point 5 teleports far away and
        // back, producing two speed spikes at indices 5 and 6.
        let mut lats = vec![0.0; 11];
        for (i, lat) in lats.iter_mut().enumerate() {
            *lat = i as f64 * 0.01;
        }
        lats[5] = 10.0; // huge jump in latitude → huge implied speed
        let lngs = vec![0.0; 11];
        let times = times_seq(11);

        let keep = hampel_keep_mask(&lats, &lngs, &times, 5, 3.0);
        assert!(!keep[5], "the teleported point itself should be flagged");
        assert!(
            !keep[6],
            "the point right after should also see a speed spike"
        );
        assert!(keep[0] && keep[1], "boundary points are never evaluated");
    }
}
