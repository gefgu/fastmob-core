//! Line simplification.

use fastmob_core::preprocessing::simplify::*;
use fastmob_core::utils::haversine::{point_to_segment_distance_km, project_local_planar_km};
use rand::Rng;

use crate::common::{distance_km, rng};

/// A straight northward walk with one detour at point 3.
const LATS: [f64; 7] = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006];
const LNGS: [f64; 7] = [0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0];
const TIMES: [f64; 7] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];

fn kept(method: &str, epsilon: f64, min_distance: f64, min_delta: f64) -> Vec<usize> {
    let config = SimplifyConfig::new(method.parse().unwrap(), epsilon, min_distance, min_delta);
    let keep = simplify_trajectory_impl(&LATS, &LNGS, &TIMES, &[(0, 7)], &config);
    (0..7).filter(|&i| keep[i]).collect()
}

#[test]
fn each_method_keeps_what_its_threshold_asks_for() {
    // The detour is 1.1 km off the line; the other steps are 0.11 km.
    for method in [
        "douglas_peucker",
        "top_down_time_ratio",
        "chan_chin",
        "imai_iri",
    ] {
        assert_eq!(kept(method, 5.0, 0.0, 0.0), [0, 6], "{method}");
        let fine = kept(method, 0.3, 0.0, 0.0);
        assert!(fine.contains(&3) && fine.len() < 7, "{method}: {fine:?}");
    }
    assert_eq!(kept("min_time_delta", 0.0, 0.0, 25.0), [0, 3, 6]);
    assert_eq!(kept("min_time_delta", 0.0, 0.0, 45.0), [0, 5, 6]);
    assert_eq!(kept("min_distance", 0.0, 0.5, 0.0), [0, 3, 4, 6]);
    assert_eq!(kept("min_distance", 0.0, 100.0, 0.0), [0, 6]);
    assert_eq!(kept("max_distance", 5.0, 0.0, 0.0), [0, 6]);
    assert!(kept("max_distance", 0.3, 0.0, 0.0).contains(&3));
}

#[test]
fn names_are_parsed_and_short_tracks_are_kept_whole() {
    assert_eq!("imai_iri".parse(), Ok(SimplifyMethod::ImaiIri));
    assert!("rdp".parse::<SimplifyMethod>().is_err());
    let config = SimplifyConfig::new(SimplifyMethod::MinDistance, 0.0, 1000.0, 0.0);
    let keep = simplify_trajectory_impl(&LATS, &LNGS, &TIMES, &[(0, 2), (2, 2), (2, 7)], &config);
    assert_eq!(keep, [true, true, true, false, false, false, true]);
}

#[test]
fn indexed_simplification_follows_the_index_order_and_drops_unusable_rows() {
    let order = [4, 7, 0, 2, 6, 1, 5, 3];
    let mut lats = [f64::NAN; 8];
    let mut lngs = [0.0; 8];
    let mut times = [0.0; 8];
    for i in 0..7 {
        (lats[order[i]], lngs[order[i]], times[order[i]]) = (LATS[i], LNGS[i], TIMES[i]);
    }
    let config = SimplifyConfig::new(SimplifyMethod::DouglasPeucker, 5.0, 0.0, 0.0);
    let keep = simplify_trajectory_indexed_impl(&lats, &lngs, &times, &order, &[8], None, &config);
    let expected: Vec<bool> = (0..8)
        .map(|row| row == order[0] || row == order[6])
        .collect();
    assert_eq!(keep, expected);
}

#[test]
fn time_ratio_simplification_bounds_the_time_synchronised_error() {
    let mut rng = rng(21);
    let n = 200;
    let (mut lat, mut lng, mut time) = (48.0, 2.0, 0.0);
    let mut track = Vec::new();
    for _ in 0..n {
        lat += rng.gen_range(-0.001..0.002);
        lng += rng.gen_range(-0.001..0.002);
        time += rng.gen_range(1.0..30.0);
        track.push((lat, lng, time));
    }
    let lats: Vec<f64> = track.iter().map(|p| p.0).collect();
    let lngs: Vec<f64> = track.iter().map(|p| p.1).collect();
    let times: Vec<f64> = track.iter().map(|p| p.2).collect();
    let epsilon = 0.1;
    let config = SimplifyConfig::new(SimplifyMethod::TopDownTimeRatio, epsilon, 0.0, 0.0);
    let keep = simplify_trajectory_impl(&lats, &lngs, &times, &[(0, n)], &config);
    let kept: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    assert!(kept.len() > 2 && kept.len() < n, "{}", kept.len());
    // Each dropped point is near where steady motion between the kept points would put it.
    for pair in kept.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        for i in a + 1..b {
            let ratio = (times[i] - times[a]) / (times[b] - times[a]);
            let at = (
                lats[a] + ratio * (lats[b] - lats[a]),
                lngs[a] + ratio * (lngs[b] - lngs[a]),
            );
            let error = distance_km(at, (lats[i], lngs[i]));
            assert!(error <= epsilon * 1.01, "point {i}: {error}");
        }
    }
}

#[test]
fn max_distance_never_drops_a_point_farther_than_its_tolerance() {
    let mut rng = rng(5);
    let n = 2000;
    let (mut lats, mut lngs) = (vec![48.0], vec![2.0]);
    for i in 1..n {
        lats.push(lats[i - 1] + rng.gen_range(-0.0015..0.0015));
        lngs.push(lngs[i - 1] + rng.gen_range(-0.0022..0.0022));
    }
    let epsilon = 0.1;
    let times: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let config = SimplifyConfig::new(SimplifyMethod::MaxDistance, epsilon, 0.0, 0.0);
    let keep = simplify_trajectory_impl(&lats, &lngs, &times, &[(0, n)], &config);
    let kept: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    assert!(kept.len() > 2 && kept.len() < n, "{}", kept.len());
    // The distance the method measures, in its flat plane, to the segment that replaces a point.
    let plane = project_local_planar_km(&lats, &lngs);
    for pair in kept.windows(2) {
        for i in pair[0] + 1..pair[1] {
            let error = point_to_segment_distance_km(plane[i], plane[pair[0]], plane[pair[1]]);
            assert!(error <= epsilon, "point {i}: {error}");
        }
    }
}
