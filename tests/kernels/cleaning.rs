//! Speed filtering, outlier removal, compression and CDR reconstruction.

use fastmob_core::preprocessing::cdr::*;
use fastmob_core::preprocessing::compress_traj::*;
use fastmob_core::preprocessing::filter_traj::*;
use fastmob_core::preprocessing::outliers::*;

use crate::common::{KM_PER_DEGREE, close, close_all};

/// A degree of latitude per hour is this fast.
const DEGREE_PER_HOUR: f64 = KM_PER_DEGREE;

/// Points along a meridian as `(lats, lngs, seconds)`.
fn track(points: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        points.iter().map(|p| p.0).collect(),
        vec![0.0; points.len()],
        points.iter().map(|p| p.1).collect(),
    )
}

#[test]
fn the_speed_filter_compares_with_the_last_point_kept() {
    // 1 degree = 111 km. Limit 200 km/h: the jump to 10 degrees is dropped, and so is the point
    // after it, which is still too far from the last kept one; a repeated time is dropped too.
    let (lats, lngs, times) = track(&[
        (0.0, 0.0),
        (1.0, 3600.0),
        (10.0, 7200.0),
        (10.1, 7560.0),
        (2.0, 10800.0),
        (2.0, 10800.0),
    ]);
    let config = FilterConfig::new(200.0, false, 0.0, 0, 0.0);
    let keep = filter_trajectory_impl(&lats, &lngs, &times, &[(0, 6)], &config);
    assert_eq!(keep, [true, true, false, false, true, false]);
    // Each range starts from its own first point.
    let keep = filter_trajectory_impl(&lats, &lngs, &times, &[(0, 2), (2, 2), (2, 4)], &config);
    assert_eq!(keep, [true; 6]);
}

#[test]
fn loop_removal_drops_the_far_point_of_a_fast_excursion() {
    // Out to 1 degree and back within an hour: every step is under the speed limit, but the
    // excursion averages about 222 km/h, above the loop speed of 100.
    let (lats, lngs, times) = track(&[(0.0, 0.0), (1.0, 1800.0), (0.001, 3600.0), (0.002, 7200.0)]);
    let run = |loops, speed| {
        let config = FilterConfig::new(5.0 * DEGREE_PER_HOUR, loops, speed, 3, 0.25);
        filter_trajectory_impl(&lats, &lngs, &times, &[(0, 4)], &config)
    };
    assert_eq!(run(false, 100.0), [true; 4]);
    assert_eq!(run(true, 100.0), [true, false, true, true]);
    // A slower excursion than the loop speed stays.
    assert_eq!(run(true, 1000.0), [true; 4]);
}

#[test]
fn the_indexed_filter_drops_unusable_rows_and_follows_the_index_order() {
    // Rows out of order; row 1 is NaN, row 4 masked, row 5 has no time.
    let lats = [2.0, f64::NAN, 0.0, 9.0, 0.5, 1.0];
    let lngs = [0.0; 6];
    let times = [7200.0, 100.0, 0.0, 3600.0, 200.0, f64::NAN];
    let mask = [true, true, true, true, false, true];
    let config = FilterConfig::new(200.0, false, 0.0, 0, 0.0);
    let keep = filter_trajectory_indexed_impl(
        &lats,
        &lngs,
        &times,
        &[2, 1, 4, 5, 3, 0],
        &[6, 6],
        Some(&mask),
        &config,
    );
    // From row 2, row 3 is too fast; row 0 is reachable from row 2.
    assert_eq!(keep, [true, false, true, false, false, false]);
}

#[test]
fn every_outlier_method_removes_a_single_spike() {
    let mut points: Vec<(f64, f64)> = (0..12)
        .map(|i| (0.001 * i as f64, 60.0 * i as f64))
        .collect();
    points[6].0 = 3.0;
    let (lats, lngs, times) = track(&points);
    for name in ["hampel", "greedy", "smart_greedy", "zheng"] {
        // Hampel looks at speeds and Greedy at the previous row, even a dropped one, so both
        // also drop the point reached by jumping back from the spike.
        let mut expected = vec![true; 12];
        expected[6] = false;
        expected[7] = !matches!(name, "hampel" | "greedy");
        let config = OutlierConfig::new(name.parse().unwrap(), 5, 3.0, 100.0, 2);
        let keep = outlier_trajectory_impl(&lats, &lngs, &times, &[(0, 12)], &config);
        assert_eq!(keep, expected, "{name}");
        // The same through an index, with an unusable row appended.
        let (mut la, mut ln, mut t) = (lats.clone(), lngs.clone(), times.clone());
        la.push(f64::NAN);
        ln.push(0.0);
        t.push(0.0);
        let indices: Vec<usize> = (0..13).collect();
        let keep = outlier_trajectory_indexed_impl(&la, &ln, &t, &indices, &[13], None, &config);
        assert_eq!(keep[..12], expected, "{name}");
        assert!(!keep[12], "{name}");
    }
    assert_eq!("smart_greedy".parse(), Ok(OutlierMethod::SmartGreedy));
    assert!("median".parse::<OutlierMethod>().is_err());
}

#[test]
fn compression_takes_the_median_of_each_run_near_its_first_point() {
    // With a 0.5 km radius (0.0045 degrees): {0, .001, .002}, {1, 1.001}, {0}.
    let lats = [0.0, 0.002, 0.001, 1.0, 1.001, 0.0];
    let lngs = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0];
    assert_eq!(
        compress_user_slice(&lats, &lngs, 0.5, 10),
        [(10, 13), (13, 15), (15, 16)]
    );
    assert!(compress_user_slice(&[], &[], 0.5, 0).is_empty());
    assert_eq!(compress_user_slice(&[1.0], &[1.0], 0.5, 4), [(4, 5)]);

    let (rows, lat, lng) =
        compress_trajectory_representatives_impl(&lats, &lngs, &[(0, 3), (3, 6)], 0.5);
    assert_eq!(rows, [0, 3, 5]);
    close_all(&lat, &[0.001, 1.0005, 0.0]);
    close_all(&lng, &[5.0; 3]);
}

#[test]
fn indexed_compression_reports_original_rows_and_skips_unusable_ones() {
    let lats = [0.002, 1.0, 0.0, f64::NAN, 7.0];
    let lngs = [0.0; 5];
    let mask = [true, true, true, true, false];
    let (rows, lat, _) = compress_trajectory_representatives_indexed_impl(
        &lats,
        &lngs,
        &[3, 2, 4, 0, 1],
        &[4, 5],
        Some(&mask),
        0.5,
    );
    assert_eq!(rows, [2, 1]);
    close_all(&lat, &[0.001, 1.0]);
}

#[test]
fn cdr_travel_time_scales_distance_by_circuity_over_speed() {
    let minutes =
        cdr_approx_travel_minutes_impl(&[0.0], &[0.0], &[1.0], &[0.0], 60.0, 1.5).unwrap();
    close(minutes[0], 1.5 * KM_PER_DEGREE);
    let error = |d: &[f64], speed, circuity| {
        cdr_approx_travel_minutes_impl(&[0.0], &[0.0], d, &[0.0], speed, circuity).unwrap_err()
    };
    assert!(error(&[], 60.0, 1.0).contains("same length"));
    for speed in [0.0, -1.0, f64::NAN] {
        assert!(error(&[1.0], speed, 1.0).contains("avg_speed_kmh"));
    }
    for circuity in [-1.0, f64::INFINITY] {
        assert!(error(&[1.0], 1.0, circuity).contains("circuity"));
    }
}

#[test]
fn cdr_stays_are_runs_of_one_venue_ending_halfway_to_the_next_call() {
    let venues = [1, 1, 2, 3, 3, 9];
    let times = [0.0, 10.0, 30.0, 40.0, 50.0, 70.0];
    let (starts, ends, leave, has_leave) =
        cdr_visitation_stays_impl(&venues, &times, &[(0, 5), (5, 5), (5, 6)]).unwrap();
    assert_eq!(starts, [0, 2, 3, 5]);
    assert_eq!(ends, [2, 3, 5, 6]);
    assert_eq!(leave, [20.0, 35.0, 0.0, 0.0]);
    assert_eq!(has_leave, [true, true, false, false]);
    assert!(cdr_visitation_stays_impl(&venues, &times[..1], &[]).is_err());
    assert!(cdr_visitation_stays_impl(&venues, &times, &[(0, 7)]).is_err());

    // A trip joins each stay that has a departure time to the next stay of the same user.
    let (from, to) = cdr_trip_indices_impl(&has_leave, &[(0, 3), (3, 4)]).unwrap();
    assert_eq!(from, [0, 1]);
    assert_eq!(to, [1, 2]);
    assert!(cdr_trip_indices_impl(&has_leave, &[(0, 5)]).is_err());
}
