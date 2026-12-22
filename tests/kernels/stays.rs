//! Stay detection (both variants) and clustering.

use fastmob_core::preprocessing::clustering::*;
use fastmob_core::preprocessing::stay_locations::*;
use fastmob_core::preprocessing::stay_locations_rs::detect_stay_locations_batch_impl_rs;
use rand::Rng;

use crate::common::rng;

const OFF: f64 = f64::INFINITY;

/// `(latitude, minute)` along a meridian, as `(lats, lngs, seconds)`.
fn track(points: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        points.iter().map(|p| p.0).collect(),
        vec![0.0; points.len()],
        points.iter().map(|p| p.1 * 60.0).collect(),
    )
}

/// Half an hour around 0 degrees, 40 minutes around 1 degree, then 30 minutes at 2 degrees.
const DAY: [(f64, f64); 8] = [
    (0.0, 0.0),
    (0.001, 10.0),
    (0.0, 20.0),
    (1.0, 30.0),
    (1.001, 40.0),
    (1.0, 60.0),
    (2.0, 70.0),
    (2.0, 100.0),
];

/// `(latitude, entry minute, leaving minute)` of each stop.
fn summary(stops: &StayLocationsBatchResult) -> Vec<(f64, f64, f64)> {
    (0..stops.0.len())
        .map(|i| (stops.0[i], stops.2[i] / 60.0, stops.3[i] / 60.0))
        .collect()
}

/// Stops of one user: 0.5 km radius, 20 minute stays, 12 hours without data restarts.
fn stops(points: &[(f64, f64)], min_speed: f64, include_last: bool) -> Vec<(f64, f64, f64)> {
    let (lats, lngs, times) = track(points);
    let ranges = [(0, points.len())];
    summary(&detect_stay_locations_batch_impl(
        &lats,
        &lngs,
        &times,
        &ranges,
        0.5,
        20.0,
        720.0,
        min_speed,
        include_last,
    ))
}

#[test]
fn a_stay_ends_when_the_user_leaves_the_radius_after_long_enough() {
    let two = [(0.0, 0.0, 30.0), (1.0, 30.0, 70.0)];
    assert_eq!(stops(&DAY, OFF, false), two);
    // The final stay has no departure; it is only reported on request.
    let three = [two[0], two[1], (2.0, 70.0, 100.0)];
    assert_eq!(stops(&DAY, OFF, true), three);
    // Too short to be a stay.
    assert!(stops(&[(0.0, 0.0), (0.0, 10.0), (1.0, 19.0)], OFF, true).is_empty());
    assert!(stops(&[(0.0, 0.0)], OFF, true).is_empty());
    // Repeating a row changes nothing.
    let mut doubled: Vec<(f64, f64)> = DAY.iter().flat_map(|&p| [p, p]).collect();
    assert_eq!(stops(&doubled, OFF, true), three);
    doubled.truncate(2);
    assert!(stops(&doubled, OFF, true).is_empty());
}

#[test]
fn a_gap_without_data_restarts_the_stay() {
    let points = [
        (0.0, 0.0),
        (0.0, 10.0),
        (0.0, 800.0),
        (0.0, 815.0),
        (1.0, 840.0),
    ];
    assert_eq!(stops(&points, OFF, false), [(0.0, 800.0, 840.0)]);
}

#[test]
fn a_minimum_speed_ends_the_stay_at_the_last_slow_point() {
    // Speeds from the start of the first stay: 0.67, 0 and 222 km/h.
    let trimmed = stops(&DAY[..4], 1.0, false);
    assert_eq!(trimmed, [(0.0, 0.0, 20.0)]);
}

#[test]
fn indexed_stays_skip_unusable_rows_and_report_the_user() {
    let (mut lats, mut lngs, mut times) = track(&DAY);
    let n = DAY.len();
    // Two more rows that must be ignored, inside the first stay.
    lats.extend([f64::NAN, 30.0]);
    lngs.extend([0.0, 0.0]);
    times.extend([300.0, 360.0]);
    let mut mask = vec![true; n + 2];
    mask[n + 1] = false;
    let indices = [0, n, n + 1, 1, 2, 3, 4, 5, 6, 7];
    let result = detect_stay_locations_batch_indexed_impl(
        &lats,
        &lngs,
        &times,
        &indices,
        &[0, n + 2],
        Some(&mask),
        0.5,
        20.0,
        720.0,
        OFF,
        true,
    );
    assert_eq!(
        summary(&result),
        [(0.0, 0.0, 30.0), (1.0, 30.0, 70.0), (2.0, 70.0, 100.0)]
    );
    assert_eq!(result.4, [1, 1, 1]);
    assert_eq!(sub_cmp_std(&[5.0, 1.0], &[1.0, 1.0], 3.0), [true, false]);
}

#[test]
fn the_rs_variant_also_closes_the_stay_at_the_last_point() {
    let run = |points: &[(f64, f64)], minutes, min_speed| {
        let (lats, lngs, times) = track(points);
        summary(&detect_stay_locations_batch_impl_rs(
            &lats,
            &lngs,
            &times,
            &[(0, points.len()), (0, 0)],
            0.5,
            minutes,
            720.0,
            min_speed,
        ))
    };
    assert_eq!(
        run(&DAY, 20.0, OFF),
        [(0.0, 0.0, 30.0), (1.0, 30.0, 70.0), (2.0, 70.0, 100.0)]
    );
    assert_eq!(run(&DAY[..4], 15.0, 1.0), [(0.0, 0.0, 20.0)]);
    // Durations must be strictly longer than the minimum.
    assert!(run(&DAY[..4], 30.0, OFF).is_empty());
    let gap = [
        (0.0, 0.0),
        (0.0, 800.0),
        (0.0, 815.0),
        (1.0, 840.0),
        (1.0, 850.0),
    ];
    assert_eq!(run(&gap, 20.0, OFF), [(0.0, 800.0, 840.0)]);
    assert!(run(&[(0.0, 0.0)], 20.0, OFF).is_empty());
}

/// `true` if two labelings split the items the same way.
fn same_partition(a: &[usize], b: &[usize]) -> bool {
    (0..a.len()).all(|i| (0..a.len()).all(|j| (a[i] == a[j]) == (b[i] == b[j])))
}

#[test]
fn separated_values_are_clustered_apart() {
    let values = vec![0.0, 0.1, 0.2, 10.0, 10.1, 10.2, 20.0, 20.1, 20.2];
    let truth = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    let kmeans = cluster_kmeans_impl(values.clone(), 3, 100, 1e-6, 4).unwrap();
    assert!(same_partition(&kmeans, &truth), "{kmeans:?}");
    let gmm = cluster_gmm_impl(values.clone(), 3, 100, 1e-6, 4).unwrap();
    assert!(same_partition(&gmm, &truth), "{gmm:?}");
    assert!(cluster_kmeans_impl(vec![1.0], 2, 10, 1e-6, 0).is_err());
    assert!(cluster_gmm_impl(vec![1.0], 2, 10, 1e-6, 0).is_err());
}

#[test]
fn standardised_kmeans_weighs_every_feature_alike() {
    let mut rng = rng(31);
    for features in [2usize, 3] {
        // Three blobs that differ in the last feature, whose scale is tiny next to the noise in
        // the first. After standardising, the blobs are still separated.
        let truth: Vec<usize> = (0..60).map(|i| i % 3).collect();
        let values: Vec<f64> = truth
            .iter()
            .flat_map(|&blob| {
                let mut row = vec![0.0; features];
                row[0] = 7.0;
                row[features - 1] = 1e-6 * (blob as f64 + 0.01 * rng.r#gen::<f64>());
                row
            })
            .collect();
        let labels =
            cluster_standardized_kmeans_impl(&values, features, 3, 100, 1e-9, 1, 4).unwrap();
        assert!(same_partition(&labels, &truth), "{features}: {labels:?}");
    }
    // Identical rows cannot be split, but are still labelled.
    for features in [1usize, 2] {
        let labels =
            cluster_standardized_kmeans_impl(&vec![3.0; 4 * features], features, 2, 10, 1e-9, 0, 0)
                .unwrap();
        assert_eq!(labels.len(), 4);
        assert!(labels.windows(2).all(|w| w[0] == w[1]));
    }
    let error = |values: &[f64], features, clusters| {
        cluster_standardized_kmeans_impl(values, features, clusters, 10, 1e-9, 0, 1).unwrap_err()
    };
    assert!(error(&[1.0], 0, 1).contains("row-major"));
    assert!(error(&[1.0; 3], 2, 1).contains("row-major"));
    assert!(error(&[1.0; 2], 2, 2).contains("samples"));
    assert!(error(&[f64::NAN, 0.0], 2, 1).contains("finite"));
}
