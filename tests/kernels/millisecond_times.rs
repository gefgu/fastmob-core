//! The timed kernels read `i64` millisecond timestamps in place: they must give exactly what
//! they give for the same times in `f64` seconds.

use fastmob_core::measures::collective::square_displacement::mean_square_displacement_indexed_impl;
use fastmob_core::measures::individual::k_radius_of_gyration::*;
use fastmob_core::measures::individual::waiting_times::*;
use fastmob_core::preprocessing::filter_traj::*;
use fastmob_core::preprocessing::outliers::*;
use fastmob_core::preprocessing::segment::NULL_TIMESTAMP_MS;
use fastmob_core::preprocessing::simplify::*;
use fastmob_core::preprocessing::stay_locations::*;
use fastmob_core::trajectory::interpolate::*;
use fastmob_core::trajectory::interpolate_at::*;
use fastmob_core::trajectory::smooth::*;

const ENDS: [usize; 3] = [120, 121, 300];
const RANGES: [(usize, usize); 3] = [(0, 120), (120, 121), (121, 300)];

/// Coordinates that wander, stand still and jump, with times in milliseconds that repeat now and
/// then. Every user's rows are in time order.
struct Rows {
    lats: Vec<f64>,
    lngs: Vec<f64>,
    ms: Vec<i64>,
    seconds: Vec<f64>,
    indices: Vec<usize>,
}

fn rows() -> Rows {
    let (mut lats, mut lngs, mut ms) = (Vec::new(), Vec::new(), Vec::new());
    let mut time = 1_224_730_384_000i64;
    for i in 0..300usize {
        let still = (i / 20) % 3 == 0;
        let step = if still { 0.0 } else { (i % 7) as f64 * 0.0004 };
        let jump = if i % 53 == 17 { 0.4 } else { 0.0 };
        lats.push(48.85 + step + jump + (i / 20) as f64 * 0.01);
        lngs.push(2.35 + step);
        time += match i % 11 {
            0 => 0,
            5 => 3_600_000,
            _ => 61_001,
        };
        ms.push(time);
    }
    let seconds = ms.iter().map(|&t| t as f64 / 1000.0).collect();
    Rows {
        lats,
        lngs,
        ms,
        seconds,
        indices: (0..300).collect(),
    }
}

/// The same rows with some times missing: a sentinel in milliseconds, NaN in seconds.
fn rows_with_missing_times() -> Rows {
    let mut r = rows();
    for row in [0, 1, 77, 120, 299] {
        r.ms[row] = NULL_TIMESTAMP_MS;
        r.seconds[row] = f64::NAN;
    }
    r
}

#[test]
fn waiting_times_read_milliseconds() {
    let r = rows();
    assert_eq!(
        waiting_times_impl(&r.ms, &ENDS),
        waiting_times_impl(&r.seconds, &ENDS)
    );
    assert_eq!(
        waiting_times_flat_impl(&r.ms, &ENDS),
        waiting_times_flat_impl(&r.seconds, &ENDS)
    );
    for r in [rows(), rows_with_missing_times()] {
        assert_eq!(
            waiting_times_indexed_impl(&r.ms, &r.indices, &ENDS, None),
            waiting_times_indexed_impl(&r.seconds, &r.indices, &ENDS, None)
        );
        assert_eq!(
            waiting_times_indexed_flat_impl(&r.ms, &r.indices, &ENDS, None),
            waiting_times_indexed_flat_impl(&r.seconds, &r.indices, &ENDS, None)
        );
    }
}

#[test]
fn radius_and_displacement_read_milliseconds() {
    let r = rows();
    let (lats, lngs) = (&r.lats, &r.lngs);
    assert_eq!(
        k_radius_of_gyration_impl(lats, lngs, &r.ms, &RANGES, 2),
        k_radius_of_gyration_impl(lats, lngs, &r.seconds, &RANGES, 2)
    );
    assert_eq!(
        k_radius_of_gyration_from_ends_impl(lats, lngs, &r.ms, &ENDS, 2),
        k_radius_of_gyration_from_ends_impl(lats, lngs, &r.seconds, &ENDS, 2)
    );
    for r in [rows(), rows_with_missing_times()] {
        assert_eq!(
            k_radius_of_gyration_indexed_impl(lats, lngs, &r.ms, &r.indices, &ENDS, 2, None),
            k_radius_of_gyration_indexed_impl(lats, lngs, &r.seconds, &r.indices, &ENDS, 2, None)
        );
        assert_eq!(
            mean_square_displacement_indexed_impl(
                lats, lngs, &r.ms, &r.indices, &ENDS, 7200.0, None
            ),
            mean_square_displacement_indexed_impl(
                lats, lngs, &r.seconds, &r.indices, &ENDS, 7200.0, None
            )
        );
    }
}

#[test]
fn keep_masks_read_milliseconds() {
    let filter = FilterConfig::new(50.0, true, 5.0, 6, 0.25);
    let outliers = [
        OutlierMethod::Hampel,
        OutlierMethod::Greedy,
        OutlierMethod::SmartGreedy,
        OutlierMethod::Zheng,
    ]
    .map(|method| OutlierConfig::new(method, 7, 3.0, 50.0, 2));
    let simplify = [
        SimplifyMethod::TopDownTimeRatio,
        SimplifyMethod::MinTimeDelta,
    ]
    .map(|method| SimplifyConfig::new(method, 0.05, 0.05, 120.0));

    for r in [rows(), rows_with_missing_times()] {
        let (lats, lngs, ms, s) = (&r.lats, &r.lngs, &r.ms, &r.seconds);
        assert_eq!(
            filter_trajectory_indexed_impl(lats, lngs, ms, &r.indices, &ENDS, None, &filter),
            filter_trajectory_indexed_impl(lats, lngs, s, &r.indices, &ENDS, None, &filter)
        );
        for config in &outliers {
            assert_eq!(
                outlier_trajectory_indexed_impl(lats, lngs, ms, &r.indices, &ENDS, None, config),
                outlier_trajectory_indexed_impl(lats, lngs, s, &r.indices, &ENDS, None, config)
            );
        }
        for config in &simplify {
            assert_eq!(
                simplify_trajectory_indexed_impl(lats, lngs, ms, &r.indices, &ENDS, None, config),
                simplify_trajectory_indexed_impl(lats, lngs, s, &r.indices, &ENDS, None, config)
            );
        }
    }

    let r = rows();
    let (lats, lngs, ms, s) = (&r.lats, &r.lngs, &r.ms, &r.seconds);
    assert_eq!(
        filter_trajectory_impl(lats, lngs, ms, &RANGES, &filter),
        filter_trajectory_impl(lats, lngs, s, &RANGES, &filter)
    );
    for config in &outliers {
        assert_eq!(
            outlier_trajectory_impl(lats, lngs, ms, &RANGES, config),
            outlier_trajectory_impl(lats, lngs, s, &RANGES, config)
        );
    }
    for config in &simplify {
        assert_eq!(
            simplify_trajectory_impl(lats, lngs, ms, &RANGES, config),
            simplify_trajectory_impl(lats, lngs, s, &RANGES, config)
        );
    }
}

#[test]
fn stay_locations_read_milliseconds() {
    let r = rows();
    let (lats, lngs) = (&r.lats, &r.lngs);
    let found =
        detect_stay_locations_batch_impl(lats, lngs, &r.ms, &RANGES, 0.2, 5.0, 30.0, 5.0, true);
    assert!(!found.0.is_empty());
    assert_eq!(
        found,
        detect_stay_locations_batch_impl(
            lats, lngs, &r.seconds, &RANGES, 0.2, 5.0, 30.0, 5.0, true
        )
    );
    for r in [rows(), rows_with_missing_times()] {
        assert_eq!(
            detect_stay_locations_batch_indexed_impl(
                lats, lngs, &r.ms, &r.indices, &ENDS, None, 0.2, 5.0, 30.0, 5.0, true
            ),
            detect_stay_locations_batch_indexed_impl(
                lats, lngs, &r.seconds, &r.indices, &ENDS, None, 0.2, 5.0, 30.0, 5.0, true
            )
        );
    }
}

#[test]
fn trajectory_kernels_read_milliseconds() {
    let r = rows();
    let (lats, lngs, ms, s) = (&r.lats, &r.lngs, &r.ms, &r.seconds);
    let queries = [r.seconds[3], r.seconds[60] + 12.5, r.seconds[200], 0.0];
    let interpolations = [
        InterpolationMethod::Linear,
        InterpolationMethod::CubicSpline,
        InterpolationMethod::Kinematic,
        InterpolationMethod::RandomWalk,
    ]
    .map(|method| InterpolationConfig::new(method, 45.0, 200.0, 0.05, 7));
    let smooth = SmoothConfig::new(SmoothMethod::KalmanCv, 0.01, 0.05);

    for config in &interpolations {
        assert_eq!(
            interpolate_trajectory_presorted_impl(lats, lngs, ms, &ENDS, config),
            interpolate_trajectory_presorted_impl(lats, lngs, s, &ENDS, config)
        );
    }
    for method in [PositionQueryMethod::Linear, PositionQueryMethod::Nearest] {
        // Queries outside a user's span give NaN, so compare the bits.
        let bits = |found: (Vec<f64>, Vec<f64>, Vec<bool>)| {
            let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            (bits(found.0), bits(found.1), found.2)
        };
        assert_eq!(
            bits(interpolate_at_presorted_impl(lats, lngs, ms, &ENDS, &queries, method).unwrap()),
            bits(interpolate_at_presorted_impl(lats, lngs, s, &ENDS, &queries, method).unwrap())
        );
        for r in [rows(), rows_with_missing_times()] {
            let found = |times: Vec<f64>| {
                bits(
                    interpolate_at_indexed_impl(
                        lats, lngs, &times, &r.indices, &ENDS, None, &queries, method,
                    )
                    .unwrap(),
                )
            };
            let milliseconds = bits(
                interpolate_at_indexed_impl(
                    lats, lngs, &r.ms, &r.indices, &ENDS, None, &queries, method,
                )
                .unwrap(),
            );
            assert_eq!(milliseconds, found(r.seconds.clone()));
        }
    }
    assert_eq!(
        smooth_trajectory_presorted_impl(lats, lngs, ms, &ENDS, &smooth),
        smooth_trajectory_presorted_impl(lats, lngs, s, &ENDS, &smooth)
    );
    for r in [rows(), rows_with_missing_times()] {
        for config in &interpolations {
            assert_eq!(
                interpolate_trajectory_indexed_impl(
                    lats, lngs, &r.ms, &r.indices, &ENDS, None, config
                ),
                interpolate_trajectory_indexed_impl(
                    lats, lngs, &r.seconds, &r.indices, &ENDS, None, config
                )
            );
        }
        let bits = |found: Result<(Vec<f64>, Vec<f64>), String>| {
            let (lats, lngs) = found.unwrap();
            lats.into_iter()
                .chain(lngs)
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(smooth_trajectory_indexed_impl(
                lats, lngs, &r.ms, &r.indices, &ENDS, None, &smooth
            )),
            bits(smooth_trajectory_indexed_impl(
                lats, lngs, &r.seconds, &r.indices, &ENDS, None, &smooth
            ))
        );
    }
}
