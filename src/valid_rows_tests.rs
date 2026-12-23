//! Every function that takes `valid_rows` rejects a mask of the wrong length.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::measures::collective::square_displacement::mean_square_displacement_indexed_impl;
use crate::measures::individual::home_location::home_location_indexed_impl;
use crate::measures::individual::k_radius_of_gyration::k_radius_of_gyration_indexed_impl;
use crate::measures::individual::location_frequency::location_frequency_indexed_values_impl;
use crate::measures::individual::max_distance_from_point::{
    max_distance_from_point_from_ends_impl, max_distance_from_point_indexed_impl,
};
use crate::measures::individual::maximum_distance::maximum_distance_indexed_impl;
use crate::measures::individual::radius_of_gyration::radius_of_gyration_grouped_impl;
use crate::measures::individual::recency_rank::{
    recency_rank_indexed_values_impl, recency_rank_presorted_impl,
};
use crate::measures::individual::spatial_counts::{
    number_of_locations_indexed_impl, number_of_visits_grouped_impl,
};
use crate::measures::individual::total_distance::total_distance_indexed_impl;
use crate::measures::individual::uncorrelated_entropy::uncorrelated_entropy_indexed_impl;
use crate::preprocessing::compress_traj::compress_trajectory_representatives_indexed_impl;
use crate::preprocessing::stay_locations::detect_stay_locations_batch_indexed_impl;
use crate::trajectory::interpolate::{
    InterpolationConfig, InterpolationMethod, interpolate_trajectory_indexed_impl,
};
use crate::trajectory::interpolate_at::{PositionQueryMethod, interpolate_at_indexed_impl};
use crate::trajectory::smooth::{SmoothConfig, SmoothMethod, smooth_trajectory_indexed_impl};

const X: [f64; 2] = [0.0; 2];
const INDICES: [usize; 2] = [0, 1];
const ENDS: [usize; 1] = [2];

/// One entry too few, then one too many.
const WRONG: [&[bool]; 2] = [&[true], &[true; 3]];

fn assert_rejected<T>(name: &str, result: Result<T, String>) {
    let message = result.err().unwrap_or_else(|| panic!("{name} accepted it"));
    assert!(message.contains("valid_rows"), "{name}: {message}");
}

#[test]
fn fallible_functions_return_an_error() {
    let interpolation = InterpolationConfig::new(InterpolationMethod::Linear, 60.0, 100.0, 0.1, 0);
    let smooth = SmoothConfig::new(SmoothMethod::KalmanCv, 0.1, 0.1);
    for mask in WRONG {
        let valid = Some(mask);
        assert_rejected(
            "mean_square_displacement",
            mean_square_displacement_indexed_impl(&X, &X, &X, &INDICES, &ENDS, 1.0, valid),
        );
        assert_rejected(
            "home_location",
            home_location_indexed_impl(&X, &X, &X, &INDICES, &ENDS, 22.0, 7.0, valid),
        );
        assert_rejected(
            "k_radius_of_gyration",
            k_radius_of_gyration_indexed_impl(&X, &X, &X, &INDICES, &ENDS, 2, valid),
        );
        assert_rejected(
            "location_frequency",
            location_frequency_indexed_values_impl(&X, &X, &INDICES, &ENDS, false, valid),
        );
        assert_rejected(
            "max_distance_from_point_from_ends",
            max_distance_from_point_from_ends_impl(&[0.0], &[0.0], &X, &X, &ENDS, valid),
        );
        assert_rejected(
            "max_distance_from_point",
            max_distance_from_point_indexed_impl(&[0.0], &[0.0], &X, &X, &INDICES, &ENDS, valid),
        );
        assert_rejected(
            "maximum_distance",
            maximum_distance_indexed_impl(&X, &X, &INDICES, &ENDS, valid),
        );
        assert_rejected(
            "recency_rank",
            recency_rank_indexed_values_impl(&X, &X, &INDICES, &ENDS, valid),
        );
        assert_rejected(
            "recency_rank_presorted",
            recency_rank_presorted_impl(&X, &X, &ENDS, valid),
        );
        assert_rejected(
            "number_of_locations",
            number_of_locations_indexed_impl(&X, &X, &INDICES, &ENDS, valid),
        );
        assert_rejected(
            "number_of_visits",
            number_of_visits_grouped_impl(&[0, 0], 1, valid),
        );
        assert_rejected(
            "radius_of_gyration",
            radius_of_gyration_grouped_impl(&X, &X, None, 1, valid),
        );
        assert_rejected(
            "total_distance",
            total_distance_indexed_impl(&X, &X, &INDICES, &ENDS, valid),
        );
        assert_rejected(
            "uncorrelated_entropy",
            uncorrelated_entropy_indexed_impl(&X, &X, &INDICES, &ENDS, false, valid),
        );
        assert_rejected(
            "interpolate",
            interpolate_trajectory_indexed_impl(&X, &X, &X, &INDICES, &ENDS, valid, &interpolation),
        );
        assert_rejected(
            "interpolate_at",
            interpolate_at_indexed_impl(
                &X,
                &X,
                &X,
                &INDICES,
                &ENDS,
                valid,
                &[0.0],
                PositionQueryMethod::Linear,
            ),
        );
        assert_rejected(
            "smooth",
            smooth_trajectory_indexed_impl(&X, &X, &X, &INDICES, &ENDS, valid, &smooth),
        );
    }
}

fn assert_panics(name: &str, run: impl FnOnce()) {
    let panic = catch_unwind(AssertUnwindSafe(run)).expect_err(name);
    let message = panic.downcast_ref::<String>().expect(name);
    assert!(message.contains("valid_rows"), "{name}: {message}");
}

#[test]
fn infallible_functions_panic() {
    for mask in WRONG {
        let valid = Some(mask);
        assert_panics("compress_trajectory_representatives", || {
            compress_trajectory_representatives_indexed_impl(&X, &X, &INDICES, &ENDS, valid, 0.1);
        });
        assert_panics("detect_stay_locations", || {
            detect_stay_locations_batch_indexed_impl(
                &X, &X, &X, &INDICES, &ENDS, valid, 0.1, 5.0, 60.0, 0.0, false,
            );
        });
    }
}
