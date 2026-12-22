//! `utils`: validation, user grouping, distances and the local projection.

use fastmob_core::utils::haversine::{
    adjacent_haversine_distances_km, adjacent_haversine_max_km, adjacent_haversine_sum_km,
    haversine_km, haversine_m_batch, local_planar_km_params, point_to_segment_distance_km,
    project_local_planar_km, unproject_local_planar_km,
};
use fastmob_core::utils::*;

use crate::common::{KM_PER_DEGREE, close, close_all, distance_km};

fn message<T>(result: Result<T, String>) -> String {
    result.err().expect("expected an error")
}

#[test]
fn coordinate_ranges_must_be_ordered_and_inside_the_columns() {
    let (lats, lngs) = ([0.0; 3], [0.0; 3]);
    assert!(validate_coord_ranges(&lats, &lngs, &[(0, 3), (2, 2)]).is_ok());
    assert!(message(validate_coord_ranges(&lats, &lngs[..2], &[])).contains("same length"));
    assert!(message(validate_coord_ranges(&lats, &lngs, &[(2, 1)])).contains("less than"));
    assert!(message(validate_coord_ranges(&lats, &lngs, &[(0, 4)])).contains("bounds"));
    assert!(validate_ranges(3, &[(1, 3)]).is_ok());
    assert!(message(validate_ranges(3, &[(2, 1)])).contains("less than"));
    assert!(message(validate_ranges(3, &[(0, 4)])).contains("bounds"));
}

#[test]
fn ends_must_not_decrease_or_pass_the_last_row() {
    assert!(validate_ends(3, &[0, 2, 2, 3]).is_ok());
    assert!(message(validate_ends(3, &[2, 1])).contains("non-decreasing"));
    assert!(message(validate_ends(3, &[4])).contains("bounds"));
    let coords = [0.0; 3];
    assert!(validate_coord_ends(&coords, &coords, &[3]).is_ok());
    assert!(message(validate_coord_ends(&coords, &coords[..1], &[])).contains("same length"));
}

#[test]
fn indexed_ends_are_checked_against_both_lengths() {
    let coords = [0.0; 3];
    assert!(validate_indexed_coord_ends(&coords, &coords, &[2, 0], &[1, 2]).is_ok());
    let check =
        |indices: &[usize], ends: &[usize]| message(validate_indexed_ends(3, indices, ends));
    assert!(check(&[0, 1], &[2, 1]).contains("non-decreasing"));
    assert!(check(&[0, 1], &[3]).contains("index array bounds"));
    assert!(check(&[0, 3], &[2]).contains("coordinate array bounds"));
    let error = validate_indexed_coord_ends(&coords, &coords[..2], &[], &[]);
    assert!(message(error).contains("same length"));

    assert!(validate_indexed_coord_ends_u64(&coords, &coords, &[2, 0], &[2]).is_ok());
    let check =
        |indices: &[u64], ends: &[u64]| message(validate_indexed_ends_u64(3, indices, ends));
    assert!(check(&[0, 1], &[2, 1]).contains("non-decreasing"));
    assert!(check(&[0, 1], &[3]).contains("index array bounds"));
    assert!(check(&[0, 3], &[2]).contains("coordinate array bounds"));
    let error = validate_indexed_coord_ends_u64(&coords, &coords[..2], &[], &[]);
    assert!(message(error).contains("same length"));
}

#[test]
fn ends_become_adjacent_ranges() {
    assert_eq!(
        ranges_from_ends(&[2, 2, 5]).unwrap(),
        [(0, 2), (2, 2), (2, 5)]
    );
    assert!(message(ranges_from_ends(&[2, 1])).contains("non-decreasing"));
}

#[test]
fn rows_are_grouped_by_code_keeping_their_order() {
    // Code 1 never occurs, so it gets no range.
    let (indices, ranges) = user_indices_for_u32_codes(&[2, 0, 2, 0, 2], 3).unwrap();
    assert_eq!(indices, [1, 3, 0, 2, 4]);
    assert_eq!(ranges, [(0, 2), (2, 5)]);
    let (indices, ends) = split_user_index_ranges((indices, ranges));
    assert_eq!(indices.len(), 5);
    assert_eq!(ends, [2, 5]);

    assert_eq!(
        user_indices_for_u32_codes(&[], 0).unwrap(),
        (Vec::new(), Vec::new())
    );
    assert!(message(user_indices_for_u32_codes(&[0], 0)).contains("greater than zero"));
    assert!(message(user_indices_for_u32_codes(&[1], 1)).contains("less than num_groups"));
}

#[test]
fn median_of_odd_even_and_empty_slices() {
    assert_eq!(median_slice_in_place(&mut [5.0, 1.0, 3.0]), 3.0);
    assert_eq!(median_slice_in_place(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
    assert!(median_slice_in_place(&mut []).is_nan());
}

#[test]
fn unique_indices_and_disjoint_ranges_pass_the_debug_checks() {
    debug_assert_unique_indices(3, &[2, 0]);
    debug_assert_disjoint_ranges(4, &[(2, 4), (0, 2)]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "appears more than once")]
fn a_repeated_index_fails_the_debug_check() {
    debug_assert_unique_indices(3, &[1, 1]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "out of bounds")]
fn an_index_past_the_end_fails_the_debug_check() {
    debug_assert_unique_indices(3, &[3]);
}

#[test]
fn haversine_agrees_with_the_formula() {
    let paris = (48.8566, 2.3522);
    let london = (51.5074, -0.1278);
    close(
        haversine_km(paris.0, paris.1, london.0, london.1),
        distance_km(paris, london),
    );
    close(haversine_km(0.0, 0.0, 1.0, 0.0), KM_PER_DEGREE);

    let metres = haversine_m_batch(
        &[paris.0, 0.0],
        &[paris.1, 0.0],
        &[london.0, 1.0],
        &[london.1, 0.0],
    )
    .unwrap();
    close_all(
        &metres,
        &[distance_km(paris, london) * 1000.0, KM_PER_DEGREE * 1000.0],
    );
    assert!(message(haversine_m_batch(&[0.0], &[], &[0.0], &[0.0])).contains("same length"));
}

#[test]
fn adjacent_distances_cover_only_the_range() {
    let lats = [10.0, 0.0, 1.0, 3.0, 50.0];
    let lngs = [0.0; 5];
    close_all(
        &adjacent_haversine_distances_km(&lats, &lngs, 1, 4),
        &[KM_PER_DEGREE, 2.0 * KM_PER_DEGREE],
    );
    close(
        adjacent_haversine_sum_km(&lats, &lngs, 1, 4),
        3.0 * KM_PER_DEGREE,
    );
    close(
        adjacent_haversine_max_km(&lats, &lngs, 1, 4),
        2.0 * KM_PER_DEGREE,
    );
    assert!(adjacent_haversine_distances_km(&lats, &lngs, 2, 3).is_empty());
    assert_eq!(adjacent_haversine_max_km(&lats, &lngs, 2, 2), 0.0);
}

#[test]
fn the_local_projection_keeps_short_distances_and_inverts() {
    let lats = [48.000, 48.010, 48.000];
    let lngs = [2.000, 2.000, 2.015];
    let points = project_local_planar_km(&lats, &lngs);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let flat = (points[i].0 - points[j].0).hypot(points[i].1 - points[j].1);
        let sphere = distance_km((lats[i], lngs[i]), (lats[j], lngs[j]));
        assert!((flat / sphere - 1.0).abs() < 1e-3, "{flat} vs {sphere}");
    }
    let (mean, cos) = local_planar_km_params(&lats);
    close(mean, (lats.iter().sum::<f64>() / 3.0).to_radians());
    let (back_lats, back_lngs) = unproject_local_planar_km(&points, mean, cos);
    close_all(&back_lats, &lats);
    close_all(&back_lngs, &lngs);

    assert!(project_local_planar_km(&[], &[]).is_empty());
    assert_eq!(local_planar_km_params(&[]), (0.0, 1.0));
}

#[test]
fn point_to_segment_distance_is_clamped_to_the_endpoints() {
    let (a, b) = ((0.0, 0.0), (4.0, 0.0));
    // Above the middle, before the start, past the end.
    close(point_to_segment_distance_km((2.0, 3.0), a, b), 3.0);
    close(point_to_segment_distance_km((-3.0, 4.0), a, b), 5.0);
    close(point_to_segment_distance_km((7.0, 4.0), a, b), 5.0);
    // A segment of no length is a point.
    close(point_to_segment_distance_km((3.0, 4.0), a, a), 5.0);
}

#[test]
fn all_finite_is_false_for_any_non_finite_value() {
    assert!(all_finite(&[1.0, -2.0]));
    assert!(!all_finite(&[1.0, f64::NAN]));
}
