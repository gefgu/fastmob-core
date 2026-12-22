//! Longest jump: the largest distance between two consecutive points of a user.

use rayon::prelude::*;

use super::valid_points;
use crate::utils::haversine::{adjacent_haversine_max_km, haversine_km};
use crate::utils::helpers::user_range;
use crate::utils::{ranges_from_ends, validate_coord_ranges, validate_indexed_coord_ends};

/// Longest jump in km of each `(start, end)` range; NaN for ranges with fewer than two points.
pub fn maximum_distance_ranges_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ranges: &[(usize, usize)],
) -> Result<Vec<f64>, String> {
    validate_coord_ranges(latitudes, longitudes, ranges)?;

    let results: Vec<f64> = ranges
        .par_iter()
        .map(|&(start, end)| {
            if end - start < 2 {
                return f64::NAN;
            }
            adjacent_haversine_max_km(latitudes, longitudes, start, end)
        })
        .collect();

    Ok(results)
}

/// [`maximum_distance_ranges_impl`] for cumulative `ends`.
pub fn maximum_distance_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> Result<Vec<f64>, String> {
    let ranges = ranges_from_ends(ends)?;
    maximum_distance_ranges_impl(latitudes, longitudes, &ranges)
}

/// [`maximum_distance_impl`] through `indices`, skipping invalid points.
///
/// # Panics
///
/// `valid_rows`, when given, must cover every coordinate row; its length is not checked.
pub fn maximum_distance_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;

    let results: Vec<f64> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let valid = valid_points(
                latitudes,
                longitudes,
                valid_rows,
                &indices[user_range(ends, i)],
            );
            if valid.len() < 2 {
                return f64::NAN;
            }
            (1..valid.len())
                .map(|pos| {
                    haversine_km(
                        latitudes[valid[pos - 1]],
                        longitudes[valid[pos - 1]],
                        latitudes[valid[pos]],
                        longitudes[valid[pos]],
                    )
                })
                .fold(0.0f64, f64::max)
        })
        .collect();

    Ok(results)
}
