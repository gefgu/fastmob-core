//! Distance travelled: the sum of the distances between consecutive points of a user.

use rayon::prelude::*;

use super::valid_points;
use crate::utils::haversine::{adjacent_haversine_sum_km, haversine_km};
use crate::utils::helpers::user_range;
use crate::utils::{validate_coord_ends, validate_coord_ranges, validate_indexed_coord_ends};

/// Distance travelled in km within each `(start, end)` range; 0 for fewer than two points.
pub fn total_distance_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ranges: &[(usize, usize)],
) -> Result<Vec<f64>, String> {
    validate_coord_ranges(latitudes, longitudes, ranges)?;

    let results: Vec<f64> = ranges
        .par_iter()
        .map(|&(start, end)| {
            if end - start < 2 {
                return 0.0;
            }
            adjacent_haversine_sum_km(latitudes, longitudes, start, end)
        })
        .collect();

    Ok(results)
}

/// [`total_distance_impl`] for cumulative `ends`. Coordinates must be finite.
pub fn total_distance_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> Result<Vec<f64>, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;

    let results: Vec<f64> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            if rows.len() < 2 {
                return 0.0;
            }
            adjacent_haversine_sum_km(latitudes, longitudes, rows.start, rows.end)
        })
        .collect();

    Ok(results)
}

/// [`total_distance_presorted_impl`] through `indices`, skipping invalid points.
///
/// # Panics
///
/// `valid_rows`, when given, must cover every coordinate row; its length is not checked.
pub fn total_distance_indexed_impl(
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
                return 0.0;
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
                .sum()
        })
        .collect();

    Ok(results)
}
