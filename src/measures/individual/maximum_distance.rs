//! Longest jump: the largest distance between two consecutive points of a user.

use rayon::prelude::*;

use super::valid_points;
use crate::utils::haversine::haversine_km;
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::validate_indexed_coord_ends;

/// Longest jump of each user, whose rows are read through `indices`, skipping invalid points.
pub fn maximum_distance_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    let results: Vec<f64> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            let valid: Vec<usize> =
                valid_points(latitudes, longitudes, valid_rows, rows.iter().copied()).collect();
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
