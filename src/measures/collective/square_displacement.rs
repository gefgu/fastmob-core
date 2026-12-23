//! Mean square displacement: how far users get from their first point within a time window.

use rayon::prelude::*;

use crate::utils::haversine::haversine_km;
use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::timestamp::Timestamp;
use crate::utils::validate_indexed_coord_ends;

/// Squared haversine distance in km².
pub fn square_displacement_km2(lat0: f64, lng0: f64, lat_t: f64, lng_t: f64) -> f64 {
    let d = haversine_km(lat0, lng0, lat_t, lng_t);
    d * d
}

/// Mean over users of the squared distance in km² from a user's first point to their last point
/// within `delta_s` seconds of it. 0 if no user has a usable row.
///
/// Each user's rows must be in time order. Null and non-finite rows are skipped.
pub fn mean_square_displacement_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    indices: &[usize],
    ends: &[usize],
    delta_s: f64,
    valid_rows: Option<&[bool]>,
) -> Result<f64, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    if latitudes.len() != timestamps.len() {
        return Err(
            "timestamps_s must have the same length as latitudes and longitudes".to_string(),
        );
    }
    // One squared distance per user with a usable row, found in parallel.
    let squared: Vec<Option<f64>> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let valid: Vec<usize> = indices[user_range(ends, i)]
                .iter()
                .copied()
                .filter(|&idx| {
                    is_valid_point(latitudes, longitudes, valid_rows, idx)
                        && timestamps[idx].is_usable()
                })
                .collect();
            let first_idx = *valid.first()?;
            let t_limit = timestamps[first_idx].to_seconds() + delta_s;

            let mut rt_idx = first_idx;
            for &idx in &valid {
                if timestamps[idx].to_seconds() <= t_limit {
                    rt_idx = idx;
                } else {
                    break;
                }
            }

            let d = haversine_km(
                latitudes[first_idx],
                longitudes[first_idx],
                latitudes[rt_idx],
                longitudes[rt_idx],
            );
            Some(d * d)
        })
        .collect();

    // Summed in user order, so that the total does not depend on the threads.
    let (mut total, mut count) = (0.0f64, 0usize);
    for d2 in squared.into_iter().flatten() {
        total += d2;
        count += 1;
    }

    if count == 0 {
        Ok(0.0)
    } else {
        Ok(total / count as f64)
    }
}
