//! Mean square displacement: how far users get from their first point within a time window.

use crate::utils::haversine::haversine_km;
use crate::utils::helpers::{is_valid_point, user_range};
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
///
/// # Panics
///
/// `valid_rows`, when given, must cover every coordinate row; its length is not checked.
pub fn mean_square_displacement_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    indices: &[usize],
    ends: &[usize],
    delta_s: f64,
    valid_rows: Option<&[bool]>,
) -> Result<f64, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    if latitudes.len() != timestamps_s.len() {
        return Err(
            "timestamps_s must have the same length as latitudes and longitudes".to_string(),
        );
    }
    let mut total = 0.0f64;
    let mut count = 0usize;

    for i in 0..ends.len() {
        let valid: Vec<usize> = indices[user_range(ends, i)]
            .iter()
            .copied()
            .filter(|&idx| {
                is_valid_point(latitudes, longitudes, valid_rows, idx)
                    && timestamps_s[idx].is_finite()
            })
            .collect();
        if valid.is_empty() {
            continue;
        }
        let first_idx = valid[0];
        let t_limit = timestamps_s[first_idx] + delta_s;

        let mut rt_idx = first_idx;
        for &idx in &valid {
            if timestamps_s[idx] <= t_limit {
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
        total += d * d;
        count += 1;
    }

    if count == 0 {
        Ok(0.0)
    } else {
        Ok(total / count as f64)
    }
}
