//! Farthest point of each user from a given point, typically their home.

use rayon::prelude::*;

use crate::utils::haversine::haversine_km;
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_coord_ranges, validate_indexed_coord_ends};

/// Checks that there is one `(lat, lng)` home per user.
fn validate_homes(home_lats: &[f64], home_lngs: &[f64], users: usize) -> Result<(), String> {
    if home_lats.len() != home_lngs.len() {
        return Err("home_lats and home_lngs must have the same length".to_string());
    }
    if home_lats.len() != users {
        return Err("home coordinates and ranges must have the same length".to_string());
    }
    Ok(())
}

/// Largest distance in km from `home` to any of `rows`; 0 if there are none.
fn farthest_km(
    home: (f64, f64),
    latitudes: &[f64],
    longitudes: &[f64],
    rows: impl Iterator<Item = usize>,
) -> f64 {
    rows.map(|idx| haversine_km(home.0, home.1, latitudes[idx], longitudes[idx]))
        .fold(0.0f64, f64::max)
}

/// Farthest distance in km from user `i`'s home, over range `i`.
pub fn max_distance_from_point_impl(
    home_lats: &[f64],
    home_lngs: &[f64],
    latitudes: &[f64],
    longitudes: &[f64],
    ranges: &[(usize, usize)],
) -> Result<Vec<f64>, String> {
    validate_homes(home_lats, home_lngs, ranges.len())?;
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_coord_ranges(latitudes, longitudes, ranges)?;

    let results: Vec<f64> = ranges
        .par_iter()
        .enumerate()
        .map(|(i, &(start, end))| {
            let home = (home_lats[i], home_lngs[i]);
            farthest_km(home, latitudes, longitudes, start..end)
        })
        .collect();

    Ok(results)
}

/// [`max_distance_from_point_impl`] for cumulative `ends`, skipping null rows. Coordinates of
/// the other rows must be finite.
pub fn max_distance_from_point_from_ends_impl(
    home_lats: &[f64],
    home_lngs: &[f64],
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_homes(home_lats, home_lngs, ends.len())?;
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    let results: Vec<f64> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let home = (home_lats[i], home_lngs[i]);
            let rows = user_range(ends, i).filter(|&idx| valid_rows.is_none_or(|v| v[idx]));
            farthest_km(home, latitudes, longitudes, rows)
        })
        .collect();

    Ok(results)
}

/// [`max_distance_from_point_from_ends_impl`] through `indices`.
pub fn max_distance_from_point_indexed_impl(
    home_lats: &[f64],
    home_lngs: &[f64],
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    if home_lats.len() != home_lngs.len() || home_lats.len() != ends.len() {
        return Err("home coordinates and ranges must have the same length".to_string());
    }
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let home = (home_lats[i], home_lngs[i]);
            let rows = indices[user_range(ends, i)]
                .iter()
                .copied()
                .filter(|&idx| valid_rows.is_none_or(|v| v[idx]));
            farthest_km(home, latitudes, longitudes, rows)
        })
        .collect())
}
