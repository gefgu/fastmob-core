//! Number of visits (rows) and of distinct locations (exact coordinate pairs) per user.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::{
    validate_coord_ends, validate_coord_ranges, validate_ends, validate_indexed_coord_ends,
    validate_indexed_ends, validate_ranges,
};

/// Distinct coordinate pairs among `rows`; `row_count` sizes the hash set.
fn count_distinct(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize>,
) -> u64 {
    let mut seen = FxHashSet::with_capacity_and_hasher(row_count, Default::default());
    for idx in rows {
        seen.insert((latitudes[idx].to_bits(), longitudes[idx].to_bits()));
    }
    seen.len() as u64
}

/// Rows in each `(start, end)` range of a table of `n_values` rows.
pub fn number_of_visits_impl(
    n_values: usize,
    ranges: &[(usize, usize)],
) -> Result<Vec<u64>, String> {
    validate_ranges(n_values, ranges)?;
    Ok(ranges
        .iter()
        .map(|&(start, end)| (end - start) as u64)
        .collect())
}

/// [`number_of_visits_impl`] for cumulative `ends`.
pub fn number_of_visits_from_ends_impl(
    n_values: usize,
    ends: &[usize],
) -> Result<Vec<u64>, String> {
    validate_ends(n_values, ends)?;
    Ok((0..ends.len())
        .map(|i| user_range(ends, i).len() as u64)
        .collect())
}

/// [`number_of_visits_from_ends_impl`] through `indices`, not counting null rows.
pub fn number_of_visits_indexed_impl(
    n_values: usize,
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<u64>, String> {
    validate_indexed_ends(n_values, indices, ends)?;
    validate_mask(valid_rows, n_values, "values")?;
    Ok((0..ends.len())
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            match valid_rows {
                None => rows.len() as u64,
                Some(valid) => rows.iter().filter(|&&idx| valid[idx]).count() as u64,
            }
        })
        .collect())
}

/// Distinct locations in each `(start, end)` range. Coordinates must be finite.
pub fn number_of_locations_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ranges: &[(usize, usize)],
) -> Result<Vec<u64>, String> {
    validate_coord_ranges(latitudes, longitudes, ranges)?;
    Ok(ranges
        .par_iter()
        .map(|&(start, end)| count_distinct(latitudes, longitudes, end - start, start..end))
        .collect())
}

/// [`number_of_locations_impl`] for cumulative `ends`.
pub fn number_of_locations_from_ends_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> Result<Vec<u64>, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            count_distinct(latitudes, longitudes, rows.len(), rows)
        })
        .collect())
}

/// [`number_of_locations_from_ends_impl`] through `indices`, skipping invalid points.
pub fn number_of_locations_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<u64>, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            let valid = rows
                .iter()
                .copied()
                .filter(|&idx| is_valid_point(latitudes, longitudes, valid_rows, idx));
            count_distinct(latitudes, longitudes, rows.len(), valid)
        })
        .collect())
}
