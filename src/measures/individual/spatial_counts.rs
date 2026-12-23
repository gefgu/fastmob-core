//! Number of visits (rows) and of distinct locations (exact coordinate pairs) per user.

use rayon::prelude::*;

use crate::utils::grouping;
use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::{
    validate_coord_ends, validate_coord_ranges, validate_ends, validate_indexed_coord_ends,
    validate_indexed_ends, validate_ranges,
};

/// Distinct coordinate pairs among `rows`; `row_count` is how many rows to expect.
fn count_distinct(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize> + Clone,
) -> u64 {
    let visits = rows.map(|idx| grouping::coordinate_key(latitudes[idx], longitudes[idx]));
    if let Some(groups) = grouping::hashed_groups(visits.clone().map(|key| (key, ())), |_, ()| {}) {
        return groups.len() as u64;
    }
    let mut keys = Vec::with_capacity(row_count);
    keys.extend(visits);
    grouping::sort(&mut keys);
    keys.chunk_by(|a, b| a == b).count() as u64
}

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

/// [`number_of_visits_indexed_impl`] without an index: the number of rows of each code below
/// `num_groups`, not counting null rows.
pub fn number_of_visits_grouped_impl(
    codes: &[u32],
    num_groups: usize,
    valid_rows: Option<&[bool]>,
) -> Result<Vec<u64>, String> {
    validate_mask(valid_rows, codes.len(), "values")?;
    let mut counts = vec![0u64; num_groups];
    for (row, &code) in codes.iter().enumerate() {
        let count = counts
            .get_mut(code as usize)
            .ok_or_else(|| "uid code must be less than num_groups".to_string())?;
        *count += u64::from(valid_rows.is_none_or(|valid| valid[row]));
    }
    Ok(counts)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_visits_count_the_rows_of_each_code() {
        let codes = [1, 0, 1, 2, 1];
        assert_eq!(
            number_of_visits_grouped_impl(&codes, 4, None),
            Ok(vec![1, 3, 1, 0])
        );
        let valid = [true, false, false, true, true];
        assert_eq!(
            number_of_visits_grouped_impl(&codes, 3, Some(&valid)),
            Ok(vec![0, 2, 1])
        );
        assert!(number_of_visits_grouped_impl(&codes, 2, None).is_err());
        assert!(number_of_visits_grouped_impl(&codes, 3, Some(&[true])).is_err());
    }
}
