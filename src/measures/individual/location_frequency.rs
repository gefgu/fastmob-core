//! Visit frequency of each location of each user. A location is an exact `(lat, lng)` pair and
//! locations are ordered by visits, most visited first (ties by latitude, then longitude).
//!
//! Three output shapes, each for "presorted" (cumulative `ends`) and "indexed" input. Rows are
//! skipped if non-finite, or if excluded by `valid_rows` / `is_valid_row`.
//!
//! - data: `(lats, lngs, counts, user_starts, user_ends)`;
//! - values: `(lats, lngs, values, user_indices, user_starts, user_ends, rank_means)`, where
//!   `rank_means[r]` averages the `r`-th value over the users that have one;
//! - rank: `(lats, lngs, ranks, user_indices)`, ranks starting at 1.

use std::cmp::Reverse;

use rayon::prelude::*;

use crate::utils::grouping;
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

/// `(lat, lng, visits)` of each location of one user.
type UserLocations = Vec<(f64, f64, u64)>;

type LocFreqData = (Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>, Vec<usize>);
type LocFreqValuesData = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<f64>,
);

/// Builds the "data" shape.
fn location_frequency_data_from_locs(per_user: Vec<UserLocations>) -> LocFreqData {
    let (starts, ends) = grouping::column_bounds(&per_user);
    (
        grouping::column(&per_user, |_, _, loc| loc.0),
        grouping::column(&per_user, |_, _, loc| loc.1),
        grouping::column(&per_user, |_, _, loc| loc.2),
        starts,
        ends,
    )
}

/// Each distinct location with its number of rows, most visited first, then by coordinates.
fn count_locations(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize> + Clone,
) -> UserLocations {
    let visits = rows.filter_map(|idx| {
        let (lat, lng) = (latitudes[idx], longitudes[idx]);
        (lat.is_finite() && lng.is_finite()).then(|| grouping::coordinate_key(lat, lng))
    });
    let mut counts: Vec<(Reverse<u64>, (i64, i64))> =
        match grouping::hashed_groups(visits.clone().map(|key| (key, ())), |_, ()| {}) {
            Some(groups) => groups
                .into_iter()
                .map(|(key, (count, ()))| (Reverse(count), key))
                .collect(),
            None => {
                let mut keys = Vec::with_capacity(row_count);
                keys.extend(visits);
                grouping::sort(&mut keys);
                keys.chunk_by(|a, b| a == b)
                    .map(|run| (Reverse(run.len() as u64), run[0]))
                    .collect()
            }
        };
    grouping::sort(&mut counts);
    counts
        .into_iter()
        .map(|(Reverse(count), key)| {
            let (lat, lng) = grouping::key_coordinates(key);
            (lat, lng, count)
        })
        .collect()
}

fn collect_indexed(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    is_valid_row: impl Fn(usize) -> bool + Sync,
) -> Vec<UserLocations> {
    (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            let valid = rows.iter().copied().filter(|&idx| is_valid_row(idx));
            count_locations(latitudes, longitudes, rows.len(), valid)
        })
        .collect()
}

/// [`count_locations`] of every user of presorted input, without validating it.
fn collect_presorted(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    is_valid_row: impl Fn(usize) -> bool + Sync,
) -> Vec<UserLocations> {
    (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            let row_count = rows.len();
            let valid = rows.filter(|&idx| is_valid_row(idx));
            count_locations(latitudes, longitudes, row_count, valid)
        })
        .collect()
}

/// Visit counts per user for indexed input ("data" shape).
pub fn location_frequency_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<LocFreqData, String> {
    Ok(location_frequency_data_from_locs(
        location_frequency_locs_for_indexed(latitudes, longitudes, indices, ends, valid_rows)?,
    ))
}

/// [`location_frequency_indexed_impl`] with rows selected by a predicate.
pub fn location_frequency_indexed_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    is_valid_row: F,
) -> Result<LocFreqData, String>
where
    F: Fn(usize) -> bool + Sync,
{
    Ok(location_frequency_data_from_locs(
        location_frequency_locs_for_indexed_with_row_validity_impl(
            latitudes,
            longitudes,
            indices,
            ends,
            is_valid_row,
        )?,
    ))
}

/// Builds the "values" shape; with `normalize`, values are shares of the user's visits.
fn location_frequency_from_locs(
    per_user: Vec<UserLocations>,
    normalize: bool,
) -> LocFreqValuesData {
    let totals: Vec<u64> = per_user
        .par_iter()
        .map(|locs| locs.iter().map(|loc| loc.2).sum())
        .collect();
    let value = |user: usize, count: u64| {
        if !normalize {
            count as f64
        } else if totals[user] == 0 {
            0.0
        } else {
            count as f64 / totals[user] as f64
        }
    };
    let values = grouping::column(&per_user, |user, _, loc| value(user, loc.2));
    let (starts, ends) = grouping::column_bounds(&per_user);

    // Added user by user: the mean of a rank does not depend on the number of threads.
    let max_locs: usize = per_user.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut rank_sums = vec![0.0f64; max_locs];
    let mut rank_counts = vec![0usize; max_locs];
    for (&start, &end) in starts.iter().zip(&ends) {
        for (rank, &value) in values[start..end].iter().enumerate() {
            rank_sums[rank] += value;
            rank_counts[rank] += 1;
        }
    }
    let rank_means = rank_sums
        .into_iter()
        .zip(rank_counts)
        .filter_map(|(sum, count)| (count > 0).then_some(sum / count as f64))
        .collect();

    (
        grouping::column(&per_user, |_, _, loc| loc.0),
        grouping::column(&per_user, |_, _, loc| loc.1),
        values,
        grouping::column(&per_user, |user, _, _| user),
        starts,
        ends,
        rank_means,
    )
}

fn location_frequency_locs_for_indexed(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<UserLocations>, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    Ok(collect_indexed(
        latitudes,
        longitudes,
        indices,
        ends,
        |idx| valid_rows.is_none_or(|v| v[idx]),
    ))
}

/// The sorted `(lat, lng, visits)` list of every user of indexed input.
pub fn location_frequency_locs_for_indexed_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    is_valid_row: F,
) -> Result<Vec<Vec<(f64, f64, u64)>>, String>
where
    F: Fn(usize) -> bool + Sync,
{
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    Ok(collect_indexed(
        latitudes,
        longitudes,
        indices,
        ends,
        is_valid_row,
    ))
}

fn location_frequency_locs_for_presorted(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<UserLocations>, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    Ok(collect_presorted(latitudes, longitudes, ends, |idx| {
        valid_rows.is_none_or(|v| v[idx])
    }))
}

/// The sorted `(lat, lng, visits)` list of every user of presorted input.
pub fn location_frequency_locs_for_presorted_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    is_valid_row: F,
) -> Result<Vec<Vec<(f64, f64, u64)>>, String>
where
    F: Fn(usize) -> bool + Sync,
{
    validate_coord_ends(latitudes, longitudes, ends)?;
    Ok(collect_presorted(latitudes, longitudes, ends, is_valid_row))
}

/// Visit counts or shares per user for indexed input ("values" shape).
pub fn location_frequency_indexed_values_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    normalize: bool,
    valid_rows: Option<&[bool]>,
) -> Result<LocFreqValuesData, String> {
    Ok(location_frequency_from_locs(
        location_frequency_locs_for_indexed(latitudes, longitudes, indices, ends, valid_rows)?,
        normalize,
    ))
}

/// [`location_frequency_indexed_values_impl`] with rows selected by a predicate.
pub fn location_frequency_indexed_values_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    normalize: bool,
    is_valid_row: F,
) -> Result<LocFreqValuesData, String>
where
    F: Fn(usize) -> bool + Sync,
{
    Ok(location_frequency_from_locs(
        location_frequency_locs_for_indexed_with_row_validity_impl(
            latitudes,
            longitudes,
            indices,
            ends,
            is_valid_row,
        )?,
        normalize,
    ))
}

/// [`location_frequency_indexed_values_impl`] for presorted input.
pub fn location_frequency_presorted_values_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    normalize: bool,
    valid_rows: Option<&[bool]>,
) -> Result<LocFreqValuesData, String> {
    Ok(location_frequency_from_locs(
        location_frequency_locs_for_presorted(latitudes, longitudes, ends, valid_rows)?,
        normalize,
    ))
}

/// [`location_frequency_presorted_values_impl`] with rows selected by a predicate.
pub fn location_frequency_presorted_values_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    normalize: bool,
    is_valid_row: F,
) -> Result<LocFreqValuesData, String>
where
    F: Fn(usize) -> bool + Sync,
{
    Ok(location_frequency_from_locs(
        location_frequency_locs_for_presorted_with_row_validity_impl(
            latitudes,
            longitudes,
            ends,
            is_valid_row,
        )?,
        normalize,
    ))
}

type FrequencyRankData = (Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>);

/// Builds the "rank" shape.
fn frequency_rank_from_locs(per_user: Vec<UserLocations>) -> FrequencyRankData {
    (
        grouping::column(&per_user, |_, _, loc| loc.0),
        grouping::column(&per_user, |_, _, loc| loc.1),
        grouping::column(&per_user, |_, rank, _| (rank + 1) as u64),
        grouping::column(&per_user, |user, _, _| user),
    )
}

pub fn frequency_rank_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<FrequencyRankData, String> {
    Ok(frequency_rank_from_locs(
        location_frequency_locs_for_indexed(latitudes, longitudes, indices, ends, valid_rows)?,
    ))
}

/// [`frequency_rank_indexed_impl`] with rows selected by a predicate.
pub fn frequency_rank_indexed_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    is_valid_row: F,
) -> Result<FrequencyRankData, String>
where
    F: Fn(usize) -> bool + Sync,
{
    Ok(frequency_rank_from_locs(
        location_frequency_locs_for_indexed_with_row_validity_impl(
            latitudes,
            longitudes,
            indices,
            ends,
            is_valid_row,
        )?,
    ))
}

/// [`frequency_rank_indexed_impl`] for presorted input.
pub fn frequency_rank_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<FrequencyRankData, String> {
    Ok(frequency_rank_from_locs(
        location_frequency_locs_for_presorted(latitudes, longitudes, ends, valid_rows)?,
    ))
}

/// [`frequency_rank_presorted_impl`] with rows selected by a predicate.
pub fn frequency_rank_presorted_with_row_validity_impl<F>(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    is_valid_row: F,
) -> Result<FrequencyRankData, String>
where
    F: Fn(usize) -> bool + Sync,
{
    Ok(frequency_rank_from_locs(
        location_frequency_locs_for_presorted_with_row_validity_impl(
            latitudes,
            longitudes,
            ends,
            is_valid_row,
        )?,
    ))
}
