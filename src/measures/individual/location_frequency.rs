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

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::helpers::user_range;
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
    let total_locs: usize = per_user.iter().map(|v| v.len()).sum();
    let mut out_lats = Vec::with_capacity(total_locs);
    let mut out_lngs = Vec::with_capacity(total_locs);
    let mut out_counts = Vec::with_capacity(total_locs);
    let mut out_user_starts = Vec::with_capacity(per_user.len());
    let mut out_user_ends = Vec::with_capacity(per_user.len());

    let mut offset = 0usize;
    for locs in per_user {
        out_user_starts.push(offset);
        for (lat, lng, count) in locs {
            out_lats.push(lat);
            out_lngs.push(lng);
            out_counts.push(count);
        }
        offset = out_lats.len();
        out_user_ends.push(offset);
    }

    (
        out_lats,
        out_lngs,
        out_counts,
        out_user_starts,
        out_user_ends,
    )
}

/// Counts the visits to each location among one user's rows.
fn count_locations(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize>,
) -> UserLocations {
    let mut counts: FxHashMap<(u64, u64), (f64, f64, u64)> =
        FxHashMap::with_capacity_and_hasher(row_count, Default::default());
    for idx in rows {
        let (lat, lng) = (latitudes[idx], longitudes[idx]);
        if !lat.is_finite() || !lng.is_finite() {
            continue;
        }
        let entry = counts
            .entry((lat.to_bits(), lng.to_bits()))
            .or_insert((lat, lng, 0));
        entry.2 += 1;
    }
    let mut locs: UserLocations = counts.into_values().collect();
    locs.sort_unstable_by(|a, b| {
        b.2.cmp(&a.2)
            .then(a.0.total_cmp(&b.0))
            .then(a.1.total_cmp(&b.1))
    });
    locs
}

/// [`count_locations`] of every user of indexed input, without validating it.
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

/// Checks that a validity mask, if given, has one entry per coordinate row.
fn validate_mask(valid_rows: Option<&[bool]>, rows: usize) -> Result<(), String> {
    if valid_rows.is_some_and(|valid| valid.len() != rows) {
        return Err("valid_rows and coordinates must have the same length".to_string());
    }
    Ok(())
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
    let total_locs: usize = per_user.iter().map(|v| v.len()).sum();
    let max_locs: usize = per_user.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut out_lats = Vec::with_capacity(total_locs);
    let mut out_lngs = Vec::with_capacity(total_locs);
    let mut out_values = Vec::with_capacity(total_locs);
    let mut out_user_indices = Vec::with_capacity(total_locs);
    let mut out_user_starts = Vec::with_capacity(per_user.len());
    let mut out_user_ends = Vec::with_capacity(per_user.len());
    let mut rank_sums = vec![0.0f64; max_locs];
    let mut rank_counts = vec![0usize; max_locs];

    let mut offset = 0usize;
    for (user_idx, locs) in per_user.into_iter().enumerate() {
        out_user_starts.push(offset);
        let total: u64 = locs.iter().map(|loc| loc.2).sum();
        for (rank_idx, (lat, lng, count)) in locs.into_iter().enumerate() {
            let value = if normalize {
                if total == 0 {
                    0.0
                } else {
                    count as f64 / total as f64
                }
            } else {
                count as f64
            };
            out_lats.push(lat);
            out_lngs.push(lng);
            out_values.push(value);
            out_user_indices.push(user_idx);
            rank_sums[rank_idx] += value;
            rank_counts[rank_idx] += 1;
        }
        offset = out_lats.len();
        out_user_ends.push(offset);
    }

    let rank_means = rank_sums
        .into_iter()
        .zip(rank_counts)
        .filter_map(|(sum, count)| (count > 0).then_some(sum / count as f64))
        .collect();

    (
        out_lats,
        out_lngs,
        out_values,
        out_user_indices,
        out_user_starts,
        out_user_ends,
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
    validate_mask(valid_rows, latitudes.len())?;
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
    validate_mask(valid_rows, latitudes.len())?;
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
    let total_locs: usize = per_user.iter().map(|v| v.len()).sum();
    let mut out_lats = Vec::with_capacity(total_locs);
    let mut out_lngs = Vec::with_capacity(total_locs);
    let mut out_ranks = Vec::with_capacity(total_locs);
    let mut out_user_indices = Vec::with_capacity(total_locs);

    for (user_idx, locs) in per_user.into_iter().enumerate() {
        for (rank_idx, (lat, lng, _count)) in locs.into_iter().enumerate() {
            out_lats.push(lat);
            out_lngs.push(lng);
            out_ranks.push((rank_idx + 1) as u64);
            out_user_indices.push(user_idx);
        }
    }

    (out_lats, out_lngs, out_ranks, out_user_indices)
}

/// Frequency rank of each location for indexed input ("rank" shape).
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
