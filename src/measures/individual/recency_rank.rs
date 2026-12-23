//! The distinct locations of each user, most recently visited first.
//!
//! "Indexed" and "presorted" inputs must list each user's rows in time order. Null and
//! non-finite rows are skipped.

use rayon::prelude::*;

use crate::utils::grouping;
use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

type RecencyRankData = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>);
type RecencyRankValuesData = (Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>);

/// Locations by recency for indexed input, as `(lats, lngs, user_starts, user_ends)`.
pub fn recency_rank_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<RecencyRankData, String> {
    let per_user = recency_rank_locs_for_indexed(latitudes, longitudes, indices, ends, valid_rows)?;
    let (starts, ends) = grouping::column_bounds(&per_user);

    Ok((
        grouping::column(&per_user, |_, _, loc| loc.0),
        grouping::column(&per_user, |_, _, loc| loc.1),
        starts,
        ends,
    ))
}

/// Each distinct location once, in the order it first comes up in `rows_latest_first`.
fn distinct_locations(
    latitudes: &[f64],
    longitudes: &[f64],
    valid_rows: Option<&[bool]>,
    row_count: usize,
    rows_latest_first: impl Iterator<Item = usize> + Clone,
) -> Vec<(f64, f64)> {
    // A location's key, then when it came up.
    let pairs = rows_latest_first
        .filter(|&idx| is_valid_point(latitudes, longitudes, valid_rows, idx))
        .enumerate()
        .map(|(order, idx)| {
            let key = grouping::coordinate_key(latitudes[idx], longitudes[idx]);
            (key, order)
        });
    // Each location with its latest visit, which is the first to come up.
    let mut visits: Vec<((i64, i64), usize)> =
        match grouping::hashed_groups(pairs.clone(), |_, _| {}) {
            Some(groups) => groups
                .into_iter()
                .map(|(key, (_, order))| (key, order))
                .collect(),
            None => {
                let mut visits = Vec::with_capacity(row_count);
                visits.extend(pairs);
                grouping::sort(&mut visits);
                visits.dedup_by_key(|visit| visit.0);
                visits
            }
        };
    grouping::sort_by(&mut visits, |a, b| a.1.cmp(&b.1));
    visits
        .into_iter()
        .map(|(key, _)| grouping::key_coordinates(key))
        .collect()
}

fn recency_rank_locs_for_indexed(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<Vec<(f64, f64)>>, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            let latest_first = rows.iter().rev().copied();
            distinct_locations(latitudes, longitudes, valid_rows, rows.len(), latest_first)
        })
        .collect())
}

/// [`distinct_locations`] of every user of presorted input.
fn recency_rank_locs_for_presorted(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<Vec<(f64, f64)>>, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            distinct_locations(latitudes, longitudes, valid_rows, rows.len(), rows.rev())
        })
        .collect())
}

/// Flattens to `(lats, lngs, ranks, user_indices)`, ranks starting at 1.
fn recency_rank_from_locs(per_user: Vec<Vec<(f64, f64)>>) -> RecencyRankValuesData {
    (
        grouping::column(&per_user, |_, _, loc| loc.0),
        grouping::column(&per_user, |_, _, loc| loc.1),
        grouping::column(&per_user, |_, rank, _| (rank + 1) as u64),
        grouping::column(&per_user, |user, _, _| user),
    )
}

pub fn recency_rank_indexed_values_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<RecencyRankValuesData, String> {
    Ok(recency_rank_from_locs(recency_rank_locs_for_indexed(
        latitudes, longitudes, indices, ends, valid_rows,
    )?))
}

/// [`recency_rank_indexed_values_impl`] for presorted input.
pub fn recency_rank_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<RecencyRankValuesData, String> {
    Ok(recency_rank_from_locs(recency_rank_locs_for_presorted(
        latitudes, longitudes, ends, valid_rows,
    )?))
}
