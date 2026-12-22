//! The distinct locations of each user, most recently visited first.
//!
//! "Indexed" and "presorted" inputs must list each user's rows in time order. Null and
//! non-finite rows are skipped.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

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

    let total_locs: usize = per_user.iter().map(|v| v.len()).sum();
    let mut out_lats = Vec::with_capacity(total_locs);
    let mut out_lngs = Vec::with_capacity(total_locs);
    let mut out_user_starts = Vec::with_capacity(ends.len());
    let mut out_user_ends = Vec::with_capacity(ends.len());

    let mut offset = 0usize;
    for locs in per_user {
        out_user_starts.push(offset);
        for (lat, lng) in locs {
            out_lats.push(lat);
            out_lngs.push(lng);
        }
        offset = out_lats.len();
        out_user_ends.push(offset);
    }

    Ok((out_lats, out_lngs, out_user_starts, out_user_ends))
}

/// The distinct locations among one user's rows, scanning `rows` from the latest.
fn distinct_locations(
    latitudes: &[f64],
    longitudes: &[f64],
    valid_rows: Option<&[bool]>,
    row_count: usize,
    rows_latest_first: impl Iterator<Item = usize>,
) -> Vec<(f64, f64)> {
    let mut seen: FxHashSet<(u64, u64)> =
        FxHashSet::with_capacity_and_hasher(row_count, Default::default());
    let mut locs = Vec::new();
    for idx in rows_latest_first {
        if !is_valid_point(latitudes, longitudes, valid_rows, idx) {
            continue;
        }
        let (lat, lng) = (latitudes[idx], longitudes[idx]);
        if seen.insert((lat.to_bits(), lng.to_bits())) {
            locs.push((lat, lng));
        }
    }
    locs
}

/// [`distinct_locations`] of every user of indexed input.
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
    let total_locs: usize = per_user.iter().map(|v| v.len()).sum();
    let mut out_lats = Vec::with_capacity(total_locs);
    let mut out_lngs = Vec::with_capacity(total_locs);
    let mut out_ranks = Vec::with_capacity(total_locs);
    let mut out_user_indices = Vec::with_capacity(total_locs);

    for (user_idx, locs) in per_user.into_iter().enumerate() {
        for (rank_idx, (lat, lng)) in locs.into_iter().enumerate() {
            out_lats.push(lat);
            out_lngs.push(lng);
            out_ranks.push((rank_idx + 1) as u64);
            out_user_indices.push(user_idx);
        }
    }

    (out_lats, out_lngs, out_ranks, out_user_indices)
}

/// Recency rank of each location for indexed input, as `(lats, lngs, ranks, user_indices)`.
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
