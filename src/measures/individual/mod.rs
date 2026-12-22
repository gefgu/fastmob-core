//! Per-user mobility measures.
//!
//! Each kernel handles many users in one call, described by `(start, end)` ranges, cumulative
//! `ends`, or `indices` plus `ends` (see [`crate::utils::helpers`]). The indexed variants skip
//! rows that are null or non-finite.

pub mod activity;
pub mod diversity;
pub mod entropy;
pub mod home_location;
pub mod individual_mobility_network;
pub mod jump_lengths;
pub mod k_radius_of_gyration;
pub mod location_frequency;
pub mod max_distance_from_point;
pub mod maximum_distance;
pub mod motifs;
pub mod radius_of_gyration;
pub mod recency_rank;
pub mod spatial_counts;
pub mod time_ordering;
pub mod total_distance;
pub mod uncorrelated_entropy;
pub mod waiting_times;

use rayon::prelude::*;

use crate::utils::helpers::is_valid_point;

/// Builds the flat array where user `i` owns `value_ends[i - 1]..value_ends[i]`, filling each
/// user's slice with `fill(i, slice)` in parallel.
fn fill_per_user(value_ends: &[usize], fill: impl Fn(usize, &mut [f64]) + Sync) -> Vec<f64> {
    let mut values = vec![0.0; value_ends.last().copied().unwrap_or(0)];
    let mut rest = values.as_mut_slice();
    let mut chunks = Vec::with_capacity(value_ends.len());
    let mut start = 0;
    for &end in value_ends {
        let (chunk, next) = rest.split_at_mut(end - start);
        chunks.push(chunk);
        rest = next;
        start = end;
    }
    chunks
        .into_par_iter()
        .enumerate()
        .for_each(|(i, chunk)| fill(i, chunk));
    values
}

/// Concatenates one list of values per user into `(value_starts, value_ends, values)`.
fn flatten_per_user(groups: Vec<Vec<f64>>) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut value_starts = Vec::with_capacity(groups.len());
    let mut value_ends = Vec::with_capacity(groups.len());
    let mut values = Vec::with_capacity(groups.iter().map(Vec::len).sum());
    for mut group in groups {
        value_starts.push(values.len());
        values.append(&mut group);
        value_ends.push(values.len());
    }
    (value_starts, value_ends, values)
}

/// The rows listed in `indices` that hold a usable point, in the same order.
fn valid_points<'a>(
    latitudes: &'a [f64],
    longitudes: &'a [f64],
    valid_rows: Option<&'a [bool]>,
    indices: &'a [usize],
) -> impl Iterator<Item = usize> + 'a {
    indices
        .iter()
        .copied()
        .filter(move |&idx| is_valid_point(latitudes, longitudes, valid_rows, idx))
}
