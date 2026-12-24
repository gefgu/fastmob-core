//! Individual mobility network: per user, a directed graph of the moves between locations,
//! each edge weighted by the number of trips.

use std::hash::{BuildHasher, Hash};

use rayon::prelude::*;
use rustc_hash::FxBuildHasher;

use super::valid_points;
use crate::utils::grouping;
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

/// One row per edge: `(lat_origins, lng_origins, lat_dests, lng_dests, n_trips, user_indices)`.
type MobilityNetworkData = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>);

/// A distinct transition: the two rows where it first happens, and how often it happens.
struct Edge {
    origin: usize,
    dest: usize,
    count: u64,
}

/// One row per distinct transition between consecutive valid rows, in the order each first
/// happens.
fn network_for_rows(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize>,
    self_loops: bool,
    valid_rows: Option<&[bool]>,
) -> Vec<Edge> {
    let bits = |idx: usize| (latitudes[idx].to_bits(), longitudes[idx].to_bits());
    let mut transitions: Vec<(usize, usize)> = Vec::with_capacity(row_count);
    let mut previous_valid: Option<usize> = None;
    for idx in valid_points(latitudes, longitudes, valid_rows, rows) {
        if let Some(origin) = previous_valid
            && (self_loops || bits(origin) != bits(idx))
        {
            transitions.push((origin, idx));
        }
        previous_valid = Some(idx);
    }

    let key = |order: usize| {
        let (origin, dest) = transitions[order];
        (bits(origin), bits(dest))
    };
    let edge = |order: usize, count: u64| {
        let (origin, dest) = transitions[order];
        Edge {
            origin,
            dest,
            count,
        }
    };
    // Each distinct transition with where it first happens, which is the first to come up.
    let pairs = (0..transitions.len()).map(|order| (key(order), order));
    if let Some(groups) = grouping::hashed_groups(pairs, |_, _| {}) {
        let mut firsts: Vec<(usize, u64)> = groups
            .into_values()
            .map(|(count, order)| (order, count))
            .collect();
        grouping::sort(&mut firsts);
        return firsts
            .into_iter()
            .map(|(order, count)| edge(order, count))
            .collect();
    }
    let counts = first_occurrence_counts(transitions.len(), key);
    counts
        .into_iter()
        .enumerate()
        .filter(|&(_, count)| count > 0)
        .map(|(order, count)| edge(order, count))
        .collect()
}

/// For each of `len` items, the number of items with its key if it is the first of them, else 0.
///
/// The items are sorted by a hash of their key, so equal ones meet; where different keys share a
/// hash, the keys themselves are sorted.
fn first_occurrence_counts<K: Ord + Hash>(len: usize, key: impl Fn(usize) -> K + Sync) -> Vec<u64> {
    let hasher = FxBuildHasher;
    let mut hashes: Vec<(u64, usize)> = (0..len)
        .into_par_iter()
        .with_min_len(grouping::PARALLEL_MIN_LEN)
        .map(|item| (hasher.hash_one(key(item)), item))
        .collect();
    grouping::sort(&mut hashes);

    let mut counts = vec![0; len];
    for run in hashes.chunk_by_mut(|a, b| a.0 == b.0) {
        let first = key(run[0].1);
        if run[1..].iter().all(|&(_, item)| key(item) == first) {
            counts[run[0].1] = run.len() as u64;
        } else {
            run.sort_by_key(|&(_, item)| key(item));
            for same in run.chunk_by(|a, b| key(a.1) == key(b.1)) {
                counts[same[0].1] = same.len() as u64;
            }
        }
    }
    counts
}

fn flatten_user_edges(
    latitudes: &[f64],
    longitudes: &[f64],
    per_user: Vec<Vec<Edge>>,
) -> MobilityNetworkData {
    (
        grouping::column(&per_user, |_, _, edge| latitudes[edge.origin]),
        grouping::column(&per_user, |_, _, edge| longitudes[edge.origin]),
        grouping::column(&per_user, |_, _, edge| latitudes[edge.dest]),
        grouping::column(&per_user, |_, _, edge| longitudes[edge.dest]),
        grouping::column(&per_user, |_, _, edge| edge.count),
        grouping::column(&per_user, |user, _, _| user),
    )
}

fn networks_per_user<I: ExactSizeIterator<Item = usize>>(
    latitudes: &[f64],
    longitudes: &[f64],
    n_users: usize,
    rows_of: impl Fn(usize) -> I + Sync,
    self_loops: bool,
    valid_rows: Option<&[bool]>,
) -> MobilityNetworkData {
    let per_user = (0..n_users)
        .into_par_iter()
        .map(|i| {
            let rows = rows_of(i);
            network_for_rows(
                latitudes,
                longitudes,
                rows.len(),
                rows,
                self_loops,
                valid_rows,
            )
        })
        .collect();

    flatten_user_edges(latitudes, longitudes, per_user)
}

/// Networks of all users of indexed input. Self-loops are kept only with `self_loops`.
pub fn individual_mobility_network_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    self_loops: bool,
    valid_rows: Option<&[bool]>,
) -> Result<MobilityNetworkData, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok(networks_per_user(
        latitudes,
        longitudes,
        ends.len(),
        |i| indices[user_range(ends, i)].iter().copied(),
        self_loops,
        valid_rows,
    ))
}

/// [`individual_mobility_network_indexed_impl`] for presorted input.
pub fn individual_mobility_network_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    self_loops: bool,
    valid_rows: Option<&[bool]>,
) -> Result<MobilityNetworkData, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok(networks_per_user(
        latitudes,
        longitudes,
        ends.len(),
        |i| user_range(ends, i),
        self_loops,
        valid_rows,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keys that all share one hash, as colliding transitions would.
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct Colliding(usize);

    impl Hash for Colliding {
        fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
    }

    #[test]
    fn items_are_counted_at_their_first_occurrence_even_when_hashes_collide() {
        let keys = [2, 1, 2, 3, 1, 2];
        let expected = vec![3, 2, 0, 1, 0, 0];
        assert_eq!(first_occurrence_counts(6, |i| keys[i]), expected);
        assert_eq!(first_occurrence_counts(6, |i| Colliding(keys[i])), expected);
    }
}
