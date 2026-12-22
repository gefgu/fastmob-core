//! Individual mobility network: per user, a directed graph of the moves between locations,
//! each edge weighted by the number of trips.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::helpers::{is_valid_point, user_range};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

/// One row per edge: `(lat_origins, lng_origins, lat_dests, lng_dests, n_trips, user_indices)`.
type MobilityNetworkData = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u64>, Vec<usize>);

/// Coordinate bits of an edge's two ends.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct EdgeKey {
    lat_origin: u64,
    lng_origin: u64,
    lat_dest: u64,
    lng_dest: u64,
}

struct Edge {
    lat_origin: f64,
    lng_origin: f64,
    lat_dest: f64,
    lng_dest: f64,
    count: u64,
}

/// Counts one trip, keeping edges in order of first appearance.
fn push_transition(
    latitudes: &[f64],
    longitudes: &[f64],
    self_loops: bool,
    origin_idx: usize,
    dest_idx: usize,
    edges: &mut Vec<Edge>,
    positions: &mut FxHashMap<EdgeKey, usize>,
) {
    let key = EdgeKey {
        lat_origin: latitudes[origin_idx].to_bits(),
        lng_origin: longitudes[origin_idx].to_bits(),
        lat_dest: latitudes[dest_idx].to_bits(),
        lng_dest: longitudes[dest_idx].to_bits(),
    };
    if !self_loops && key.lat_origin == key.lat_dest && key.lng_origin == key.lng_dest {
        return;
    }

    if let Some(&pos) = positions.get(&key) {
        edges[pos].count += 1;
        return;
    }

    let pos = edges.len();
    positions.insert(key, pos);
    edges.push(Edge {
        lat_origin: latitudes[origin_idx],
        lng_origin: longitudes[origin_idx],
        lat_dest: latitudes[dest_idx],
        lng_dest: longitudes[dest_idx],
        count: 1,
    });
}

/// The edges of one user, whose `rows` are in time order. Null and non-finite rows are skipped:
/// the move goes from the previous usable row to the next.
fn network_for_rows(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize>,
    self_loops: bool,
    valid_rows: Option<&[bool]>,
) -> Vec<Edge> {
    let mut edges = Vec::new();
    let mut positions: FxHashMap<EdgeKey, usize> =
        FxHashMap::with_capacity_and_hasher(row_count, Default::default());
    let mut previous_valid: Option<usize> = None;

    for idx in rows {
        if !is_valid_point(latitudes, longitudes, valid_rows, idx) {
            continue;
        }
        if let Some(prev_idx) = previous_valid {
            push_transition(
                latitudes,
                longitudes,
                self_loops,
                prev_idx,
                idx,
                &mut edges,
                &mut positions,
            );
        }
        previous_valid = Some(idx);
    }

    edges
}

fn flatten_user_edges(per_user: Vec<Vec<Edge>>) -> MobilityNetworkData {
    let total_edges: usize = per_user.iter().map(Vec::len).sum();
    let mut lat_origins = Vec::with_capacity(total_edges);
    let mut lng_origins = Vec::with_capacity(total_edges);
    let mut lat_dests = Vec::with_capacity(total_edges);
    let mut lng_dests = Vec::with_capacity(total_edges);
    let mut n_trips = Vec::with_capacity(total_edges);
    let mut user_indices = Vec::with_capacity(total_edges);

    for (user_idx, edges) in per_user.into_iter().enumerate() {
        for edge in edges {
            lat_origins.push(edge.lat_origin);
            lng_origins.push(edge.lng_origin);
            lat_dests.push(edge.lat_dest);
            lng_dests.push(edge.lng_dest);
            n_trips.push(edge.count);
            user_indices.push(user_idx);
        }
    }

    (
        lat_origins,
        lng_origins,
        lat_dests,
        lng_dests,
        n_trips,
        user_indices,
    )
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
    if let Some(valid_rows) = valid_rows
        && valid_rows.len() != latitudes.len()
    {
        return Err("valid_rows and coordinates must have the same length".to_string());
    }

    let per_user = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            network_for_rows(
                latitudes,
                longitudes,
                rows.len(),
                rows.iter().copied(),
                self_loops,
                valid_rows,
            )
        })
        .collect();

    Ok(flatten_user_edges(per_user))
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
    if let Some(valid_rows) = valid_rows
        && valid_rows.len() != latitudes.len()
    {
        return Err("valid_rows and coordinates must have the same length".to_string());
    }

    let per_user = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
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

    Ok(flatten_user_edges(per_user))
}
