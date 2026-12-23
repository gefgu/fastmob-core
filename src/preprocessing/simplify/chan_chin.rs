//! Chan-Chin simplification (Chan & Chin, 1996): few segments within a distance tolerance.
//!
//! 1. Walk forward, always jumping to the farthest feasible point ([`super::corridor`]).
//! 2. Do the same backwards from the end.
//! 3. Take the path with the fewest segments through the edges of both walks.
//!
//! Every dropped point is within the tolerance of the segment that replaces it, in the local
//! planar projection.

use std::collections::VecDeque;

use crate::utils::haversine::project_local_planar_km;

use super::corridor::Corridor;

/// The greedy walk from the first to the last index.
fn forward_wedge_path(coords: &[(f64, f64)], tolerance: f64) -> Vec<usize> {
    let n = coords.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    let mut corridor = Corridor::new(coords, tolerance);
    let mut path = vec![0usize];
    let mut anchor = 0usize;
    while anchor < n - 1 {
        let next = corridor.farthest(anchor);
        path.push(next);
        anchor = next;
    }
    path
}

/// [`forward_wedge_path`] run from the end, returned in ascending order.
fn backward_wedge_path(coords: &[(f64, f64)], tolerance: f64) -> Vec<usize> {
    let n = coords.len();
    let reversed: Vec<(f64, f64)> = coords.iter().rev().copied().collect();
    let reversed_path = forward_wedge_path(&reversed, tolerance);

    let mut path: Vec<usize> = reversed_path.into_iter().map(|idx| n - 1 - idx).collect();
    path.reverse();
    path
}

/// Indices kept, with `epsilon_km` as the tolerance.
pub fn chan_chin_indices(lats: &[f64], lngs: &[f64], epsilon_km: f64) -> Vec<usize> {
    let n = lats.len();
    if n <= 2 {
        return (0..n).collect();
    }

    let coords = project_local_planar_km(lats, lngs);
    let forward = forward_wedge_path(&coords, epsilon_km);
    let backward = backward_wedge_path(&coords, epsilon_km);

    // Edges only lead onwards: the output joins the kept points in order, so every segment of it
    // has to be one of these feasible edges.
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    for window in forward.windows(2).chain(backward.windows(2)) {
        adjacency[window[0]].push(window[1]);
    }

    // Breadth-first search for the fewest segments.
    let mut previous: Vec<Option<usize>> = vec![None; n];
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);

    while let Some(u) = queue.pop_front() {
        if u == n - 1 {
            break;
        }
        for &v in &adjacency[u] {
            if !visited[v] {
                visited[v] = true;
                previous[v] = Some(u);
                queue.push_back(v);
            }
        }
    }

    let mut path = vec![n - 1];
    let mut current = n - 1;
    while current != 0 {
        current = previous[current].expect("forward pass guarantees 0..n-1 connectivity");
        path.push(current);
    }
    path.reverse();
    path
}
