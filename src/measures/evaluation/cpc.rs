//! Common part of commuters (CPC) and related overlap scores between two sets of flows, from 0
//! (nothing in common) to 1 (identical).

use std::hash::Hash;

use rustc_hash::FxHashMap;

/// Width of the distance histogram bins of [`common_part_of_commuters_distance`].
const DISTANCE_BIN_KM: f64 = 2.0;

/// Total weight of each `(origin, destination)` edge.
pub type EdgeCounts<K> = FxHashMap<(K, K), f64>;

/// Sums the edge weights and returns them with their total.
///
/// Edges with a null end, self-loops and zero weights are ignored; a negative or non-finite
/// weight is an error.
pub fn sparse_edge_counts<K: Eq + Hash + Copy>(
    edges: impl IntoIterator<Item = (Option<K>, Option<K>, f64)>,
) -> Result<(EdgeCounts<K>, f64), String> {
    let mut counts: EdgeCounts<K> = EdgeCounts::default();
    let mut total = 0.0;
    for (origin, destination, weight) in edges {
        if !weight.is_finite() || weight < 0.0 {
            return Err("flow weights must be finite and non-negative".to_string());
        }
        let (Some(origin), Some(destination)) = (origin, destination) else {
            continue;
        };
        if origin == destination || weight == 0.0 {
            continue;
        }
        *counts.entry((origin, destination)).or_insert(0.0) += weight;
        total += weight;
    }
    Ok((counts, total))
}

/// CPC: twice the shared flow over the sum of both totals; 0 without flow.
pub fn common_part_of_commuters_from_counts<K: Eq + Hash>(
    counts_a: EdgeCounts<K>,
    total_a: f64,
    counts_b: EdgeCounts<K>,
    total_b: f64,
) -> f64 {
    let total = total_a + total_b;
    if total == 0.0 {
        return 0.0;
    }
    let (smaller, larger) = if counts_a.len() <= counts_b.len() {
        (&counts_a, &counts_b)
    } else {
        (&counts_b, &counts_a)
    };
    let common: f64 = smaller
        .iter()
        .map(|(edge, &weight)| weight.min(*larger.get(edge).unwrap_or(&0.0)))
        .sum();
    2.0 * common / total
}

/// Like CPC but ignoring weights: which edges exist in both.
pub fn common_part_of_links_from_counts<K: Eq + Hash>(
    counts_a: &EdgeCounts<K>,
    counts_b: &EdgeCounts<K>,
) -> f64 {
    let total = counts_a.len() + counts_b.len();
    if total == 0 {
        return 0.0;
    }
    let common = counts_a
        .keys()
        .filter(|edge| counts_b.contains_key(edge))
        .count();
    2.0 * common as f64 / total as f64
}

/// Overlap of the histograms of two sets of trip distances in km, in 2 km bins, relative to the
/// number of distances in `values_a`.
pub fn common_part_of_commuters_distance(values_a: &[f64], values_b: &[f64]) -> f64 {
    if values_a.is_empty() || values_b.is_empty() {
        return 0.0;
    }
    let max = values_a
        .iter()
        .chain(values_b)
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() || max <= 0.0 {
        return 0.0;
    }
    let bins = (max / DISTANCE_BIN_KM).ceil() as usize;
    let mut a = vec![0u64; bins];
    let mut b = vec![0u64; bins];
    for (values, counts) in [(values_a, &mut a), (values_b, &mut b)] {
        for &value in values {
            if value.is_finite() && value >= 0.0 {
                counts[((value / DISTANCE_BIN_KM).floor() as usize).min(bins - 1)] += 1;
            }
        }
    }
    let denominator = a.iter().sum::<u64>() as f64;
    if denominator == 0.0 {
        return 0.0;
    }
    a.iter().zip(b).map(|(&x, y)| x.min(y) as f64).sum::<f64>() / denominator
}

/// CPC of two weighted origin-destination edge lists (see [`sparse_edge_counts`]). Only the
/// edges present are stored, never a location-by-location matrix.
pub fn common_part_of_commuters<K: Eq + Hash + Copy>(
    edges_a: impl IntoIterator<Item = (Option<K>, Option<K>, f64)>,
    edges_b: impl IntoIterator<Item = (Option<K>, Option<K>, f64)>,
) -> Result<f64, String> {
    let (counts_a, total_a) = sparse_edge_counts(edges_a)?;
    let (counts_b, total_b) = sparse_edge_counts(edges_b)?;
    Ok(common_part_of_commuters_from_counts(
        counts_a, total_a, counts_b, total_b,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_only_shared_sparse_edges() {
        let value = common_part_of_commuters(
            [(Some(1), Some(2), 3.0), (Some(1), Some(2), 2.0)],
            [(Some(1), Some(2), 4.0), (Some(2), Some(3), 1.0)],
        )
        .unwrap();
        assert_eq!(value, 0.8);
    }

    #[test]
    fn ignores_nulls_self_loops_and_zero_weights() {
        let value = common_part_of_commuters(
            [
                (None, Some(2), 2.0),
                (Some(1), Some(1), 2.0),
                (Some(1), Some(2), 0.0),
            ],
            std::iter::empty(),
        )
        .unwrap();
        assert_eq!(value, 0.0);
    }

    #[test]
    fn works_with_u64_keys_directly() {
        // H3 cell ids are far above `u32::MAX`.
        let big = 1u64 << 40;
        let value = common_part_of_commuters(
            [(Some(big), Some(big + 1), 1.0)],
            [(Some(big), Some(big + 1), 1.0)],
        )
        .unwrap();
        assert_eq!(value, 1.0);
    }
}
