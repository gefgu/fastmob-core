//! Temporal-uncorrelated entropy (Song et al., 2010): the Shannon entropy, in bits, of the
//! share of visits each location receives, ignoring the order of the visits.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::validate_indexed_coord_ends;

/// Entropy of each user. With `normalize`, divided by `log2` of the number of locations.
pub fn uncorrelated_entropy_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    normalize: bool,
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = &indices[user_range(ends, i)];
            let mut counts: FxHashMap<(u64, u64), u64> =
                FxHashMap::with_capacity_and_hasher(rows.len(), Default::default());
            for &idx in rows {
                if is_valid_point(latitudes, longitudes, valid_rows, idx) {
                    let key = (latitudes[idx].to_bits(), longitudes[idx].to_bits());
                    *counts.entry(key).or_insert(0) += 1;
                }
            }
            if counts.is_empty() {
                return 0.0;
            }
            let total: f64 = counts.values().sum::<u64>() as f64;
            let entropy = counts.values().fold(0.0f64, |acc, &c| {
                let p = c as f64 / total;
                acc - p * p.log2()
            });
            if normalize {
                let n_unique = counts.len();
                if n_unique > 1 {
                    entropy / (n_unique as f64).log2()
                } else {
                    0.0
                }
            } else {
                entropy
            }
        })
        .collect())
}
