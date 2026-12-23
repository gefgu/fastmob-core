//! Temporal-uncorrelated entropy (Song et al., 2010): the Shannon entropy, in bits, of the
//! share of visits each location receives, ignoring the order of the visits.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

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
            let valid = rows
                .iter()
                .copied()
                .filter(|&idx| is_valid_point(latitudes, longitudes, valid_rows, idx));
            entropy_of_points(latitudes, longitudes, rows.len(), valid, normalize)
        })
        .collect())
}

/// [`uncorrelated_entropy_indexed_impl`] for rows grouped by user, with `ends` marking where each
/// user stops. Invalid points are skipped here too, so no earlier check is needed.
pub fn uncorrelated_entropy_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
    normalize: bool,
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            let row_count = rows.len();
            let valid = rows.filter(|&idx| is_valid_point(latitudes, longitudes, valid_rows, idx));
            entropy_of_points(latitudes, longitudes, row_count, valid, normalize)
        })
        .collect())
}

/// Entropy of the exact coordinate pairs at `rows`; 0 if there are none. `row_count` sizes the
/// hash map, whose iteration order the sum follows.
fn entropy_of_points(
    latitudes: &[f64],
    longitudes: &[f64],
    row_count: usize,
    rows: impl Iterator<Item = usize>,
    normalize: bool,
) -> f64 {
    let mut counts: FxHashMap<(u64, u64), u64> =
        FxHashMap::with_capacity_and_hasher(row_count, Default::default());
    for idx in rows {
        let key = (latitudes[idx].to_bits(), longitudes[idx].to_bits());
        *counts.entry(key).or_insert(0) += 1;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presorted_equals_indexed_bit_for_bit() {
        // Users with no point, one point, repeated locations and rows to skip.
        let lengths = [0, 1, 500, 3, 2000];
        let (mut lats, mut lngs, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        for length in lengths {
            for i in 0..length {
                lats.push(f64::from((i * i) % 37));
                lngs.push(f64::from(i % 5));
            }
            ends.push(lats.len());
        }
        lats[2] = f64::NAN;
        lngs[7] = f64::INFINITY;
        lats[501] = f64::NAN;
        let mut valid = vec![true; lats.len()];
        valid[9] = false;
        let indices: Vec<usize> = (0..lats.len()).collect();
        for normalize in [false, true] {
            for mask in [None, Some(valid.as_slice())] {
                let expected = uncorrelated_entropy_indexed_impl(
                    &lats, &lngs, &indices, &ends, normalize, mask,
                )
                .unwrap();
                let actual =
                    uncorrelated_entropy_presorted_impl(&lats, &lngs, &ends, normalize, mask)
                        .unwrap();
                let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&actual), bits(&expected));
            }
        }
    }

    #[test]
    fn presorted_checks_its_input() {
        assert!(uncorrelated_entropy_presorted_impl(&[1.0], &[], &[1], false, None).is_err());
        assert!(uncorrelated_entropy_presorted_impl(&[1.0], &[1.0], &[2], false, None).is_err());
        assert!(
            uncorrelated_entropy_presorted_impl(&[1.0], &[1.0], &[1], false, Some(&[])).is_err()
        );
    }
}
