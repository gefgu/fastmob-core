//! Grouping a user's rows by key, and joining per-user results into columns.
//!
//! A hash table is fastest while it stays small: where keys repeat (snapped or check-in
//! coordinates) or the user has few rows. For a long user whose keys are mostly distinct (GPS
//! traces), sorting them is: a sort reads memory in order and runs on the thread pool; a large hash
//! table does neither. [`hashed_groups`] chooses from the number of rows and the first keys.

use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::hash::Hash;

use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};

/// Shorter slices are sorted and filled by the calling thread.
pub(crate) const PARALLEL_MIN_LEN: usize = 1 << 14;

/// Inputs shorter than this are hashed whatever their keys.
const SORT_MIN_LEN: usize = 1 << 15;

/// Keys of a longer input read before deciding whether to go on hashing.
const SAMPLE_LEN: usize = 1 << 12;

/// The most distinct keys a sample may hold and still be hashed. GPS traces hold more than this
/// (GeoLife's users almost all above 0.85 of the sample); places that are revisited far fewer.
const SAMPLE_MAX_DISTINCT: usize = SAMPLE_LEN * 3 / 4;

/// Groups `(key, value)` pairs in a hash table: each key with the number of its pairs and their
/// values folded by `merge`, in no particular order. `None` when the input has [`SORT_MIN_LEN`]
/// pairs or more (by its size hint) and more than three quarters of the first [`SAMPLE_LEN`] keys
/// are distinct: the caller should then sort instead.
pub(crate) fn hashed_groups<K: Hash + Eq, V>(
    mut pairs: impl Iterator<Item = (K, V)>,
    merge: impl Fn(&mut V, V),
) -> Option<FxHashMap<K, (u64, V)>> {
    let rows = pairs.size_hint().1.unwrap_or(usize::MAX);
    // Room for every key of a short input, which then needs no rehash.
    let capacity = rows.min(SORT_MIN_LEN);
    let mut groups: FxHashMap<K, (u64, V)> =
        FxHashMap::with_capacity_and_hasher(capacity, FxBuildHasher);
    let add = |groups: &mut FxHashMap<K, (u64, V)>, key, value| match groups.entry(key) {
        Entry::Occupied(mut group) => {
            let (count, merged) = group.get_mut();
            *count += 1;
            merge(merged, value);
        }
        Entry::Vacant(group) => {
            group.insert((1, value));
        }
    };

    if rows >= SORT_MIN_LEN {
        for (key, value) in pairs.by_ref().take(SAMPLE_LEN) {
            add(&mut groups, key, value);
        }
        if groups.len() > SAMPLE_MAX_DISTINCT {
            return None;
        }
    }
    // `for_each` rather than `for`: it compiles to a tighter loop over a chain of adapters.
    pairs.for_each(|(key, value)| add(&mut groups, key, value));
    Some(groups)
}

/// The bits of an `f64` as an `i64` that orders like [`f64::total_cmp`]. It is its own inverse.
pub(crate) fn total_order_bits(bits: i64) -> i64 {
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

/// A coordinate pair that is equal for the same bits and orders by latitude, then longitude.
pub(crate) fn coordinate_key(latitude: f64, longitude: f64) -> (i64, i64) {
    (
        total_order_bits(latitude.to_bits() as i64),
        total_order_bits(longitude.to_bits() as i64),
    )
}

/// The coordinates behind a [`coordinate_key`].
pub(crate) fn key_coordinates(key: (i64, i64)) -> (f64, f64) {
    let value = |ordered: i64| f64::from_bits(total_order_bits(ordered) as u64);
    (value(key.0), value(key.1))
}

pub(crate) fn sort<T: Ord + Send>(values: &mut [T]) {
    if values.len() < PARALLEL_MIN_LEN {
        values.sort_unstable();
    } else {
        values.par_sort_unstable();
    }
}

pub(crate) fn sort_by<T: Send>(values: &mut [T], compare: impl Fn(&T, &T) -> Ordering + Sync) {
    if values.len() < PARALLEL_MIN_LEN {
        values.sort_unstable_by(compare);
    } else {
        values.par_sort_unstable_by(compare);
    }
}

/// One column over all users: `value(user, position, item)` for each item of each user, in order.
pub(crate) fn column<T: Sync, U: Copy + Default + Send>(
    per_user: &[Vec<T>],
    value: impl Fn(usize, usize, &T) -> U + Sync,
) -> Vec<U> {
    let total: usize = per_user.iter().map(Vec::len).sum();
    if total < PARALLEL_MIN_LEN {
        let mut out = Vec::with_capacity(total);
        for (user, items) in per_user.iter().enumerate() {
            out.extend(
                items
                    .iter()
                    .enumerate()
                    .map(|(position, item)| value(user, position, item)),
            );
        }
        return out;
    }
    let mut out = vec![U::default(); total];
    let mut rest = out.as_mut_slice();
    let mut slots = Vec::with_capacity(per_user.len());
    for items in per_user {
        let (slot, tail) = rest.split_at_mut(items.len());
        slots.push(slot);
        rest = tail;
    }
    slots
        .into_par_iter()
        .zip(per_user)
        .enumerate()
        .for_each(|(user, (slot, items))| {
            let fill = |(position, (out, item)): (usize, (&mut U, &T))| {
                *out = value(user, position, item);
            };
            // Splitting a short user's items would cost more than filling them.
            if items.len() < PARALLEL_MIN_LEN {
                slot.iter_mut().zip(items).enumerate().for_each(fill);
            } else {
                slot.par_iter_mut()
                    .zip(items)
                    .enumerate()
                    .with_min_len(PARALLEL_MIN_LEN)
                    .for_each(fill);
            }
        });
    out
}

/// Each user's first and one-past-last position in a [`column`] of `per_user`.
pub(crate) fn column_bounds<T>(per_user: &[Vec<T>]) -> (Vec<usize>, Vec<usize>) {
    let mut end = 0;
    per_user
        .iter()
        .map(|items| {
            let start = end;
            end += items.len();
            (start, end)
        })
        .unzip()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_hashed_unless_a_long_input_hardly_repeats_them() {
        let merge = |first: &mut usize, later: usize| *first = (*first).min(later);
        let long = SORT_MIN_LEN * 2;
        let pairs = |len: usize, modulus: usize| (0..len).map(move |i| (i % modulus, i));

        let groups = hashed_groups(pairs(long, 3), merge).unwrap();
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[&1], ((long / 3) as u64, 1));
        // Half of the sample distinct is still worth hashing.
        assert!(hashed_groups(pairs(long, SAMPLE_LEN / 2), merge).is_some());
        assert!(hashed_groups(pairs(long, long), merge).is_none());
        // A short input is hashed whatever its keys.
        let short = SORT_MIN_LEN - 1;
        assert_eq!(
            hashed_groups(pairs(short, short), merge).unwrap().len(),
            short
        );
    }

    #[test]
    fn coordinate_keys_order_like_total_cmp_and_give_the_values_back() {
        let values = [-f64::INFINITY, -2.5, -0.0, 0.0, 1e-300, 2.5, f64::INFINITY];
        for &left in &values {
            for &right in &values {
                assert_eq!(
                    coordinate_key(left, 0.0).cmp(&coordinate_key(right, 0.0)),
                    left.total_cmp(&right)
                );
            }
            let (latitude, longitude) = key_coordinates(coordinate_key(left, -left));
            assert_eq!(
                (latitude.to_bits(), longitude.to_bits()),
                (left.to_bits(), (-left).to_bits())
            );
        }
    }

    #[test]
    fn a_long_column_holds_every_user_in_order() {
        let per_user = vec![
            (0..PARALLEL_MIN_LEN * 3).collect::<Vec<_>>(),
            vec![],
            vec![7, 8],
        ];
        let out = column(&per_user, |user, position, &item| {
            (user * 1_000_000 + position * 1000 + item) as u64
        });
        let expected: Vec<u64> = per_user
            .iter()
            .enumerate()
            .flat_map(|(user, items)| {
                items.iter().enumerate().map(move |(position, &item)| {
                    (user * 1_000_000 + position * 1000 + item) as u64
                })
            })
            .collect();
        assert_eq!(out, expected);
        let n = PARALLEL_MIN_LEN * 3;
        assert_eq!(column_bounds(&per_user), (vec![0, n, n], vec![n, n, n + 2]));
    }
}
