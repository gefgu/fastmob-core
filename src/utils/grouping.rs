//! Grouping a user's rows by sorting them, and joining per-user results into columns.
//!
//! A sort reads memory in order and, for one long user, runs on the thread pool; a hash table of
//! mostly distinct coordinates does neither.

use std::cmp::Ordering;

use rayon::prelude::*;

/// Shorter slices are sorted and filled by the calling thread.
pub(crate) const PARALLEL_MIN_LEN: usize = 1 << 14;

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
    let total = per_user.iter().map(Vec::len).sum();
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
            slot.par_iter_mut()
                .zip(items)
                .enumerate()
                .with_min_len(PARALLEL_MIN_LEN)
                .for_each(|(position, (out, item))| *out = value(user, position, item));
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
