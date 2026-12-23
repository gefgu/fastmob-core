//! Shared plumbing of the kernels that return one keep (`true`) or drop (`false`) flag per row.
//!
//! The kernel itself only sees one user's `(lats, lngs, times)` and fills that user's flags.

use crate::utils::timestamp::Timestamp;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::utils::helpers::{
    assert_mask_len, debug_assert_unique_indices, is_valid_point, par_for_each_range_mut,
    user_range,
};

/// Runs `flag_user` on every `(start, end)` range. Rows outside all ranges are kept.
///
/// # Panics
///
/// If two ranges overlap, or a range is reversed or lies outside the rows.
pub(super) fn keep_mask_for_ranges<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ranges: &[(usize, usize)],
    flag_user: impl Fn(&[f64], &[f64], &[T], &mut [bool]) + Sync,
) -> Vec<bool> {
    let mut mask = vec![true; latitudes.len()];
    par_for_each_range_mut(&mut mask, ranges, |start, end, keep| {
        flag_user(
            &latitudes[start..end],
            &longitudes[start..end],
            &timestamps[start..end],
            keep,
        )
    });
    mask
}

/// Like [`keep_mask_for_ranges`], for users whose rows are `sorted_indices[ends[u - 1]..ends[u]]`.
///
/// Null and non-finite rows are dropped without being shown to `flag_user`.
///
/// `sorted_indices` should list each row at most once. A row listed for two users gets the flag
/// of whichever thread writes last, so its value is unspecified; debug builds panic instead.
///
/// # Panics
///
/// If an index is not a row of `latitudes`, or `valid_rows` does not have one entry per row.
pub(super) fn keep_mask_for_indexed<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    flag_user: impl Fn(&[f64], &[f64], &[T], &mut [bool]) + Sync,
) -> Vec<bool> {
    let n = latitudes.len();
    debug_assert_unique_indices(n, sorted_indices);
    debug_assert_eq!(longitudes.len(), n);
    debug_assert_eq!(timestamps.len(), n);
    assert_mask_len(valid_rows, n);

    // Atomics let threads write to scattered rows without `unsafe`, even if the caller repeats
    // an index. A relaxed store costs the same as a plain one.
    let mask: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(true)).collect();
    // Buffers holding one user's usable rows, reused by each thread.
    let buffers = || {
        (
            Vec::<usize>::new(),
            Vec::<f64>::new(),
            Vec::<f64>::new(),
            Vec::<T>::new(),
            Vec::<bool>::new(),
        )
    };
    (0..ends.len()).into_par_iter().for_each_init(
        buffers,
        |(rows, lats, lngs, times, keep), user| {
            let range = user_range(ends, user);
            if range.is_empty() {
                return;
            }
            let set_flag = |idx: usize, flag: bool| mask[idx].store(flag, Ordering::Relaxed);

            rows.clear();
            lats.clear();
            lngs.clear();
            times.clear();
            for &idx in &sorted_indices[range] {
                if is_valid_point(latitudes, longitudes, valid_rows, idx)
                    && timestamps[idx].is_usable()
                {
                    rows.push(idx);
                    lats.push(latitudes[idx]);
                    lngs.push(longitudes[idx]);
                    times.push(timestamps[idx]);
                } else {
                    set_flag(idx, false);
                }
            }

            keep.clear();
            keep.resize(rows.len(), true);
            flag_user(lats, lngs, times, keep);
            for (&idx, &flag) in rows.iter().zip(keep.iter()) {
                set_flag(idx, flag);
            }
        },
    );
    mask.into_iter().map(AtomicBool::into_inner).collect()
}

#[cfg(test)]
mod tests {
    use super::keep_mask_for_indexed;

    /// Flags every usable row `false`, so a written flag differs from the initial one.
    fn drop_all(rows: &[usize], ends: &[usize], valid: Option<&[bool]>) -> Vec<bool> {
        let zeros = [0.0; 4];
        keep_mask_for_indexed(
            &zeros,
            &zeros,
            &zeros,
            rows,
            ends,
            valid,
            |_, _, _, keep| keep.fill(false),
        )
    }

    /// A null row is flagged without its coordinates being read.
    #[test]
    #[should_panic(expected = "out of bounds")]
    fn an_index_past_the_end_is_not_written() {
        drop_all(&[1 << 20], &[1], None);
    }

    #[test]
    #[should_panic(expected = "valid_rows and coordinates must have the same length")]
    fn a_mask_longer_than_the_rows_is_rejected() {
        drop_all(&[0], &[1], Some(&[true; 5]));
    }

    #[test]
    #[should_panic(expected = "valid_rows and coordinates must have the same length")]
    fn a_mask_shorter_than_the_rows_is_rejected() {
        drop_all(&[0], &[1], Some(&[true; 3]));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "appears more than once")]
    fn debug_builds_reject_a_repeated_index() {
        drop_all(&[0, 0], &[1, 2], None);
    }

    /// Release builds do not check, so two users write the same row: allowed, and harmless.
    #[test]
    #[cfg(not(debug_assertions))]
    fn a_repeated_index_is_not_undefined_behaviour() {
        let rows: Vec<usize> = (0..4000).map(|i| i % 4).collect();
        let ends: Vec<usize> = (1..=1000).map(|u| u * 4).collect();
        assert_eq!(drop_all(&rows, &ends, None), [false; 4]);
    }
}
