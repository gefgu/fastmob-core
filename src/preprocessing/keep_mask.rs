//! Shared plumbing of the kernels that return one keep (`true`) or drop (`false`) flag per row.
//!
//! The kernel itself only sees one user's `(lats, lngs, times)` and fills that user's flags.

use rayon::prelude::*;

use crate::utils::helpers::{debug_assert_unique_indices, is_valid_point, par_for_each_range_mut};

/// Runs `flag_user` on every `(start, end)` range. Rows outside all ranges are kept.
///
/// # Panics
///
/// If two ranges overlap, or a range is reversed or lies outside the rows.
pub(super) fn keep_mask_for_ranges(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    ranges: &[(usize, usize)],
    flag_user: impl Fn(&[f64], &[f64], &[f64], &mut [bool]) + Sync,
) -> Vec<bool> {
    let mut mask = vec![true; latitudes.len()];
    par_for_each_range_mut(&mut mask, ranges, |start, end, keep| {
        flag_user(
            &latitudes[start..end],
            &longitudes[start..end],
            &timestamps_s[start..end],
            keep,
        )
    });
    mask
}

/// Like [`keep_mask_for_ranges`], for users whose rows are `sorted_indices[ends[u - 1]..ends[u]]`.
///
/// Null and non-finite rows are dropped without being shown to `flag_user`.
///
/// `sorted_indices` must list each row at most once: users are written from several threads, so
/// a repeated row is a data race. Only debug builds check this.
///
/// # Panics
///
/// If an index is not a row of `latitudes`.
pub(super) fn keep_mask_for_indexed(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    flag_user: impl Fn(&[f64], &[f64], &[f64], &mut [bool]) + Sync,
) -> Vec<bool> {
    let n = latitudes.len();
    debug_assert_unique_indices(n, sorted_indices);
    debug_assert_eq!(longitudes.len(), n);
    debug_assert_eq!(timestamps_s.len(), n);
    debug_assert!(valid_rows.is_none_or(|valid| valid.len() == n));

    let mut mask = vec![true; n];
    let mask_addr = mask.as_mut_ptr() as usize;
    // Buffers holding one user's usable rows, reused by each thread.
    let buffers = || {
        (
            Vec::<usize>::new(),
            Vec::<f64>::new(),
            Vec::<f64>::new(),
            Vec::<f64>::new(),
            Vec::<bool>::new(),
        )
    };
    (0..ends.len()).into_par_iter().for_each_init(
        buffers,
        |(rows, lats, lngs, times, keep), user| {
            let start = if user == 0 { 0 } else { ends[user - 1] };
            let end = ends[user];
            if start >= end {
                return;
            }
            let set_flag = |idx: usize, flag: bool| {
                // A row that `valid_rows` marks null is never read, so check the index here.
                assert!(idx < n, "row index {idx} is out of bounds for {n} rows");
                // SAFETY: `idx` is inside `mask` (checked above). No other thread writes this
                // slot, provided the caller lists each row once in `sorted_indices`; only debug
                // builds check that (`debug_assert_unique_indices`).
                unsafe { *(mask_addr as *mut bool).add(idx) = flag }
            };

            rows.clear();
            lats.clear();
            lngs.clear();
            times.clear();
            for &idx in &sorted_indices[start..end] {
                if is_valid_point(latitudes, longitudes, valid_rows, idx)
                    && timestamps_s[idx].is_finite()
                {
                    rows.push(idx);
                    lats.push(latitudes[idx]);
                    lngs.push(longitudes[idx]);
                    times.push(timestamps_s[idx]);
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
    mask
}

#[cfg(test)]
mod tests {
    use super::keep_mask_for_indexed;

    /// A null row is never read, so only the check before the write catches one past the end.
    /// Debug builds stop earlier, in `debug_assert_unique_indices`, with the same words.
    #[test]
    #[should_panic(expected = "out of bounds for 1 rows")]
    fn a_null_row_past_the_end_is_not_written() {
        let idx = 1 << 20;
        let valid = vec![false; idx + 1];
        keep_mask_for_indexed(
            &[0.0],
            &[0.0],
            &[0.0],
            &[idx],
            &[1],
            Some(&valid),
            |_, _, _, _| {},
        );
    }
}
