//! Input validation, per-user range bookkeeping and other small shared helpers.
//!
//! Most kernels process several users in one call. Rows are described in one of two ways:
//!
//! - **ranges**: `(start, end)` half-open row ranges, one per user;
//! - **ends**: cumulative end offsets, so user `i` owns `ends[i - 1]..ends[i]`.
//!
//! "Indexed" variants apply those offsets to an index array that lists row numbers, which lets
//! the data columns stay in their original order.

use std::ops::Range;

use rayon::prelude::*;

/// Checks that both coordinate columns have the same length and every range lies inside them.
pub fn validate_coord_ranges(
    latitudes: &[f64],
    longitudes: &[f64],
    ranges: &[(usize, usize)],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }

    let n = latitudes.len();
    for &(start, end) in ranges {
        if start > end {
            return Err("range start must be less than or equal to range end".to_string());
        }
        if end > n {
            return Err("range end must be within coordinate array bounds".to_string());
        }
    }

    Ok(())
}

/// Checks that every `(start, end)` range is ordered and lies within `n` rows.
pub fn validate_ranges(n: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
    for &(start, end) in ranges {
        if start > end {
            return Err("range start must be less than or equal to range end".to_string());
        }
        if end > n {
            return Err("range end must be within array bounds".to_string());
        }
    }
    Ok(())
}

/// Checks that `ends` never decreases and never exceeds `n` rows.
pub fn validate_ends(n: usize, ends: &[usize]) -> Result<(), String> {
    let mut previous = 0usize;
    for &end in ends {
        if end < previous {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        if end > n {
            return Err("range end must be within array bounds".to_string());
        }
        previous = end;
    }
    Ok(())
}

/// [`validate_ends`] plus a check that both coordinate columns have the same length.
pub fn validate_coord_ends(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_ends(latitudes.len(), ends)
}

/// Checks `ends` against the length of `indices`, and every index against `value_len`.
pub fn validate_indexed_ends(
    value_len: usize,
    indices: &[usize],
    ends: &[usize],
) -> Result<(), String> {
    let n_indices = indices.len();
    let mut previous = 0usize;
    for &end in ends {
        if end < previous {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        if end > n_indices {
            return Err("range end must be within index array bounds".to_string());
        }
        previous = end;
    }

    for &idx in indices {
        if idx >= value_len {
            return Err("index must be within coordinate array bounds".to_string());
        }
    }

    Ok(())
}

/// [`validate_indexed_ends`] plus a check that both coordinate columns have the same length.
pub fn validate_indexed_coord_ends(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_indexed_ends(latitudes.len(), indices, ends)
}

/// [`validate_indexed_ends`] for `u64` indices and offsets.
pub fn validate_indexed_ends_u64(
    value_len: usize,
    indices: &[u64],
    ends: &[u64],
) -> Result<(), String> {
    let n_indices = u64::try_from(indices.len())
        .map_err(|_| "index array exceeds the UInt64 limit".to_string())?;
    let value_len = u64::try_from(value_len)
        .map_err(|_| "value array exceeds the UInt64 index limit".to_string())?;
    let mut previous = 0u64;
    for &end in ends {
        if end < previous {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        if end > n_indices {
            return Err("range end must be within index array bounds".to_string());
        }
        previous = end;
    }
    if indices.iter().any(|&idx| idx >= value_len) {
        return Err("index must be within coordinate array bounds".to_string());
    }
    Ok(())
}

/// [`validate_indexed_coord_ends`] for `u64` indices and offsets.
pub fn validate_indexed_coord_ends_u64(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[u64],
    ends: &[u64],
) -> Result<(), String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }
    validate_indexed_ends_u64(latitudes.len(), indices, ends)
}

/// Turns cumulative `ends` into `(start, end)` ranges; errors if `ends` decreases.
pub fn ranges_from_ends(ends: &[usize]) -> Result<Vec<(usize, usize)>, String> {
    let mut ranges = Vec::with_capacity(ends.len());
    let mut start = 0usize;
    for &end in ends {
        if end < start {
            return Err("range ends must be monotonically non-decreasing".to_string());
        }
        ranges.push((start, end));
        start = end;
    }
    Ok(ranges)
}

/// Row indices grouped by user, and the `(start, end)` range of each user inside them.
pub type UserIndexRanges = (Vec<u64>, Vec<(u64, u64)>);

/// Converts [`UserIndexRanges`] into the `(indices, ends)` form.
pub fn split_user_index_ranges((indices, ranges): UserIndexRanges) -> (Vec<u64>, Vec<u64>) {
    (indices, ranges.into_iter().map(|(_, end)| end).collect())
}

/// Groups row indices by user code (a counting sort), keeping the input order within a user.
///
/// `codes[row]` is the user of `row` and must be below `num_groups`. Codes that never occur get
/// no range, so the returned ranges cover only the users that are present, in code order.
pub fn user_indices_for_u32_codes(
    codes: &[u32],
    num_groups: usize,
) -> Result<UserIndexRanges, String> {
    if codes.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if num_groups == 0 {
        return Err(
            "num_groups must be greater than zero when uid codes are not empty".to_string(),
        );
    }

    // 1. Count the rows of each code.
    let mut offsets = vec![0usize; num_groups];
    for &code in codes {
        let group_id =
            usize::try_from(code).map_err(|_| "uid code must fit into usize".to_string())?;
        let count = offsets
            .get_mut(group_id)
            .ok_or_else(|| "uid code must be less than num_groups".to_string())?;
        *count += 1;
    }

    // 2. Turn the counts into each user's start offset.
    let mut ranges = Vec::with_capacity(num_groups);
    let mut current_offset = 0usize;
    for count in offsets.iter_mut() {
        if *count == 0 {
            continue;
        }
        let start = current_offset;
        let end = current_offset + *count;
        ranges.push((start as u64, end as u64));
        *count = start;
        current_offset = end;
    }

    // 3. Place every row in its user's next free slot.
    let mut indices = vec![0u64; codes.len()];
    for (row_idx, &code) in codes.iter().enumerate() {
        let group_id = code as usize;
        let pos = offsets[group_id];
        indices[pos] = row_idx as u64;
        offsets[group_id] += 1;
    }

    Ok((indices, ranges))
}

/// Median of `v`, reordering it (quickselect, O(n) on average). Returns NaN for an empty slice.
pub fn median_slice_in_place(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n.is_multiple_of(2) {
        let left_max = v[..mid].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (left_max + v[mid]) / 2.0
    } else {
        v[mid]
    }
}

/// `true` if the slice holds no NaN and no infinity.
///
/// The "presorted" kernels sum coordinates without testing each row, so one NaN would silently
/// spoil a whole user's result. Callers must check this before choosing a presorted kernel; the
/// "indexed" kernels skip invalid rows themselves.
///
/// The inner loop is branch-free so it vectorizes, and the work is chunked so a failing column
/// is not read to the end.
pub fn all_finite(values: &[f64]) -> bool {
    const CHUNK: usize = 1 << 13;
    values.par_chunks(CHUNK).all(finite)
}

/// [`all_finite`] on the calling thread, for a kernel that already works one user at a time.
pub(crate) fn finite(values: &[f64]) -> bool {
    values.iter().fold(true, |ok, v| ok & v.is_finite())
}

/// Rows of user `i` for cumulative `ends` (`usize` or `u64` offsets).
pub(crate) fn user_range<T: Copy + Default>(ends: &[T], i: usize) -> Range<T> {
    let start = if i == 0 { T::default() } else { ends[i - 1] };
    start..ends[i]
}

/// Checks that a validity mask, if given, has one entry for each of the `rows` rows. `column`
/// names the data it must match, for the error message.
pub(crate) fn validate_mask(
    valid_rows: Option<&[bool]>,
    rows: usize,
    column: &str,
) -> Result<(), String> {
    if valid_rows.is_some_and(|valid| valid.len() != rows) {
        return Err(format!("valid_rows and {column} must have the same length"));
    }
    Ok(())
}

/// [`validate_mask`] against the coordinate columns, for kernels that do not return a `Result`.
pub(crate) fn assert_mask_len(valid_rows: Option<&[bool]>, rows: usize) {
    if let Err(message) = validate_mask(valid_rows, rows, "coordinates") {
        panic!("{message}");
    }
}

/// `true` if row `idx` is not null and has finite coordinates.
pub(crate) fn is_valid_point(
    latitudes: &[f64],
    longitudes: &[f64],
    valid_rows: Option<&[bool]>,
    idx: usize,
) -> bool {
    valid_rows.is_none_or(|valid| valid[idx])
        && latitudes[idx].is_finite()
        && longitudes[idx].is_finite()
}

/// Runs `f(start, end, &mut out[start..end])` for every range, in parallel.
///
/// The ranges need not be sorted or cover `out`.
///
/// # Panics
///
/// Before any call to `f`, if two ranges overlap, or a range is reversed or ends past `out`.
pub(crate) fn par_for_each_range_mut<T: Send>(
    out: &mut [T],
    ranges: &[(usize, usize)],
    f: impl Fn(usize, usize, &mut [T]) + Sync,
) {
    assert_disjoint_ranges(out.len(), ranges);
    let out_addr = out.as_mut_ptr() as usize;
    ranges.par_iter().for_each(|&(start, end)| {
        // SAFETY: the ranges lie inside `out` and do not overlap (`assert_disjoint_ranges`
        // above), so every call gets its own sub-slice. `out` stays mutably borrowed until all
        // calls finish.
        let part =
            unsafe { std::slice::from_raw_parts_mut((out_addr as *mut T).add(start), end - start) };
        f(start, end, part);
    });
}

/// Debug-build check for kernels that write one result per row index from several threads: every
/// index must be in bounds and appear at most once, or the value of a row listed twice would depend
/// on which thread wrote last.
pub fn debug_assert_unique_indices(n: usize, indices: &[usize]) {
    if cfg!(debug_assertions) {
        let mut seen = vec![false; n];
        for &idx in indices {
            assert!(idx < n, "row index {idx} is out of bounds for {n} rows");
            assert!(
                !seen[idx],
                "row index {idx} appears more than once; per-user writes would overlap"
            );
            seen[idx] = true;
        }
    }
}

/// Panics unless every range lies inside `0..n` and no two ranges share a row. Empty ranges
/// hold no row, so they may be anywhere.
fn assert_disjoint_ranges(n: usize, ranges: &[(usize, usize)]) {
    for &(start, end) in ranges {
        assert!(
            start <= end && end <= n,
            "range ({start}, {end}) is invalid for {n} rows"
        );
    }
    // Ranges already in row order, the usual case, need no sorting.
    if ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0) {
        return;
    }
    let mut sorted: Vec<(usize, usize)> = ranges
        .iter()
        .copied()
        .filter(|&(start, end)| start < end)
        .collect();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        let (start, end) = pair[1];
        assert!(
            start >= pair[0].1,
            "range ({start}, {end}) overlaps a previous range"
        );
    }
}

/// Debug-build check that per-user ranges are in bounds and do not overlap.
pub fn debug_assert_disjoint_ranges(n: usize, ranges: &[(usize, usize)]) {
    if cfg!(debug_assertions) {
        assert_disjoint_ranges(n, ranges);
    }
}

#[cfg(test)]
mod tests {
    use super::{all_finite, par_for_each_range_mut};

    /// Writes each range's start into its rows.
    fn fill(len: usize, ranges: &[(usize, usize)]) -> Vec<usize> {
        let mut out = vec![usize::MAX; len];
        par_for_each_range_mut(&mut out, ranges, |start, _, part| part.fill(start));
        out
    }

    #[test]
    fn disjoint_ranges_may_be_unsorted_leave_gaps_or_be_empty() {
        let out = fill(8, &[(5, 7), (0, 3), (1, 1), (7, 7)]);
        let no = usize::MAX;
        assert_eq!(out, [0, 0, 0, no, no, 5, 5, no]);
    }

    #[test]
    #[should_panic(expected = "overlaps a previous range")]
    fn overlapping_ranges_are_rejected() {
        fill(8, &[(0, 4), (3, 8)]);
    }

    #[test]
    #[should_panic(expected = "overlaps a previous range")]
    fn unsorted_overlapping_ranges_are_rejected() {
        fill(8, &[(4, 8), (0, 2), (1, 3)]);
    }

    #[test]
    #[should_panic(expected = "is invalid for 8 rows")]
    fn a_reversed_range_is_rejected() {
        fill(8, &[(0, 4), (6, 2), (3, 5)]);
    }

    #[test]
    #[should_panic(expected = "is invalid for 8 rows")]
    fn a_range_past_the_end_is_rejected() {
        fill(8, &[(0, 9)]);
    }

    #[test]
    fn all_finite_accepts_only_real_numbers() {
        assert!(all_finite(&[]));
        assert!(all_finite(&[0.0, -1.5, 1e300]));
        assert!(!all_finite(&[0.0, f64::NAN]));
        assert!(!all_finite(&[f64::INFINITY]));
        assert!(!all_finite(&[f64::NEG_INFINITY, 1.0]));
    }

    #[test]
    fn all_finite_finds_a_late_value_across_chunks() {
        let mut values = vec![1.0f64; 200_000];
        assert!(all_finite(&values));
        let last = values.len() - 1;
        values[last] = f64::NAN;
        assert!(!all_finite(&values));
    }
}
