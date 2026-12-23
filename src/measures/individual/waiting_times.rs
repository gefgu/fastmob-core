//! Waiting times: the time between consecutive points of a user, in the unit of the input.
//!
//! Batch results are `(value_starts, value_ends, values)`: user `i` owns
//! `values[value_starts[i]..value_ends[i]]`. The `flat` variants return only `values`.

use crate::utils::timestamp::Timestamp;
use rayon::prelude::*;

use super::{fill_per_user, flatten_per_user};
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_ends, validate_indexed_ends};

type WaitingTimesResult = Result<(Vec<usize>, Vec<usize>, Vec<f64>), String>;

/// The rows of `indices` that are not null and have a finite timestamp.
fn timed_rows<T: Timestamp>(
    timestamps: &[T],
    valid_rows: Option<&[bool]>,
    indices: &[usize],
) -> Vec<usize> {
    indices
        .iter()
        .copied()
        .filter(|&idx| valid_rows.is_none_or(|v| v[idx]) && timestamps[idx].is_usable())
        .collect()
}

/// Waiting times within rows `start..end`.
pub fn waiting_times_for_range<T: Timestamp>(
    timestamps: &[T],
    start: usize,
    end: usize,
) -> Vec<f64> {
    (start + 1..end)
        .map(|idx| timestamps[idx].to_seconds() - timestamps[idx - 1].to_seconds())
        .collect()
}

/// Waiting times between the rows `indices[start..end]`.
pub fn waiting_times_for_indexed_range<T: Timestamp>(
    timestamps: &[T],
    indices: &[usize],
    start: usize,
    end: usize,
) -> Vec<f64> {
    (start + 1..end)
        .map(|pos| {
            timestamps[indices[pos]].to_seconds() - timestamps[indices[pos - 1]].to_seconds()
        })
        .collect()
}

/// Where each user's waiting times go in the flat output.
fn value_offsets_from_ends(ends: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut starts = Vec::with_capacity(ends.len());
    let mut value_ends = Vec::with_capacity(ends.len());
    let mut row_start = 0usize;
    let mut offset = 0usize;
    for &row_end in ends {
        starts.push(offset);
        offset += row_end.saturating_sub(row_start).saturating_sub(1);
        value_ends.push(offset);
        row_start = row_end;
    }
    (starts, value_ends)
}

/// Waiting times of every user given cumulative `ends`. Timestamps must be finite.
pub fn waiting_times_impl<T: Timestamp>(timestamps: &[T], ends: &[usize]) -> WaitingTimesResult {
    validate_ends(timestamps.len(), ends)?;

    let (value_starts, value_ends) = value_offsets_from_ends(ends);
    let values = fill_per_user(&value_ends, |i, chunk| {
        let rows = user_range(ends, i);
        for (out, idx) in chunk.iter_mut().zip(rows.start + 1..rows.end) {
            *out = timestamps[idx].to_seconds() - timestamps[idx - 1].to_seconds();
        }
    });

    Ok((value_starts, value_ends, values))
}

/// [`waiting_times_impl`] returning only the values.
pub fn waiting_times_flat_impl<T: Timestamp>(
    timestamps: &[T],
    ends: &[usize],
) -> Result<Vec<f64>, String> {
    validate_ends(timestamps.len(), ends)?;

    let total_len = value_offsets_from_ends(ends).1.last().copied().unwrap_or(0);
    let mut waits = Vec::with_capacity(total_len);
    let mut start = 0usize;
    for &end in ends {
        for idx in start + 1..end {
            waits.push(timestamps[idx].to_seconds() - timestamps[idx - 1].to_seconds());
        }
        start = end;
    }
    Ok(waits)
}

/// [`waiting_times_impl`] through `indices`, skipping null and non-finite rows.
pub fn waiting_times_indexed_impl<T: Timestamp>(
    timestamps: &[T],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> WaitingTimesResult {
    validate_indexed_ends(timestamps.len(), indices, ends)?;
    validate_mask(valid_rows, timestamps.len(), "timestamps")?;

    // With no row to skip, the output size is known and can be filled in place.
    if valid_rows.is_none() && indices.iter().all(|&idx| timestamps[idx].is_usable()) {
        let (value_starts, value_ends) = value_offsets_from_ends(ends);
        let values = fill_per_user(&value_ends, |i, chunk| {
            let rows = user_range(ends, i);
            for (out, pos) in chunk.iter_mut().zip(rows.start + 1..rows.end) {
                *out = timestamps[indices[pos]].to_seconds()
                    - timestamps[indices[pos - 1]].to_seconds();
            }
        });

        return Ok((value_starts, value_ends, values));
    }

    let grouped_values: Vec<Vec<f64>> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let valid = timed_rows(timestamps, valid_rows, &indices[user_range(ends, i)]);
            waiting_times_for_indexed_range(timestamps, &valid, 0, valid.len())
        })
        .collect();

    Ok(flatten_per_user(grouped_values))
}

/// [`waiting_times_indexed_impl`] returning only the values.
pub fn waiting_times_indexed_flat_impl<T: Timestamp>(
    timestamps: &[T],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_indexed_ends(timestamps.len(), indices, ends)?;
    validate_mask(valid_rows, timestamps.len(), "timestamps")?;

    let mut waits = Vec::new();
    for i in 0..ends.len() {
        let valid = timed_rows(timestamps, valid_rows, &indices[user_range(ends, i)]);
        for pos in 1..valid.len() {
            waits.push(
                timestamps[valid[pos]].to_seconds() - timestamps[valid[pos - 1]].to_seconds(),
            );
        }
    }
    Ok(waits)
}

/// [`waiting_times_impl`] taking owned vectors.
pub fn waiting_times_seconds(timestamps_s: Vec<f64>, ends: Vec<usize>) -> WaitingTimesResult {
    waiting_times_impl(&timestamps_s, &ends)
}
