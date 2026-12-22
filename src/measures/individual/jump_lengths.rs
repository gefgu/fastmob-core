//! Jump lengths: the distances between consecutive points of a user.
//!
//! Batch results are `(value_starts, value_ends, values)`: user `i` owns
//! `values[value_starts[i]..value_ends[i]]`.

use rayon::prelude::*;
use std::time::Instant;

use super::{fill_per_user, flatten_per_user};
use crate::utils::haversine::{adjacent_haversine_distances_into_km, haversine_km};
use crate::utils::helpers::{is_valid_point, user_range};
use crate::utils::{ranges_from_ends, validate_coord_ranges, validate_indexed_coord_ends_u64};

type JumpLengthsPresortedResult = Result<(Vec<usize>, Vec<usize>, Vec<f64>), String>;

/// Writes the jump lengths in km of rows `start..end` into `out`, one fewer than the rows.
pub fn write_jump_lengths_presorted_range(
    latitudes: &[f64],
    longitudes: &[f64],
    start: usize,
    end: usize,
    out: &mut [f64],
) {
    if end - start < 2 {
        return;
    }

    adjacent_haversine_distances_into_km(latitudes, longitudes, start, end, out);
}

/// Jump lengths in km of the rows `indices[start..end]`, skipping invalid points.
///
/// # Panics
///
/// If the range or a row index is out of bounds.
pub fn jump_lengths_for_indexed_range(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[u64],
    start: u64,
    end: u64,
    valid_rows: Option<&[bool]>,
) -> Vec<f64> {
    let start = usize::try_from(start).expect("jump range start must fit usize");
    let end = usize::try_from(end).expect("jump range end must fit usize");
    let mut valid = Vec::with_capacity(end.saturating_sub(start));
    for &idx in &indices[start..end] {
        let row = usize::try_from(idx).expect("row index must fit usize");
        if is_valid_point(latitudes, longitudes, valid_rows, row) {
            valid.push((latitudes[row], longitudes[row]));
        }
    }

    if valid.len() < 2 {
        return Vec::new();
    }

    valid
        .windows(2)
        .map(|pair| haversine_km(pair[0].0, pair[0].1, pair[1].0, pair[1].1))
        .collect()
}

/// Where each range's jumps go in the flat output.
fn jump_offsets_for_ranges(ranges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    let mut starts = Vec::with_capacity(ranges.len());
    let mut ends = Vec::with_capacity(ranges.len());
    let mut offset = 0usize;
    for &(start, end) in ranges {
        starts.push(offset);
        offset += end.saturating_sub(start).saturating_sub(1);
        ends.push(offset);
    }
    (starts, ends)
}

/// Jump lengths of every user given cumulative `ends`. Coordinates must be finite.
pub fn jump_lengths_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> JumpLengthsPresortedResult {
    let ranges = ranges_from_ends(ends)?;
    validate_coord_ranges(latitudes, longitudes, &ranges)?;
    let (value_starts, value_ends) = jump_offsets_for_ranges(&ranges);
    let values = fill_per_user(&value_ends, |i, chunk| {
        let (start, end) = ranges[i];
        write_jump_lengths_presorted_range(latitudes, longitudes, start, end, chunk);
    });
    Ok((value_starts, value_ends, values))
}

/// [`jump_lengths_presorted_impl`] through `indices`, skipping invalid points.
///
/// Set `FASTMOB_PROFILE_JUMP_LENGTHS` to print stage timings.
pub fn jump_lengths_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[u64],
    ends: &[u64],
    valid_rows: Option<&[bool]>,
) -> JumpLengthsPresortedResult {
    let profile = std::env::var_os("FASTMOB_PROFILE_JUMP_LENGTHS").is_some();
    let total_started = Instant::now();
    let validation_started = Instant::now();
    validate_indexed_coord_ends_u64(latitudes, longitudes, indices, ends)?;
    if let Some(valid_rows) = valid_rows
        && valid_rows.len() != latitudes.len()
    {
        return Err("valid_rows and coordinates must have the same length".to_string());
    }
    if profile {
        eprintln!(
            "[jump_lengths::rust] validation: {:.6}s",
            validation_started.elapsed().as_secs_f64()
        );
    }

    let kernel_started = Instant::now();
    let grouped_values: Vec<Vec<f64>> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            jump_lengths_for_indexed_range(
                latitudes, longitudes, indices, rows.start, rows.end, valid_rows,
            )
        })
        .collect();
    if profile {
        eprintln!(
            "[jump_lengths::rust] indexed kernel and per-user result allocation: {:.6}s",
            kernel_started.elapsed().as_secs_f64()
        );
    }

    let flatten_started = Instant::now();
    let flattened = flatten_per_user(grouped_values);

    if profile {
        eprintln!(
            "[jump_lengths::rust] flattening: {:.6}s; total: {:.6}s",
            flatten_started.elapsed().as_secs_f64(),
            total_started.elapsed().as_secs_f64()
        );
    }
    Ok(flattened)
}

/// Jump lengths in km of a single trajectory. Coordinates must be finite.
pub fn jump_lengths_km(latitudes: Vec<f64>, longitudes: Vec<f64>) -> Result<Vec<f64>, String> {
    if latitudes.len() != longitudes.len() {
        return Err("latitudes and longitudes must have the same length".to_string());
    }

    if latitudes.is_empty() {
        return Ok(Vec::new());
    }

    let coords: Vec<(f64, f64)> = latitudes.into_iter().zip(longitudes).collect();

    let lengths: Vec<f64> = (0..coords.len().saturating_sub(1))
        .into_par_iter()
        .map(|idx| {
            let (lat1, lon1) = coords[idx];
            let (lat2, lon2) = coords[idx + 1];
            haversine_km(lat1, lon1, lat2, lon2)
        })
        .collect();

    Ok(lengths)
}
