//! "Where was each user at time t?" for one or more query timestamps.
//!
//! Unlike [`super::interpolate`], the number of rows is fixed: the output has one entry per
//! user per query time, grouped by user (`num_users * num_query_times` entries).

use crate::utils::timestamp::Timestamp;
use rayon::prelude::*;
use std::str::FromStr;

use super::{gather_valid_points, validate_times_len};
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

/// How to estimate a position between two recorded points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionQueryMethod {
    /// Straight line between the two surrounding points, weighted by time.
    Linear,
    /// The surrounding point closest in time (the earlier one on a tie).
    Nearest,
}

impl FromStr for PositionQueryMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "linear" => Ok(PositionQueryMethod::Linear),
            "nearest" => Ok(PositionQueryMethod::Nearest),
            other => Err(format!("unknown interpolate_at method: {other:?}")),
        }
    }
}

/// Positions of one user at each of `query_times`, as `(lats, lngs, valid)`.
///
/// The points must be in time order. A query before the first or after the last point gets
/// `NaN` coordinates and `valid = false`.
fn query_user_slice<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    query_times: &[f64],
    method: PositionQueryMethod,
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let n = lats.len();
    let mut out_lats = Vec::with_capacity(query_times.len());
    let mut out_lngs = Vec::with_capacity(query_times.len());
    let mut out_valid = Vec::with_capacity(query_times.len());

    for &q in query_times {
        if n == 0 || q < times[0].to_seconds() || q > times[n - 1].to_seconds() {
            out_lats.push(f64::NAN);
            out_lngs.push(f64::NAN);
            out_valid.push(false);
            continue;
        }

        let idx = times.partition_point(|&t| t.to_seconds() <= q);
        let (lat, lng) = if idx == 0 {
            (lats[0], lngs[0])
        } else if idx >= n {
            (lats[n - 1], lngs[n - 1])
        } else {
            let (t0, t1) = (times[idx - 1].to_seconds(), times[idx].to_seconds());
            match method {
                PositionQueryMethod::Nearest => {
                    if (q - t0).abs() <= (t1 - q).abs() {
                        (lats[idx - 1], lngs[idx - 1])
                    } else {
                        (lats[idx], lngs[idx])
                    }
                }
                PositionQueryMethod::Linear => {
                    if t1 > t0 {
                        let frac = (q - t0) / (t1 - t0);
                        (
                            lats[idx - 1] + (lats[idx] - lats[idx - 1]) * frac,
                            lngs[idx - 1] + (lngs[idx] - lngs[idx - 1]) * frac,
                        )
                    } else {
                        (lats[idx - 1], lngs[idx - 1])
                    }
                }
            }
        };
        out_lats.push(lat);
        out_lngs.push(lng);
        out_valid.push(true);
    }

    (out_lats, out_lngs, out_valid)
}

fn flatten_per_user(
    per_user: Vec<(Vec<f64>, Vec<f64>, Vec<bool>)>,
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let total: usize = per_user.iter().map(|(l, _, _)| l.len()).sum();
    let mut out_lats = Vec::with_capacity(total);
    let mut out_lngs = Vec::with_capacity(total);
    let mut out_valid = Vec::with_capacity(total);
    for (lats, lngs, valid) in per_user {
        out_lats.extend(lats);
        out_lngs.extend(lngs);
        out_valid.extend(valid);
    }
    (out_lats, out_lngs, out_valid)
}

type PositionQueryResult = Result<(Vec<f64>, Vec<f64>, Vec<bool>), String>;

/// Position queries for every user, reading rows through `sorted_indices` / `ends`.
///
/// Rows that are null or non-finite are skipped. Returns `(lats, lngs, valid)` grouped by user.
pub fn interpolate_at_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    query_times_s: &[f64],
    method: PositionQueryMethod,
) -> PositionQueryResult {
    validate_indexed_coord_ends(latitudes, longitudes, sorted_indices, ends)?;
    validate_times_len(latitudes, timestamps)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    let per_user: Vec<(Vec<f64>, Vec<f64>, Vec<bool>)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let points = gather_valid_points(
                latitudes,
                longitudes,
                timestamps,
                &sorted_indices[user_range(ends, i)],
                valid_rows,
            );
            query_user_slice(
                &points.lats,
                &points.lngs,
                &points.times,
                query_times_s,
                method,
            )
        })
        .collect();

    Ok(flatten_per_user(per_user))
}

/// [`interpolate_at_indexed_impl`] for rows already grouped by user and sorted by time.
///
/// No null handling: the columns must be clean.
pub fn interpolate_at_presorted_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ends: &[usize],
    query_times_s: &[f64],
    method: PositionQueryMethod,
) -> PositionQueryResult {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_times_len(latitudes, timestamps)?;

    let per_user: Vec<(Vec<f64>, Vec<f64>, Vec<bool>)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            query_user_slice(
                &latitudes[rows.clone()],
                &longitudes[rows.clone()],
                &timestamps[rows],
                query_times_s,
                method,
            )
        })
        .collect();

    Ok(flatten_per_user(per_user))
}
