//! Trajectory simplification: keep fewer points while staying close to the original path.
//!
//! Each algorithm returns the positions it keeps within one user's points; the entry points turn
//! those into one keep flag per input row. The first and last point are always kept.

pub mod chan_chin;
pub mod corridor;
pub mod distance_time_threshold;
pub mod douglas_peucker;
pub mod imai_iri;
pub mod top_down_time_ratio;

use std::str::FromStr;

use super::keep_mask::{keep_mask_for_indexed, keep_mask_for_ranges};

/// The simplification algorithm; see the module of each for details.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimplifyMethod {
    DouglasPeucker,
    TopDownTimeRatio,
    MinDistance,
    MinTimeDelta,
    MaxDistance,
    ChanChin,
    ImaiIri,
}

impl FromStr for SimplifyMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "douglas_peucker" => Ok(SimplifyMethod::DouglasPeucker),
            "top_down_time_ratio" => Ok(SimplifyMethod::TopDownTimeRatio),
            "min_distance" => Ok(SimplifyMethod::MinDistance),
            "min_time_delta" => Ok(SimplifyMethod::MinTimeDelta),
            "max_distance" => Ok(SimplifyMethod::MaxDistance),
            "chan_chin" => Ok(SimplifyMethod::ChanChin),
            "imai_iri" => Ok(SimplifyMethod::ImaiIri),
            other => Err(format!("unknown simplify method: {other:?}")),
        }
    }
}

/// The method and its parameters. Only those the method uses matter.
#[derive(Clone, Copy)]
pub struct SimplifyConfig {
    pub method: SimplifyMethod,
    /// Distance tolerance, used by `DouglasPeucker`, `TopDownTimeRatio`, `MaxDistance`,
    /// `ChanChin` and `ImaiIri`.
    pub epsilon_km: f64,
    /// Smallest distance between kept points, used by `MinDistance`.
    pub min_distance_km: f64,
    /// Smallest time between kept points, used by `MinTimeDelta`.
    pub min_time_delta_s: f64,
}

impl SimplifyConfig {
    pub fn new(
        method: SimplifyMethod,
        epsilon_km: f64,
        min_distance_km: f64,
        min_time_delta_s: f64,
    ) -> Self {
        SimplifyConfig {
            method,
            epsilon_km,
            min_distance_km,
            min_time_delta_s,
        }
    }
}

/// Keep flags of one user's points.
fn simplify_user_slice(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    config: &SimplifyConfig,
) -> Vec<bool> {
    let n = lats.len();
    if n <= 2 {
        return vec![true; n];
    }

    let kept_indices: Vec<usize> = match config.method {
        SimplifyMethod::DouglasPeucker => {
            douglas_peucker::douglas_peucker_indices(lats, lngs, config.epsilon_km)
        }
        SimplifyMethod::TopDownTimeRatio => {
            top_down_time_ratio::top_down_time_ratio_indices(lats, lngs, times, config.epsilon_km)
        }
        SimplifyMethod::MinDistance => {
            distance_time_threshold::min_distance_indices(lats, lngs, config.min_distance_km)
        }
        SimplifyMethod::MinTimeDelta => {
            distance_time_threshold::min_time_delta_indices(times, config.min_time_delta_s)
        }
        SimplifyMethod::MaxDistance => {
            distance_time_threshold::max_distance_indices(lats, lngs, config.epsilon_km)
        }
        SimplifyMethod::ChanChin => chan_chin::chan_chin_indices(lats, lngs, config.epsilon_km),
        SimplifyMethod::ImaiIri => imai_iri::imai_iri_indices(lats, lngs, config.epsilon_km),
    };

    let mut keep = vec![false; n];
    for idx in kept_indices {
        keep[idx] = true;
    }
    keep
}

/// Keep flag of every row, for users given as `(start, end)` row ranges.
///
/// # Panics
///
/// If two ranges overlap, or a range is reversed or lies outside the rows.
pub fn simplify_trajectory_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    ranges: &[(usize, usize)],
    config: &SimplifyConfig,
) -> Vec<bool> {
    keep_mask_for_ranges(
        latitudes,
        longitudes,
        timestamps_s,
        ranges,
        |lats, lngs, times, keep| {
            keep.copy_from_slice(&simplify_user_slice(lats, lngs, times, config))
        },
    )
}

/// [`simplify_trajectory_impl`] for indexed input. Null and non-finite rows are dropped.
///
/// `sorted_indices` should list each row at most once. A row listed for two users gets the flag
/// of whichever thread writes last, so its value is unspecified; debug builds panic instead.
///
/// # Panics
///
/// If an index is not a row of `latitudes`, or `valid_rows` does not have one entry per row.
pub fn simplify_trajectory_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &SimplifyConfig,
) -> Vec<bool> {
    keep_mask_for_indexed(
        latitudes,
        longitudes,
        timestamps_s,
        sorted_indices,
        ends,
        valid_rows,
        |lats, lngs, times, keep| {
            keep.copy_from_slice(&simplify_user_slice(lats, lngs, times, config))
        },
    )
}
