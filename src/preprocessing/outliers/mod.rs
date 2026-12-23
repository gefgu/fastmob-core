//! Outlier detection: flag points that are implausible given their neighbours.
//!
//! The simple speed filter, with optional loop removal, is separate: see
//! [`filter_traj`](super::filter_traj).

pub mod greedy;
pub mod hampel;
pub mod zheng;

use crate::utils::timestamp::Timestamp;
use std::str::FromStr;

use super::keep_mask::{keep_mask_for_indexed, keep_mask_for_ranges};

/// The detection algorithm; see the module of each for details.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlierMethod {
    Hampel,
    Greedy,
    SmartGreedy,
    Zheng,
}

impl FromStr for OutlierMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "hampel" => Ok(OutlierMethod::Hampel),
            "greedy" => Ok(OutlierMethod::Greedy),
            "smart_greedy" => Ok(OutlierMethod::SmartGreedy),
            "zheng" => Ok(OutlierMethod::Zheng),
            other => Err(format!("unknown outlier method: {other:?}")),
        }
    }
}

/// The method and its parameters. Only those the method uses matter.
#[derive(Clone, Copy)]
pub struct OutlierConfig {
    pub method: OutlierMethod,
    /// Points in the centred rolling window, used by `Hampel`.
    pub window_size: usize,
    /// Allowed number of standard deviations (estimated from the MAD), used by `Hampel`.
    pub n_sigma: f64,
    /// Fastest plausible speed, used by `Greedy`, `SmartGreedy` and `Zheng`.
    pub max_speed_kmh: f64,
    /// `Zheng` drops runs of plausible points that are not longer than this.
    pub min_seg_size: usize,
}

impl OutlierConfig {
    pub fn new(
        method: OutlierMethod,
        window_size: usize,
        n_sigma: f64,
        max_speed_kmh: f64,
        min_seg_size: usize,
    ) -> Self {
        OutlierConfig {
            method,
            window_size,
            n_sigma,
            max_speed_kmh,
            min_seg_size,
        }
    }
}

/// Keep flags of one user's points.
fn outlier_user_slice<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    config: &OutlierConfig,
) -> Vec<bool> {
    match config.method {
        OutlierMethod::Hampel => {
            hampel::hampel_keep_mask(lats, lngs, times, config.window_size, config.n_sigma)
        }
        OutlierMethod::Greedy => greedy::greedy_keep_mask(lats, lngs, times, config.max_speed_kmh),
        OutlierMethod::SmartGreedy => {
            greedy::smart_greedy_keep_mask(lats, lngs, times, config.max_speed_kmh)
        }
        OutlierMethod::Zheng => {
            zheng::zheng_keep_mask(lats, lngs, times, config.max_speed_kmh, config.min_seg_size)
        }
    }
}

/// Keep flag of every row, for users given as `(start, end)` row ranges.
///
/// # Panics
///
/// If two ranges overlap, or a range is reversed or lies outside the rows.
pub fn outlier_trajectory_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ranges: &[(usize, usize)],
    config: &OutlierConfig,
) -> Vec<bool> {
    keep_mask_for_ranges(
        latitudes,
        longitudes,
        timestamps,
        ranges,
        |lats, lngs, times, keep| {
            keep.copy_from_slice(&outlier_user_slice(lats, lngs, times, config))
        },
    )
}

/// [`outlier_trajectory_impl`] for indexed input. Null and non-finite rows are dropped.
///
/// `sorted_indices` should list each row at most once. A row listed for two users gets the flag
/// of whichever thread writes last, so its value is unspecified; debug builds panic instead.
///
/// # Panics
///
/// If an index is not a row of `latitudes`, or `valid_rows` does not have one entry per row.
pub fn outlier_trajectory_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &OutlierConfig,
) -> Vec<bool> {
    keep_mask_for_indexed(
        latitudes,
        longitudes,
        timestamps,
        sorted_indices,
        ends,
        valid_rows,
        |lats, lngs, times, keep| {
            keep.copy_from_slice(&outlier_user_slice(lats, lngs, times, config))
        },
    )
}
