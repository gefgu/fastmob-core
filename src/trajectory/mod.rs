//! Trajectory interpolation and trajectory-pair similarity/distance kernels.
//!
//! Backs the Python `fastmob.trajectory` namespace: bulk gap-filling
//! (`interpolate`), point-in-time position queries (`interpolate_at`), and
//! pairwise shape-comparison metrics (`trajectory_distance`).

pub mod distance;
pub mod interpolate;
pub mod interpolate_at;
pub mod shape_cluster;
pub mod shape_signature;
pub mod smooth;

use crate::utils::helpers::is_valid_point;
use crate::utils::timestamp::Timestamp;

/// One user's usable points, copied out of the input columns in chronological order.
pub(crate) struct UserPoints {
    /// Original row number of each point.
    pub rows: Vec<usize>,
    pub lats: Vec<f64>,
    pub lngs: Vec<f64>,
    pub times: Vec<f64>,
}

/// Copies the rows listed in `user_rows`, skipping null rows and rows with a non-finite
/// latitude, longitude or timestamp.
pub(crate) fn gather_valid_points<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    user_rows: &[usize],
    valid_rows: Option<&[bool]>,
) -> UserPoints {
    let n = user_rows.len();
    let mut points = UserPoints {
        rows: Vec::with_capacity(n),
        lats: Vec::with_capacity(n),
        lngs: Vec::with_capacity(n),
        times: Vec::with_capacity(n),
    };
    for &row in user_rows {
        if is_valid_point(latitudes, longitudes, valid_rows, row) && timestamps[row].is_usable() {
            points.rows.push(row);
            points.lats.push(latitudes[row]);
            points.lngs.push(longitudes[row]);
            points.times.push(timestamps[row].to_seconds());
        }
    }
    points
}

/// Checks that the timestamp column is as long as the coordinate columns.
pub(crate) fn validate_times_len<T: Timestamp>(
    latitudes: &[f64],
    timestamps: &[T],
) -> Result<(), String> {
    if timestamps.len() != latitudes.len() {
        return Err(
            "latitudes, longitudes, and timestamps_s must have the same length".to_string(),
        );
    }
    Ok(())
}
