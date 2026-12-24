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

use crate::utils::timestamp::Timestamp;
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
fn simplify_user_slice<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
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
pub fn simplify_trajectory_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ranges: &[(usize, usize)],
    config: &SimplifyConfig,
) -> Vec<bool> {
    keep_mask_for_ranges(
        latitudes,
        longitudes,
        timestamps,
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
pub fn simplify_trajectory_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &SimplifyConfig,
) -> Vec<bool> {
    keep_mask_for_indexed(
        latitudes,
        longitudes,
        timestamps,
        sorted_indices,
        ends,
        valid_rows,
        |lats, lngs, times, keep| {
            keep.copy_from_slice(&simplify_user_slice(lats, lngs, times, config))
        },
    )
}

#[cfg(test)]
mod tests {
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    use super::*;
    use crate::utils::haversine::{
        local_planar_km_params, point_to_segment_distance_km, project_local_planar_km,
    };

    /// `(lats, lngs)` of points given in the local plane: the inverse of the projection.
    fn unproject(points: &[(f64, f64)], cos_mean_lat: f64) -> (Vec<f64>, Vec<f64>) {
        // The radius the projection uses.
        let radius_km = 6371.0088;
        points
            .iter()
            .map(|&(x, y)| {
                let lat = (y / radius_km).to_degrees();
                (lat, (x / (radius_km * cos_mean_lat)).to_degrees())
            })
            .unzip()
    }

    /// A random trajectory given in km around a point near Paris.
    fn random_trajectory(rng: &mut Xoshiro256PlusPlus) -> (Vec<f64>, Vec<f64>) {
        let n = rng.gen_range(3..150);
        let shape = rng.gen_range(0..4);
        let origin = project_local_planar_km(&[48.85], &[2.35])[0];
        let mut at = (0.0, 0.0);
        let points: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let mut jitter =
                    |scale: f64| (rng.gen_range(-scale..scale), rng.gen_range(-scale..scale));
                let (x, y) = match shape {
                    // Random walk.
                    0 => {
                        let step = jitter(1.0);
                        at = (at.0 + step.0, at.1 + step.1);
                        at
                    }
                    // Back and forth along a line.
                    1 => {
                        let noise = jitter(0.05);
                        (rng.gen_range(-2.0..2.0) + noise.0, noise.1)
                    }
                    // Two places visited in turn, with exact repeats.
                    2 => [(0.0, 0.0), (1.0, 0.0), (1.02, 0.01), (0.7, 0.0)][rng.gen_range(0..4)],
                    // A gentle arc.
                    _ => {
                        let angle = i as f64 * 0.03;
                        let noise = jitter(0.02);
                        (5.0 * angle.cos() + noise.0, 5.0 * angle.sin() + noise.1)
                    }
                };
                (origin.0 + x, origin.1 + y)
            })
            .collect();
        let (_, cos_mean_lat) = local_planar_km_params(&[48.85]);
        unproject(&points, cos_mean_lat)
    }

    /// The largest distance from a dropped point to the output segment that replaces it.
    fn max_error_km(lats: &[f64], lngs: &[f64], keep: &[bool]) -> f64 {
        let coords = project_local_planar_km(lats, lngs);
        let kept: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        kept.windows(2)
            .flat_map(|ends| {
                let (a, b) = (coords[ends[0]], coords[ends[1]]);
                coords[ends[0] + 1..ends[1]]
                    .iter()
                    .map(move |&p| point_to_segment_distance_km(p, a, b))
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn dropped_points_stay_within_the_tolerance_of_the_output_segment() {
        for method in [
            SimplifyMethod::ChanChin,
            SimplifyMethod::ImaiIri,
            SimplifyMethod::DouglasPeucker,
        ] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
            let mut dropped = 0;
            for trial in 0..3000 {
                let (lats, lngs) = random_trajectory(&mut rng);
                let epsilon_km = [0.01, 0.1, 0.5, 1.5][trial % 4];
                let times: Vec<f64> = (0..lats.len()).map(|i| i as f64).collect();
                let config = SimplifyConfig::new(method, epsilon_km, 0.0, 0.0);
                let keep =
                    simplify_trajectory_impl(&lats, &lngs, &times, &[(0, lats.len())], &config);
                assert!(keep[0] && keep[keep.len() - 1], "{method:?} trial {trial}");
                let error = max_error_km(&lats, &lngs, &keep);
                assert!(
                    error <= epsilon_km + 1e-9,
                    "{method:?} trial {trial}: a point is {error} km away, tolerance {epsilon_km}"
                );
                dropped += keep.iter().filter(|&&k| !k).count();
            }
            assert!(dropped > 3000, "{method:?} dropped only {dropped} points");
        }
    }
}
