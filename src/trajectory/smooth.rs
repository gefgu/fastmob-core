//! Kalman constant-velocity trajectory smoother, ported from MovingPandas' `KalmanSmootherCV`.
//!
//! The two planar axes are independent, so instead of one 4x4 filter the same 1D
//! `[position, velocity]` filter and smoother runs once for x and once for y. Every matrix is
//! then a 2x2 with a closed-form inverse, and no linear algebra crate is needed.
//!
//! Smoothing replaces each row's position and never changes the row count. Rows that are null
//! or non-finite are left out of the filter and come back as `NaN`.

use std::str::FromStr;

use rayon::prelude::*;

use super::{gather_valid_points, validate_times_len};
use crate::utils::haversine::{
    local_planar_km_params, project_local_planar_km_with_params, unproject_local_planar_km,
};
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

/// Smoothing algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothMethod {
    KalmanCv,
}

impl FromStr for SmoothMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "kalman_cv" => Ok(SmoothMethod::KalmanCv),
            other => Err(format!("unknown smooth method: {other:?}")),
        }
    }
}

/// Settings for the smoother. The same noise values apply to both axes.
#[derive(Clone, Copy)]
pub struct SmoothConfig {
    pub method: SmoothMethod,
    /// Acceleration noise (km). Higher trusts constant velocity less, so smooths less.
    pub process_noise_std_km: f64,
    /// GPS measurement noise (km). Higher smooths more.
    pub measurement_noise_std_km: f64,
}

impl SmoothConfig {
    pub fn new(
        method: SmoothMethod,
        process_noise_std_km: f64,
        measurement_noise_std_km: f64,
    ) -> Self {
        SmoothConfig {
            method,
            process_noise_std_km,
            measurement_noise_std_km,
        }
    }
}

// ---- 2x2 matrix helpers for the 1D [position, velocity] filter ----

#[derive(Clone, Copy)]
struct Vec2(f64, f64);

/// 2x2 matrix `[[a, b], [c, d]]`.
#[derive(Clone, Copy)]
struct Mat2 {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

impl Mat2 {
    fn identity() -> Self {
        Mat2 {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
        }
    }

    fn transpose(self) -> Self {
        Mat2 {
            a: self.a,
            b: self.c,
            c: self.b,
            d: self.d,
        }
    }

    fn add(self, o: Mat2) -> Mat2 {
        Mat2 {
            a: self.a + o.a,
            b: self.b + o.b,
            c: self.c + o.c,
            d: self.d + o.d,
        }
    }

    fn sub(self, o: Mat2) -> Mat2 {
        Mat2 {
            a: self.a - o.a,
            b: self.b - o.b,
            c: self.c - o.c,
            d: self.d - o.d,
        }
    }

    fn mul(self, o: Mat2) -> Mat2 {
        Mat2 {
            a: self.a * o.a + self.b * o.c,
            b: self.a * o.b + self.b * o.d,
            c: self.c * o.a + self.d * o.c,
            d: self.c * o.b + self.d * o.d,
        }
    }

    fn mul_vec(self, v: Vec2) -> Vec2 {
        Vec2(self.a * v.0 + self.b * v.1, self.c * v.0 + self.d * v.1)
    }

    fn inverse(self) -> Mat2 {
        let det = self.a * self.d - self.b * self.c;
        let inv_det = if det.abs() < 1e-15 { 0.0 } else { 1.0 / det };
        Mat2 {
            a: self.d * inv_det,
            b: -self.b * inv_det,
            c: -self.c * inv_det,
            d: self.a * inv_det,
        }
    }
}

/// State transition over `dt` seconds: position advances by `velocity * dt`.
fn transition(dt: f64) -> Mat2 {
    Mat2 {
        a: 1.0,
        b: dt,
        c: 0.0,
        d: 1.0,
    }
}

/// Process noise covariance of a constant-velocity model over `dt` seconds, where `q` is the
/// squared acceleration noise.
fn process_noise(dt: f64, q: f64) -> Mat2 {
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    Mat2 {
        a: q * dt3 / 3.0,
        b: q * dt2 / 2.0,
        c: q * dt2 / 2.0,
        d: q * dt,
    }
}

/// What the backward pass needs from one forward step.
struct FilterStep {
    x_pred: Vec2,
    p_pred: Mat2,
    x_filt: Vec2,
    p_filt: Mat2,
    f: Mat2,
}

/// Smooths one axis' positions (km) sampled at `times_s`. Needs at least 2 samples.
///
/// 1. Forward Kalman filter, starting at the first position with zero velocity and a very
///    uncertain velocity.
/// 2. Backward Rauch-Tung-Striebel pass, so each estimate also uses later samples.
fn kalman_smooth_1d(positions: &[f64], times_s: &[f64], q: f64, r: f64) -> Vec<f64> {
    let n = positions.len();
    debug_assert_eq!(n, times_s.len());

    let mut steps: Vec<FilterStep> = Vec::with_capacity(n);

    // 1. Forward filter. The initial speed is unknown, hence the wide velocity prior.
    let x0 = Vec2(positions[0], 0.0);
    let p0 = Mat2 {
        a: r,
        b: 0.0,
        c: 0.0,
        d: 1.0e6,
    };
    steps.push(FilterStep {
        x_pred: x0,
        p_pred: p0,
        x_filt: x0,
        p_filt: p0,
        f: Mat2::identity(),
    });

    let mut x = x0;
    let mut p = p0;

    for i in 1..n {
        let dt = (times_s[i] - times_s[i - 1]).max(1e-6);
        let f = transition(dt);
        let qmat = process_noise(dt, q);

        let x_pred = f.mul_vec(x);
        let p_pred = f.mul(p).mul(f.transpose()).add(qmat);

        // Update step (H = [1, 0], so the observation is the position
        // component only; innovation/covariance stay scalars).
        let innovation = positions[i] - x_pred.0;
        let s = p_pred.a + r;
        let k = Vec2(p_pred.a / s, p_pred.c / s);
        let x_filt = Vec2(x_pred.0 + k.0 * innovation, x_pred.1 + k.1 * innovation);
        // P_filt = (I - K H) P_pred, with K H = [[k.0, 0], [k.1, 0]].
        let p_filt = Mat2 {
            a: (1.0 - k.0) * p_pred.a,
            b: (1.0 - k.0) * p_pred.b,
            c: p_pred.c - k.1 * p_pred.a,
            d: p_pred.d - k.1 * p_pred.b,
        };

        steps.push(FilterStep {
            x_pred,
            p_pred,
            x_filt,
            p_filt,
            f,
        });
        x = x_filt;
        p = p_filt;
    }

    // 2. Backward smoothing pass.
    let mut smoothed_x = vec![Vec2(0.0, 0.0); n];
    let mut smoothed_p = vec![steps[n - 1].p_filt; n];
    smoothed_x[n - 1] = steps[n - 1].x_filt;

    for i in (0..n - 1).rev() {
        let next = &steps[i + 1];
        let gain = steps[i]
            .p_filt
            .mul(next.f.transpose())
            .mul(next.p_pred.inverse());
        let x_diff = Vec2(
            smoothed_x[i + 1].0 - next.x_pred.0,
            smoothed_x[i + 1].1 - next.x_pred.1,
        );
        smoothed_x[i] = Vec2(
            steps[i].x_filt.0 + gain.mul_vec(x_diff).0,
            steps[i].x_filt.1 + gain.mul_vec(x_diff).1,
        );
        let p_diff = smoothed_p[i + 1].sub(next.p_pred);
        smoothed_p[i] = steps[i].p_filt.add(gain.mul(p_diff).mul(gain.transpose()));
    }

    smoothed_x.into_iter().map(|v| v.0).collect()
}

/// Smooths one user's time-ordered points and returns `(lats, lngs)` of the same length:
/// project to a local plane, smooth x and y separately, project back.
fn kalman_smooth_user_slice(
    lats: &[f64],
    lngs: &[f64],
    times_s: &[f64],
    config: &SmoothConfig,
) -> (Vec<f64>, Vec<f64>) {
    let n = lats.len();
    if n < 2 {
        return (lats.to_vec(), lngs.to_vec());
    }

    let (mean_lat_rad, cos_mean_lat) = local_planar_km_params(lats);
    let projected = project_local_planar_km_with_params(lats, lngs, mean_lat_rad, cos_mean_lat);
    let xs: Vec<f64> = projected.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = projected.iter().map(|p| p.1).collect();

    let q = config.process_noise_std_km * config.process_noise_std_km;
    let r = config.measurement_noise_std_km * config.measurement_noise_std_km;

    let smoothed_x = kalman_smooth_1d(&xs, times_s, q, r);
    let smoothed_y = kalman_smooth_1d(&ys, times_s, q, r);

    let points: Vec<(f64, f64)> = smoothed_x.into_iter().zip(smoothed_y).collect();
    unproject_local_planar_km(&points, mean_lat_rad, cos_mean_lat)
}

type SmoothResult = Result<(Vec<f64>, Vec<f64>), String>;

/// Dispatches to the configured smoothing method.
fn smooth_slice(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    config: &SmoothConfig,
) -> (Vec<f64>, Vec<f64>) {
    match config.method {
        SmoothMethod::KalmanCv => kalman_smooth_user_slice(lats, lngs, times, config),
    }
}

/// Smooths every user's trajectory, reading rows through `sorted_indices` / `ends`.
///
/// Returns `(lats, lngs)` in the original row order, with `NaN` for skipped rows.
pub fn smooth_trajectory_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &SmoothConfig,
) -> SmoothResult {
    validate_indexed_coord_ends(latitudes, longitudes, sorted_indices, ends)?;
    validate_times_len(latitudes, timestamps_s)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    let n = latitudes.len();
    let per_user: Vec<(Vec<usize>, Vec<f64>, Vec<f64>)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let points = gather_valid_points(
                latitudes,
                longitudes,
                timestamps_s,
                &sorted_indices[user_range(ends, i)],
                valid_rows,
            );
            let (smoothed_lats, smoothed_lngs) =
                smooth_slice(&points.lats, &points.lngs, &points.times, config);
            (points.rows, smoothed_lats, smoothed_lngs)
        })
        .collect();

    let mut out_lats = vec![f64::NAN; n];
    let mut out_lngs = vec![f64::NAN; n];
    for (idxs, lats, lngs) in per_user {
        for (j, &idx) in idxs.iter().enumerate() {
            out_lats[idx] = lats[j];
            out_lngs[idx] = lngs[j];
        }
    }
    Ok((out_lats, out_lngs))
}

/// [`smooth_trajectory_indexed_impl`] for rows already grouped by user and sorted by time.
///
/// No null handling: the columns must be clean.
pub fn smooth_trajectory_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    ends: &[usize],
    config: &SmoothConfig,
) -> SmoothResult {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_times_len(latitudes, timestamps_s)?;

    let per_user: Vec<(Vec<f64>, Vec<f64>)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            smooth_slice(
                &latitudes[rows.clone()],
                &longitudes[rows.clone()],
                &timestamps_s[rows],
                config,
            )
        })
        .collect();

    let mut out_lats = Vec::with_capacity(latitudes.len());
    let mut out_lngs = Vec::with_capacity(latitudes.len());
    for (lats, lngs) in per_user {
        out_lats.extend(lats);
        out_lngs.extend(lngs);
    }
    Ok((out_lats, out_lngs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_velocity_line_is_recovered_with_low_noise() {
        // A straight line traveled at constant speed with small measurement
        // noise should be smoothed back close to the true line.
        let n = 20;
        let times: Vec<f64> = (0..n).map(|i| i as f64 * 60.0).collect();
        let true_lats: Vec<f64> = (0..n).map(|i| 40.0 + i as f64 * 0.0005).collect();
        let true_lngs: Vec<f64> = vec![10.0; n];

        // Deterministic pseudo-noise via a simple LCG, no extra dependency.
        let mut seed: u64 = 42;
        let mut noisy_lats = Vec::with_capacity(n);
        for &lat in &true_lats {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((seed >> 33) as f64 / u32::MAX as f64 - 0.5) * 0.0002;
            noisy_lats.push(lat + noise);
        }

        let config = SmoothConfig::new(SmoothMethod::KalmanCv, 0.01, 0.05);
        let (smoothed_lats, smoothed_lngs) =
            kalman_smooth_user_slice(&noisy_lats, &true_lngs, &times, &config);

        assert_eq!(smoothed_lats.len(), n);
        assert_eq!(smoothed_lngs.len(), n);

        let raw_err: f64 = noisy_lats
            .iter()
            .zip(&true_lats)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64;
        let smoothed_err: f64 = smoothed_lats
            .iter()
            .zip(&true_lats)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!(
            smoothed_err < raw_err,
            "expected smoothing to reduce error: raw={raw_err}, smoothed={smoothed_err}"
        );
    }

    #[test]
    fn short_slice_is_returned_unchanged() {
        let config = SmoothConfig::new(SmoothMethod::KalmanCv, 0.01, 0.05);
        let (lats, lngs) = kalman_smooth_user_slice(&[1.0], &[2.0], &[0.0], &config);
        assert_eq!(lats, vec![1.0]);
        assert_eq!(lngs, vec![2.0]);

        let (lats, lngs) = kalman_smooth_user_slice(&[], &[], &[], &config);
        assert!(lats.is_empty());
        assert!(lngs.is_empty());
    }
}
