//! Kalman constant-velocity trajectory smoother, ported from MovingPandas' `KalmanSmootherCV`.
//!
//! The two planar axes are independent, so instead of one 4x4 filter the same 1D
//! `[position, velocity]` filter and smoother runs once for x and once for y. Every matrix is
//! then a 2x2 with a closed-form inverse, and no linear algebra crate is needed.
//!
//! Smoothing replaces each row's position and never changes the row count. Rows that are null
//! or non-finite are left out of the filter and come back as `NaN`.

use crate::utils::timestamp::Timestamp;
use std::str::FromStr;

use rayon::prelude::*;

use super::{gather_valid_points, validate_times_len};
use crate::utils::haversine::{EARTH_RADIUS_KM, local_planar_km_params};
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

/// What the backward pass needs about one sample: the filtered `[position, velocity]` of both
/// axes and the gain that carries the next sample's correction back to it.
struct FilterStep {
    x: Vec2,
    y: Vec2,
    gain: Mat2,
}

/// The state after `state` moved by `f` and then saw the position `observed`, with Kalman gain
/// `k` (H = [1, 0], so the observation is the position component only).
fn update(f: Mat2, state: Vec2, observed: f64, k: Vec2) -> Vec2 {
    let predicted = f.mul_vec(state);
    let innovation = observed - predicted.0;
    Vec2(
        predicted.0 + k.0 * innovation,
        predicted.1 + k.1 * innovation,
    )
}

/// The smoothed state of a sample, from its filtered state and the next sample's smoothed one.
fn correct(f: Mat2, filtered: Vec2, gain: Mat2, next: Vec2) -> Vec2 {
    let predicted = f.mul_vec(filtered);
    let correction = gain.mul_vec(Vec2(next.0 - predicted.0, next.1 - predicted.1));
    Vec2(filtered.0 + correction.0, filtered.1 + correction.1)
}

/// Seconds from sample `i - 1` to sample `i`, never zero or negative.
fn step_seconds<T: Timestamp>(times_s: &[T], i: usize) -> f64 {
    (times_s[i].to_seconds() - times_s[i - 1].to_seconds()).max(1e-6)
}

/// Smooths both axes' positions (km) sampled at `times_s`, in place. Needs at least 2 samples.
///
/// 1. Forward Kalman filter, starting at the first position with zero velocity and a very
///    uncertain velocity.
/// 2. Backward Rauch-Tung-Striebel pass, so each estimate also uses later samples.
///
/// The covariances depend on the times and the noise only, not on the positions, so both axes
/// share them.
fn kalman_smooth_2d<T: Timestamp>(xs: &mut [f64], ys: &mut [f64], times_s: &[T], q: f64, r: f64) {
    let n = xs.len();
    debug_assert!(n == ys.len() && n == times_s.len());

    let mut steps: Vec<FilterStep> = Vec::with_capacity(n - 1);

    // 1. Forward filter. The initial speed is unknown, hence the wide velocity prior.
    let mut x = Vec2(xs[0], 0.0);
    let mut y = Vec2(ys[0], 0.0);
    let mut p = Mat2 {
        a: r,
        b: 0.0,
        c: 0.0,
        d: 1.0e6,
    };

    for i in 1..n {
        let dt = step_seconds(times_s, i);
        let f = transition(dt);
        let p_pred = f.mul(p).mul(f.transpose()).add(process_noise(dt, q));
        let gain = p.mul(f.transpose()).mul(p_pred.inverse());
        steps.push(FilterStep { x, y, gain });

        // The innovation covariance is a scalar, as only the position is observed.
        let s = p_pred.a + r;
        let k = Vec2(p_pred.a / s, p_pred.c / s);
        x = update(f, x, xs[i], k);
        y = update(f, y, ys[i], k);
        // P_filt = (I - K H) P_pred, with K H = [[k.0, 0], [k.1, 0]].
        p = Mat2 {
            a: (1.0 - k.0) * p_pred.a,
            b: (1.0 - k.0) * p_pred.b,
            c: p_pred.c - k.1 * p_pred.a,
            d: p_pred.d - k.1 * p_pred.b,
        };
    }

    // 2. Backward smoothing pass.
    xs[n - 1] = x.0;
    ys[n - 1] = y.0;
    for (i, step) in steps.iter().enumerate().rev() {
        let f = transition(step_seconds(times_s, i + 1));
        x = correct(f, step.x, step.gain, x);
        y = correct(f, step.y, step.gain, y);
        xs[i] = x.0;
        ys[i] = y.0;
    }
}

/// Smooths one user's time-ordered points into `out_lats` and `out_lngs`, of the same length:
/// project to a local plane, smooth it, project back.
fn kalman_smooth_user_into<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times_s: &[T],
    config: &SmoothConfig,
    out_lats: &mut [f64],
    out_lngs: &mut [f64],
) {
    if lats.len() < 2 {
        out_lats.copy_from_slice(lats);
        out_lngs.copy_from_slice(lngs);
        return;
    }

    // The projection of `project_local_planar_km`, written straight into the output columns:
    // northward kilometres in `out_lats`, eastward ones in `out_lngs`.
    let (_, cos_mean_lat) = local_planar_km_params(lats);
    for (y, &lat) in out_lats.iter_mut().zip(lats) {
        *y = EARTH_RADIUS_KM * lat.to_radians();
    }
    for (x, &lng) in out_lngs.iter_mut().zip(lngs) {
        *x = EARTH_RADIUS_KM * lng.to_radians() * cos_mean_lat;
    }

    let q = config.process_noise_std_km * config.process_noise_std_km;
    let r = config.measurement_noise_std_km * config.measurement_noise_std_km;
    kalman_smooth_2d(out_lngs, out_lats, times_s, q, r);

    for y in out_lats {
        *y = (*y / EARTH_RADIUS_KM).to_degrees();
    }
    for x in out_lngs {
        *x = (*x / (EARTH_RADIUS_KM * cos_mean_lat)).to_degrees();
    }
}

type SmoothResult = Result<(Vec<f64>, Vec<f64>), String>;

/// Dispatches to the configured smoothing method.
fn smooth_slice_into<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    config: &SmoothConfig,
    out_lats: &mut [f64],
    out_lngs: &mut [f64],
) {
    match config.method {
        SmoothMethod::KalmanCv => {
            kalman_smooth_user_into(lats, lngs, times, config, out_lats, out_lngs)
        }
    }
}

/// [`smooth_slice_into`] with new output columns.
fn smooth_slice<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    config: &SmoothConfig,
) -> (Vec<f64>, Vec<f64>) {
    let mut out_lats = vec![0.0; lats.len()];
    let mut out_lngs = vec![0.0; lngs.len()];
    smooth_slice_into(lats, lngs, times, config, &mut out_lats, &mut out_lngs);
    (out_lats, out_lngs)
}

/// Smooths every user's trajectory, reading rows through `sorted_indices` / `ends`.
///
/// Returns `(lats, lngs)` in the original row order, with `NaN` for skipped rows.
pub fn smooth_trajectory_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &SmoothConfig,
) -> SmoothResult {
    validate_indexed_coord_ends(latitudes, longitudes, sorted_indices, ends)?;
    validate_times_len(latitudes, timestamps)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    let n = latitudes.len();
    let per_user: Vec<(Vec<usize>, Vec<f64>, Vec<f64>)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let points = gather_valid_points(
                latitudes,
                longitudes,
                timestamps,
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
pub fn smooth_trajectory_presorted_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ends: &[usize],
    config: &SmoothConfig,
) -> SmoothResult {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_times_len(latitudes, timestamps)?;

    // One slice of each output column per user, so that users write theirs side by side.
    let n_out = ends.last().copied().unwrap_or(0);
    let mut out_lats = vec![0.0; n_out];
    let mut out_lngs = vec![0.0; n_out];
    let (mut rest_lats, mut rest_lngs) = (&mut out_lats[..], &mut out_lngs[..]);
    let mut users = Vec::with_capacity(ends.len());
    for i in 0..ends.len() {
        let rows = user_range(ends, i);
        let (user_lats, next_lats) = rest_lats.split_at_mut(rows.len());
        let (user_lngs, next_lngs) = rest_lngs.split_at_mut(rows.len());
        (rest_lats, rest_lngs) = (next_lats, next_lngs);
        users.push((rows, user_lats, user_lngs));
    }
    users
        .into_par_iter()
        .for_each(|(rows, user_lats, user_lngs)| {
            smooth_slice_into(
                &latitudes[rows.clone()],
                &longitudes[rows.clone()],
                &timestamps[rows],
                config,
                user_lats,
                user_lngs,
            )
        });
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
        let (smoothed_lats, smoothed_lngs) = smooth_slice(&noisy_lats, &true_lngs, &times, &config);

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
        let (lats, lngs) = smooth_slice(&[1.0], &[2.0], &[0.0], &config);
        assert_eq!(lats, vec![1.0]);
        assert_eq!(lngs, vec![2.0]);

        let (lats, lngs) = smooth_slice::<f64>(&[], &[], &[], &config);
        assert!(lats.is_empty());
        assert!(lngs.is_empty());
    }
}
