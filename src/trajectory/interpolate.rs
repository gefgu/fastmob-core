//! Trajectory gap filling (`fastmob.trajectory.interpolate`).
//!
//! All methods share one insertion rule, the same as PTRAIL's `interpolate_position`: when two
//! consecutive points are more than `sampling_rate_s` apart, exactly **one** point is added at
//! `t[i-1] + sampling_rate_s`. Long gaps are not filled step by step. The original points are
//! always kept unchanged, so each user's output is still in time order but may be longer.

use crate::utils::timestamp::Timestamp;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use std::ops::Range;
use std::str::FromStr;

use geo::{Destination, Haversine, Point};

use super::{gather_valid_points, validate_times_len};
use crate::constants::SECONDS_PER_HOUR;
use crate::utils::haversine::haversine_km;
use crate::utils::helpers::{user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_indexed_coord_ends};

/// How the position of an inserted point is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpolationMethod {
    /// Straight line between the two ends of the gap.
    Linear,
    /// Natural cubic spline through all of the user's points (linear if fewer than 4).
    CubicSpline,
    /// Cubic curve that starts with the velocity of the previous step.
    Kinematic,
    /// The linear position plus a random displacement.
    RandomWalk,
}

impl FromStr for InterpolationMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "linear" => Ok(InterpolationMethod::Linear),
            "cubic_spline" => Ok(InterpolationMethod::CubicSpline),
            "kinematic" => Ok(InterpolationMethod::Kinematic),
            "random_walk" => Ok(InterpolationMethod::RandomWalk),
            other => Err(format!("unknown interpolate method: {other:?}")),
        }
    }
}

/// Settings for [`InterpolationMethod`]. Each method reads only the fields it needs.
#[derive(Clone, Copy)]
pub struct InterpolationConfig {
    pub method: InterpolationMethod,
    /// A gap longer than this many seconds gets one inserted point.
    pub sampling_rate_s: f64,
    /// Kinematic only: if the curve implies a faster speed than this, use the linear position
    /// (noisy velocity estimates can otherwise throw the point far away).
    pub max_speed_kmh: f64,
    /// Random walk only: standard deviation (km) of the displacement's half-normal length.
    pub step_std_km: f64,
    /// Random walk only: seed; user `i` uses `seed + i`.
    pub seed: u64,
}

impl InterpolationConfig {
    pub fn new(
        method: InterpolationMethod,
        sampling_rate_s: f64,
        max_speed_kmh: f64,
        step_std_km: f64,
        seed: u64,
    ) -> Self {
        InterpolationConfig {
            method,
            sampling_rate_s,
            max_speed_kmh,
            step_std_km,
            seed,
        }
    }
}

/// `(lats, lngs, times, user_index)` of the expanded trajectories.
type InterpolationResult = Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>), String>;

// ---- Natural cubic spline (second-derivative-zero boundary conditions). ----

/// Drops points whose time does not increase: a cubic spline needs distinct x-nodes.
fn dedupe_by_time<T: Timestamp>(
    times: &[T],
    lats: &[f64],
    lngs: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut ts = Vec::with_capacity(times.len());
    let mut la = Vec::with_capacity(times.len());
    let mut lo = Vec::with_capacity(times.len());
    for i in 0..times.len() {
        let time = times[i].to_seconds();
        if i == 0 || time > *ts.last().unwrap() {
            ts.push(time);
            la.push(lats[i]);
            lo.push(lngs[i]);
        }
    }
    (ts, la, lo)
}

/// Second derivative at every node of the natural cubic spline through `(t, y)` (Thomas
/// algorithm). `t` must be strictly increasing.
fn natural_cubic_spline_second_derivatives(t: &[f64], y: &[f64]) -> Vec<f64> {
    let n = t.len();
    let mut m = vec![0.0; n];
    if n < 3 {
        return m;
    }

    let mut h = vec![0.0; n - 1];
    for i in 0..n - 1 {
        h[i] = t[i + 1] - t[i];
    }

    let mut alpha = vec![0.0; n];
    for i in 1..n - 1 {
        alpha[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }

    let mut l = vec![1.0; n];
    let mut mu = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 1..n - 1 {
        l[i] = 2.0 * (t[i + 1] - t[i - 1]) - h[i - 1] * mu[i - 1];
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }

    for j in (0..n - 1).rev() {
        m[j] = z[j] - mu[j] * m[j + 1];
    }
    m
}

/// Value at `query_t` on the spline segment `seg..seg + 1`, given the second derivatives `m`.
fn evaluate_cubic_spline(t: &[f64], y: &[f64], m: &[f64], seg: usize, query_t: f64) -> f64 {
    let h = t[seg + 1] - t[seg];
    let a = (t[seg + 1] - query_t) / h;
    let b = (query_t - t[seg]) / h;
    a * y[seg]
        + b * y[seg + 1]
        + ((a.powi(3) - a) * m[seg] + (b.powi(3) - b) * m[seg + 1]) * (h * h) / 6.0
}

// ---- Kinematic (velocity-continuous Hermite cubic) interpolation. ----

/// Finds `b, c` in `p(t) = x0 + v0*t + b*t²/2 + c*t³/6` such that `p(dt) = x1` and the exit
/// velocity equals the gap's average velocity `(x1 - x0) / dt` (as PTRAIL does).
///
/// Returns `(0, 0)` when the determinant is below 1e-12. The threshold is absolute, so gaps of
/// only a few milliseconds fall back to it.
fn kinematic_solve(x0: f64, v0: f64, x1: f64, dt: f64) -> (f64, f64) {
    let v1 = (x1 - x0) / dt;
    let a11 = dt * dt / 2.0;
    let a12 = dt * dt * dt / 6.0;
    let a21 = dt;
    let a22 = dt * dt / 2.0;
    let b1 = x1 - x0 - v0 * dt;
    let b2 = v1 - v0;
    let det = a11 * a22 - a12 * a21;
    if det.abs() < 1e-12 {
        return (0.0, 0.0);
    }
    let b = (b1 * a22 - a12 * b2) / det;
    let c = (a11 * b2 - b1 * a21) / det;
    (b, c)
}

/// Evaluates the kinematic cubic at time `t` after the gap starts.
fn kinematic_eval(x0: f64, v0: f64, b: f64, c: f64, t: f64) -> f64 {
    x0 + v0 * t + b * t * t / 2.0 + c * t * t * t / 6.0
}

// ---- Random-walk perturbation. ----

/// Standard normal sample (Box-Muller, to avoid depending on `rand_distr`).
fn standard_normal_sample(rng: &mut Xoshiro256PlusPlus) -> f64 {
    let u1: f64 = rng.gen_range(0.0_f64..1.0).max(1e-12);
    let u2: f64 = rng.gen_range(0.0_f64..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

// ---- Per-user gap-fill. ----

/// `(times, lat second derivatives, lats, lng second derivatives, lngs)`.
type CubicSplineFit = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Fits latitude and longitude splines over time; `None` with fewer than 4 distinct times.
fn fit_cubic_spline<T: Timestamp>(
    times: &[T],
    lats: &[f64],
    lngs: &[f64],
) -> Option<CubicSplineFit> {
    let (dt_times, dt_lats, dt_lngs) = dedupe_by_time(times, lats, lngs);
    if dt_times.len() <= 3 {
        return None;
    }
    let lat_m = natural_cubic_spline_second_derivatives(&dt_times, &dt_lats);
    let lng_m = natural_cubic_spline_second_derivatives(&dt_times, &dt_lngs);
    Some((dt_times, lat_m, dt_lats, lng_m, dt_lngs))
}

/// Spline position at `t_new` in the segment starting at node `t0`; `None` if `t0` is not a
/// node.
///
/// # Panics
///
/// Panics if a spline node is NaN. The indexed entry point skips non-finite timestamps; the
/// presorted one assumes clean input.
fn cubic_spline_point(spline: &CubicSplineFit, t0: f64, t_new: f64) -> Option<(f64, f64)> {
    let (sp_times, lat_m, sp_lats, lng_m, sp_lngs) = spline;
    match sp_times.binary_search_by(|probe| probe.partial_cmp(&t0).unwrap()) {
        Ok(seg) if seg + 1 < sp_times.len() => Some((
            evaluate_cubic_spline(sp_times, sp_lats, lat_m, seg, t_new),
            evaluate_cubic_spline(sp_times, sp_lngs, lng_m, seg, t_new),
        )),
        _ => None,
    }
}

/// Is the gap before row `i` long enough to get a point?
fn has_gap_before<T: Timestamp>(times: &[T], i: usize, sampling_rate_s: f64) -> bool {
    let dt = times[i].to_seconds() - times[i - 1].to_seconds();
    dt > sampling_rate_s && dt > 0.0
}

/// Rows that `rows` of a user become: one each, plus the point added before each long gap.
fn filled_len<T: Timestamp>(times: &[T], rows: Range<usize>, sampling_rate_s: f64) -> usize {
    let added = (rows.start.max(1)..rows.end)
        .filter(|&i| has_gap_before(times, i, sampling_rate_s))
        .count();
    rows.len() + added
}

/// One user's points in time order, with the spline through them when the method needs one.
struct Track<'a, T> {
    lats: &'a [f64],
    lngs: &'a [f64],
    times: &'a [T],
    spline: Option<CubicSplineFit>,
}

impl<'a, T: Timestamp> Track<'a, T> {
    fn new(lats: &'a [f64], lngs: &'a [f64], times: &'a [T], config: &InterpolationConfig) -> Self {
        let spline = if config.method == InterpolationMethod::CubicSpline && lats.len() > 1 {
            fit_cubic_spline(times, lats, lngs)
        } else {
            None
        };
        Self {
            lats,
            lngs,
            times,
            spline,
        }
    }

    /// `(lat, lng)` of the point added in the gap before row `i`, `sampling_rate_s` after it
    /// starts.
    fn point_in_gap(
        &self,
        i: usize,
        config: &InterpolationConfig,
        rng: &mut Xoshiro256PlusPlus,
    ) -> (f64, f64) {
        let (lats, lngs, times) = (self.lats, self.lngs, self.times);
        let (lat0, lng0, t0) = (lats[i - 1], lngs[i - 1], times[i - 1].to_seconds());
        let (lat1, lng1, t1) = (lats[i], lngs[i], times[i].to_seconds());
        let dt = t1 - t0;
        let t_new = t0 + config.sampling_rate_s;
        let frac = config.sampling_rate_s / dt;
        let linear_point = (lat0 + (lat1 - lat0) * frac, lng0 + (lng1 - lng0) * frac);

        match config.method {
            InterpolationMethod::Linear => linear_point,
            InterpolationMethod::CubicSpline => self
                .spline
                .as_ref()
                .and_then(|s| cubic_spline_point(s, t0, t_new))
                .unwrap_or(linear_point),
            InterpolationMethod::Kinematic => {
                if i >= 2 && t0 > times[i - 2].to_seconds() {
                    let prev_dt = t0 - times[i - 2].to_seconds();
                    let v0_lat = (lats[i - 1] - lats[i - 2]) / prev_dt;
                    let v0_lng = (lngs[i - 1] - lngs[i - 2]) / prev_dt;
                    let (b_lat, c_lat) = kinematic_solve(lat0, v0_lat, lat1, dt);
                    let (b_lng, c_lng) = kinematic_solve(lng0, v0_lng, lng1, dt);
                    let candidate = (
                        kinematic_eval(lat0, v0_lat, b_lat, c_lat, config.sampling_rate_s),
                        kinematic_eval(lng0, v0_lng, b_lng, c_lng, config.sampling_rate_s),
                    );
                    let implied_speed_kmh = haversine_km(lat0, lng0, candidate.0, candidate.1)
                        / (config.sampling_rate_s / SECONDS_PER_HOUR);
                    if implied_speed_kmh.is_finite() && implied_speed_kmh <= config.max_speed_kmh {
                        candidate
                    } else {
                        linear_point
                    }
                } else {
                    linear_point
                }
            }
            InterpolationMethod::RandomWalk => {
                if config.step_std_km <= 0.0 {
                    linear_point
                } else {
                    let magnitude_km = config.step_std_km * standard_normal_sample(rng).abs();
                    let bearing_deg = rng.gen_range(0.0_f64..360.0);
                    let origin = Point::new(linear_point.1, linear_point.0);
                    let destination =
                        Haversine.destination(origin, bearing_deg, magnitude_km * 1000.0);
                    (destination.y(), destination.x())
                }
            }
        }
    }

    /// Writes `rows` and the points added before them; the output slices hold [`filled_len`]
    /// values.
    fn fill(
        &self,
        rows: Range<usize>,
        config: &InterpolationConfig,
        rng: &mut Xoshiro256PlusPlus,
        out_lats: &mut [f64],
        out_lngs: &mut [f64],
        out_times: &mut [f64],
    ) {
        let mut at = 0usize;
        for i in rows {
            if i > 0 && has_gap_before(self.times, i, config.sampling_rate_s) {
                (out_lats[at], out_lngs[at]) = self.point_in_gap(i, config, rng);
                out_times[at] = self.times[i - 1].to_seconds() + config.sampling_rate_s;
                at += 1;
            }
            out_lats[at] = self.lats[i];
            out_lngs[at] = self.lngs[i];
            out_times[at] = self.times[i].to_seconds();
            at += 1;
        }
    }
}

/// Splits the next `len` values off the front of `rest`.
fn take_front<'a, T>(rest: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let (front, back) = std::mem::take(rest).split_at_mut(len);
    *rest = back;
    front
}

/// Seeds the random walk of user `user`.
fn user_rng(config: &InterpolationConfig, user: usize) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(config.seed.wrapping_add(user as u64))
}

/// Fills one user's gaps. The points must be in time order.
///
/// Returns `(lats, lngs, times)`: the input points plus one point per gap longer than
/// `sampling_rate_s`.
fn interpolate_user_slice(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    config: &InterpolationConfig,
    rng: &mut Xoshiro256PlusPlus,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = filled_len(times, 0..lats.len(), config.sampling_rate_s);
    let mut out = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    Track::new(lats, lngs, times, config).fill(
        0..lats.len(),
        config,
        rng,
        &mut out.0,
        &mut out.1,
        &mut out.2,
    );
    out
}

/// Rows of one user that one thread fills. A random walk draws its points in order, so it
/// takes each user whole.
const PIECE_LEN: usize = 1 << 16;

/// Concatenates the per-user results and records which user each row came from.
fn flatten_per_user(
    per_user: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>) {
    let total: usize = per_user.iter().map(|(l, _, _)| l.len()).sum();
    let mut out_lats = Vec::with_capacity(total);
    let mut out_lngs = Vec::with_capacity(total);
    let mut out_times = Vec::with_capacity(total);
    let mut out_user_indices = Vec::with_capacity(total);
    for (user_idx, (lats, lngs, times)) in per_user.into_iter().enumerate() {
        let len = lats.len();
        out_lats.extend(lats);
        out_lngs.extend(lngs);
        out_times.extend(times);
        out_user_indices.extend(std::iter::repeat_n(user_idx, len));
    }
    (out_lats, out_lngs, out_times, out_user_indices)
}

/// Gap filling for every user, reading rows through `sorted_indices` / `ends`.
///
/// Null and non-finite rows are dropped before gaps are detected.
pub fn interpolate_trajectory_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &InterpolationConfig,
) -> InterpolationResult {
    validate_indexed_coord_ends(latitudes, longitudes, sorted_indices, ends)?;
    validate_times_len(latitudes, timestamps)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    let per_user: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let points = gather_valid_points(
                latitudes,
                longitudes,
                timestamps,
                &sorted_indices[user_range(ends, i)],
                valid_rows,
            );
            let mut rng = user_rng(config, i);
            interpolate_user_slice(&points.lats, &points.lngs, &points.times, config, &mut rng)
        })
        .collect();

    Ok(flatten_per_user(per_user))
}

/// [`interpolate_trajectory_indexed_impl`] for rows already grouped by user and sorted by
/// time.
///
/// No null handling: the columns must be clean.
pub fn interpolate_trajectory_presorted_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ends: &[usize],
    config: &InterpolationConfig,
) -> InterpolationResult {
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_times_len(latitudes, timestamps)?;

    let tracks: Vec<Track<T>> = (0..ends.len())
        .into_par_iter()
        .map(|user| {
            let rows = user_range(ends, user);
            Track::new(
                &latitudes[rows.clone()],
                &longitudes[rows.clone()],
                &timestamps[rows],
                config,
            )
        })
        .collect();

    // `(user, rows of that user)`, in output order. Long users are cut into several pieces.
    let pieces: Vec<(usize, Range<usize>)> = tracks
        .iter()
        .enumerate()
        .flat_map(|(user, track)| {
            let n = track.lats.len();
            let step = if config.method == InterpolationMethod::RandomWalk {
                n.max(1)
            } else {
                PIECE_LEN
            };
            (0..n)
                .step_by(step)
                .map(move |from| (user, from..n.min(from + step)))
        })
        .collect();
    let lengths: Vec<usize> = pieces
        .par_iter()
        .map(|(user, rows)| filled_len(tracks[*user].times, rows.clone(), config.sampling_rate_s))
        .collect();

    let total = lengths.iter().sum();
    let mut out_lats = vec![0.0; total];
    let mut out_lngs = vec![0.0; total];
    let mut out_times = vec![0.0; total];
    let mut out_users = vec![0usize; total];
    let mut rest_lats = &mut out_lats[..];
    let mut rest_lngs = &mut out_lngs[..];
    let mut rest_times = &mut out_times[..];
    let mut rest_users = &mut out_users[..];
    let outputs: Vec<_> = pieces
        .into_iter()
        .zip(lengths)
        .map(|(piece, len)| {
            (
                piece,
                take_front(&mut rest_lats, len),
                take_front(&mut rest_lngs, len),
                take_front(&mut rest_times, len),
                take_front(&mut rest_users, len),
            )
        })
        .collect();
    outputs
        .into_par_iter()
        .for_each(|((user, rows), lats, lngs, times, users)| {
            let mut rng = user_rng(config, user);
            tracks[user].fill(rows, config, &mut rng, lats, lngs, times);
            users.fill(user);
        });

    Ok((out_lats, out_lngs, out_times, out_users))
}
