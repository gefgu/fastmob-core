//! The Kalman smoother, checked against the least-squares problem it solves.

use fastmob_core::trajectory::smooth::*;

use crate::common::{close, close_all, solve};

const RADIUS_KM: f64 = 6_371.008_8;

/// Positions of the `[position, velocity]` states that maximise the posterior: a prior at the
/// first position, constant velocity with noise `q` between samples, and measurements of the
/// later positions with variance `r`.
fn least_squares(z: &[f64], times: &[f64], q: f64, r: f64) -> Vec<f64> {
    let n = z.len();
    let mut a = vec![vec![0.0; 2 * n]; 2 * n];
    let mut b = vec![0.0; 2 * n];
    a[0][0] += 1.0 / r;
    a[1][1] += 1.0 / 1.0e6;
    b[0] += z[0] / r;
    for i in 1..n {
        let dt = times[i] - times[i - 1];
        let (qa, qb, qd) = (q * dt.powi(3) / 3.0, q * dt * dt / 2.0, q * dt);
        let det = qa * qd - qb * qb;
        let w = [[qd / det, -qb / det], [-qb / det, qa / det]];
        // Residual x_i - F x_{i-1} as a row vector over the four states involved.
        let rows = [[-1.0, -dt, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0]];
        let base = 2 * (i - 1);
        for u in 0..4 {
            for v in 0..4 {
                for (k, row_k) in rows.iter().enumerate() {
                    for (l, row_l) in rows.iter().enumerate() {
                        a[base + u][base + v] += row_k[u] * w[k][l] * row_l[v];
                    }
                }
            }
        }
        a[2 * i][2 * i] += 1.0 / r;
        b[2 * i] += z[i] / r;
    }
    solve(a, b).into_iter().step_by(2).collect()
}

const LATS: [f64; 7] = [48.0, 48.0012, 48.0019, 48.0031, 48.0041, 48.0049, 48.0062];
const LNGS: [f64; 7] = [2.0, 2.0009, 2.0021, 2.0028, 2.0042, 2.0048, 2.0061];
const TIMES: [f64; 7] = [0.0, 10.0, 20.0, 35.0, 45.0, 55.0, 70.0];

fn config() -> SmoothConfig {
    SmoothConfig::new(SmoothMethod::KalmanCv, 0.002, 0.03)
}

#[test]
fn smoothing_solves_the_constant_velocity_least_squares_problem() {
    let (lats, lngs) =
        smooth_trajectory_presorted_impl(&LATS, &LNGS, &TIMES, &[7], &config()).unwrap();
    let cos = (LATS.iter().sum::<f64>() / 7.0).to_radians().cos();
    let x: Vec<f64> = LNGS
        .iter()
        .map(|v| RADIUS_KM * v.to_radians() * cos)
        .collect();
    let y: Vec<f64> = LATS.iter().map(|v| RADIUS_KM * v.to_radians()).collect();
    let (q, r) = (0.002 * 0.002, 0.03 * 0.03);
    let x = least_squares(&x, &TIMES, q, r);
    let y = least_squares(&y, &TIMES, q, r);
    for i in 0..7 {
        close(lngs[i], (x[i] / (RADIUS_KM * cos)).to_degrees());
        close(lats[i], (y[i] / RADIUS_KM).to_degrees());
    }
    // The smoother did move the points.
    assert!((0..7).any(|i| (lats[i] - LATS[i]).abs() > 1e-5));
}

#[test]
fn indexed_smoothing_keeps_row_order_and_marks_unusable_rows() {
    // Two users interleaved with a NaN row and a masked row.
    let mut lats = vec![f64::NAN; 11];
    let mut lngs = vec![0.0; 11];
    let mut times = vec![0.0; 11];
    let rows = [9, 1, 4, 0, 7, 2, 10];
    for (i, &row) in rows.iter().enumerate() {
        (lats[row], lngs[row], times[row]) = (LATS[i], LNGS[i], TIMES[i]);
    }
    (lats[3], times[3]) = (10.0, 1.0);
    (lats[5], times[5]) = (50.0, 30.0);
    (lats[8], times[8]) = (20.0, 0.0);
    let mut mask = vec![true; 11];
    mask[5] = false;
    let indices = [9, 1, 4, 6, 0, 5, 7, 2, 10, 8, 3];
    let out = smooth_trajectory_indexed_impl(
        &lats,
        &lngs,
        &times,
        &indices,
        &[9, 11],
        Some(&mask),
        &config(),
    )
    .unwrap();
    let clean = smooth_trajectory_presorted_impl(&LATS, &LNGS, &TIMES, &[7], &config()).unwrap();
    close_all(&rows.map(|r| out.0[r]), &clean.0);
    close_all(&rows.map(|r| out.1[r]), &clean.1);
    assert!(out.0[5].is_nan() && out.0[6].is_nan() && out.1[6].is_nan());
    // The second user is smoothed separately; its two points stay near themselves.
    assert!((out.0[8] - 20.0).abs() < 0.1 && (out.0[3] - 10.0).abs() < 0.1);
}

#[test]
fn single_points_are_unchanged_and_names_are_checked() {
    let out = smooth_trajectory_presorted_impl(&[1.0], &[2.0], &[0.0], &[0, 1], &config());
    assert_eq!(out.unwrap(), (vec![1.0], vec![2.0]));
    assert_eq!("kalman_cv".parse(), Ok(SmoothMethod::KalmanCv));
    assert!("kalman".parse::<SmoothMethod>().is_err());
    assert!(smooth_trajectory_presorted_impl::<f64>(&[1.0], &[2.0], &[], &[1], &config()).is_err());
}

#[test]
fn each_user_is_smoothed_on_their_own() {
    let lats = [LATS, LATS].concat();
    let lngs = [LNGS, LNGS].concat();
    let times = [TIMES, TIMES].concat();
    let both =
        smooth_trajectory_presorted_impl(&lats, &lngs, &times, &[7, 7, 14], &config()).unwrap();
    let alone = smooth_trajectory_presorted_impl(&LATS, &LNGS, &TIMES, &[7], &config()).unwrap();
    assert_eq!(both.0, [alone.0.clone(), alone.0].concat());
    assert_eq!(both.1, [alone.1.clone(), alone.1].concat());
}
