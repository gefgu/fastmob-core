//! SIMD version of the AngleChange kernel, with output identical to the scalar one.
//!
//! The scalar kernel spends nearly all of its time in libm (`sin`, `cos`, `atan2`, `asin`).
//! Here a SIMD pass computes every pair's heading as a unit vector `(sin, cos)` with a
//! polynomial `sin`/`cos`, which is not bit-identical to libm. Those vectors therefore only
//! decide comparisons they cannot get wrong:
//!
//! * `angular_difference(comp, dir) >= min_angle` becomes `dot(comp, dir) <= cos(min_angle)`.
//!   Each vector carries a bound on its angle error, and `cos` is 1-Lipschitz, so when the dot
//!   product is farther from the threshold than the summed bounds the answer is certain.
//!   Otherwise the scan recomputes both headings with `bearing_deg`, exactly like the scalar
//!   kernel.
//! * Pairs the fast path does not cover (non-finite or out-of-range coordinates, long steps)
//!   get an infinite bound, so they always take that exact path, including the speed test.
//!
//! This kernel is only used when `min_speed_kmh <= 0`: then every finite, short step passes the
//! speed filter, so no speed has to be computed. See `angle_change_segment_ids`.

#[cfg(test)]
use super::angle_change::angle_change_segment_ids_scalar;
use crate::utils::angle::{angular_difference, bearing_deg};
use crate::utils::haversine::haversine_km;
use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Pairs per block; keeps every buffer in L1.
const BLK: usize = 512;
/// Extra buffer slots so full-width vector loads/stores past the block end stay in bounds.
const PAD: usize = 16;
const D2R: f64 = core::f64::consts::PI / 180.0;
/// Bound on the absolute error of the unnormalised `(x, y)` heading vector. The measured
/// error is ~1e-15 (see `vector_error_is_far_below_the_bound`).
const C_ABS: f64 = 1e-13;
/// Rounding slack for the dot product, the normalisation and the degree conversion.
const SLACK: f64 = 1e-12;

/// Taylor coefficients of `sin`/`cos` in `z = r^2`: `(-1)^k / (2k + first_power)!`.
/// With `r <= pi/4`, 8 terms for sin and 9 for cos leave an error below 1e-16.
const fn taylor<const N: usize>(first_power: usize) -> [f64; N] {
    let mut out = [0.0; N];
    let mut k = 0;
    while k < N {
        let mut factorial = 1.0;
        let mut i = 2;
        while i <= 2 * k + first_power {
            factorial *= i as f64;
            i += 1;
        }
        out[k] = if k % 2 == 0 {
            1.0 / factorial
        } else {
            -1.0 / factorial
        };
        k += 1;
    }
    out
}
const SIN_COEF: [f64; 8] = taylor::<8>(1);
const COS_COEF: [f64; 9] = taylor::<9>(0);

#[simd]
fn horner<S: Simd>(simd: S, z: S::f64s, coef: &[f64]) -> S::f64s {
    let mut p = S::f64s::splat(simd, coef[coef.len() - 1]);
    for &c in coef.iter().rev().skip(1) {
        p = p.mul_add(z, c);
    }
    p
}

/// `(sin x, cos x)` for `|x| < 7`: reduce to `r` in `[-pi/4, pi/4]`, evaluate both Taylor
/// series, then rotate by the quadrant.
#[simd]
fn sincos<S: Simd>(simd: S, x: S::f64s) -> (S::f64s, S::f64s) {
    let n = (x * core::f64::consts::FRAC_2_PI).round_ties_even();
    let r = x - n * core::f64::consts::FRAC_PI_2;
    let z = r * r;
    let s = r * horner(simd, z, &SIN_COEF);
    let c = horner(simd, z, &COS_COEF);
    let quadrant = n - (n * 0.25).floor() * 4.0; // n mod 4, in {0, 1, 2, 3}
    let is = |q: f64| quadrant.simd_eq(S::f64s::splat(simd, q));
    let sin = is(0.0).select(s, is(1.0).select(c, is(2.0).select(-s, -c)));
    let cos = is(0.0).select(c, is(1.0).select(-s, is(2.0).select(-c, s)));
    (sin, cos)
}

struct Bufs {
    la: [f64; BLK + 1 + PAD],
    lo: [f64; BLK + 1 + PAD],
    sin_lat: [f64; BLK + 1 + PAD],
    cos_lat: [f64; BLK + 1 + PAD],
    ux: [f64; BLK + PAD],
    uy: [f64; BLK + PAD],
    /// Bound on the heading's angle error; `INFINITY` marks a pair that needs the exact path.
    err: [f64; BLK + PAD],
}

impl Bufs {
    fn new() -> Self {
        Bufs {
            la: [0.0; BLK + 1 + PAD],
            lo: [0.0; BLK + 1 + PAD],
            sin_lat: [0.0; BLK + 1 + PAD],
            cos_lat: [0.0; BLK + 1 + PAD],
            ux: [0.0; BLK + PAD],
            uy: [0.0; BLK + PAD],
            err: [0.0; BLK + PAD],
        }
    }
}

/// Heading unit vector and error bound for the `m` pairs formed by the `m + 1` points in
/// `b.la` / `b.lo`. Results land in `b.ux` / `b.uy` / `b.err`.
#[simd]
fn block_pass<S: Simd>(simd: S, m: usize, b: &mut Bufs) {
    let l = S::f64s::LEN;
    // sin/cos of every latitude once; each point belongs to two pairs.
    let mut k = 0;
    while k <= m {
        let (s, c) = sincos(simd, S::f64s::from_slice(simd, &b.la[k..k + l]) * D2R);
        s.store_slice(&mut b.sin_lat[k..k + l]);
        c.store_slice(&mut b.cos_lat[k..k + l]);
        k += l;
    }
    let zero = S::f64s::splat(simd, 0.0);
    let one = S::f64s::splat(simd, 1.0);
    let mut k = 0;
    while k < m {
        let la1 = S::f64s::from_slice(simd, &b.la[k..k + l]);
        let la2 = S::f64s::from_slice(simd, &b.la[k + 1..k + 1 + l]);
        let lo1 = S::f64s::from_slice(simd, &b.lo[k..k + l]);
        let lo2 = S::f64s::from_slice(simd, &b.lo[k + 1..k + 1 + l]);
        let s1 = S::f64s::from_slice(simd, &b.sin_lat[k..k + l]);
        let s2 = S::f64s::from_slice(simd, &b.sin_lat[k + 1..k + 1 + l]);
        let c1 = S::f64s::from_slice(simd, &b.cos_lat[k..k + l]);
        let c2 = S::f64s::from_slice(simd, &b.cos_lat[k + 1..k + 1 + l]);

        // sin(dl) and cos(dl) from the half angle, so |argument| stays small.
        let half_dlat = (la2 - la1) * (D2R * 0.5);
        let half_dlng = (lo2 - lo1) * (D2R * 0.5);
        let (sh, ch) = sincos(simd, half_dlng);
        let x = (sh * ch * 2.0) * c2;
        let y = c1 * s2 - s1 * c2 * (one - sh * sh * 2.0);
        let inv = one / (x * x + y * y).sqrt();

        // Covered pairs: finite, latitudes in range, and a short step (half-angle^2 < 0.5), which
        // also keeps the haversine term below 1 so the exact speed can never be NaN.
        let short = (half_dlat * half_dlat + half_dlng * half_dlng).simd_lt(0.5);
        let in_range = la1.abs().simd_le(90.0) & la2.abs().simd_le(90.0);
        let covered = short & in_range;
        // Identical points: the scalar kernel gets exactly atan2(+0, +0) = 0 degrees.
        let same = la1.simd_eq(la2) & lo1.simd_eq(lo2);

        same.select(zero, x * inv).store_slice(&mut b.ux[k..k + l]);
        same.select(one, y * inv).store_slice(&mut b.uy[k..k + l]);
        let bound = covered.select(inv * C_ABS, S::f64s::splat(simd, f64::INFINITY));
        same.select(zero, bound).store_slice(&mut b.err[k..k + l]);
        k += l;
    }
}

pub(super) fn angle_change_segment_ids_simd(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    min_angle_deg: f64,
) -> Vec<u32> {
    let n = lats.len();
    let level = Level::new();
    let mut out = vec![0u32; n];
    let mut b = Bufs::new();
    let cos_threshold = (min_angle_deg * D2R).cos();
    let heading = |i: usize| bearing_deg(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
    let unit = |deg: f64| ((deg * D2R).sin(), (deg * D2R).cos());

    // Reference heading: its unit vector, error bound, and the pair (index of its second point)
    // it came from, so the exact value can be recomputed on demand.
    let (mut cx, mut cy) = unit(heading(1));
    let (mut c_err, mut c_pair) = (0.0f64, 1usize);
    let mut group = 0u32;

    let mut start = 1;
    while start < n {
        let end = (start + BLK).min(n);
        let m = end - start;
        b.la[..=m].copy_from_slice(&lats[start - 1..end]);
        b.lo[..=m].copy_from_slice(&lngs[start - 1..end]);
        dispatch!(level, simd => block_pass(simd, m, &mut b));

        for k in 0..m {
            let i = start + k;
            let mut turned = None; // Some((x, y, err)) of the new reference heading
            if b.err[k].is_infinite() {
                // Not covered by the fast path: do exactly what the scalar kernel does.
                let dt = times[i] - times[i - 1];
                let dist = haversine_km(lats[i - 1], lngs[i - 1], lats[i], lngs[i]);
                let speed = if dt > 0.0 { dist / dt * 3600.0 } else { 0.0 };
                if speed >= 0.0 {
                    let dir = heading(i);
                    if angular_difference(heading(c_pair), dir) >= min_angle_deg {
                        let (x, y) = unit(dir);
                        turned = Some((x, y, 0.0));
                    }
                }
            } else {
                let dot = cx * b.ux[k] + cy * b.uy[k];
                let band = c_err + b.err[k] + SLACK;
                if dot < cos_threshold - band {
                    turned = Some((b.ux[k], b.uy[k], b.err[k]));
                } else if !(dot > cos_threshold + band) {
                    // Too close to call (or NaN): decide exactly like the scalar kernel.
                    let dir = heading(i);
                    if angular_difference(heading(c_pair), dir) >= min_angle_deg {
                        let (x, y) = unit(dir);
                        turned = Some((x, y, 0.0));
                    }
                }
            }
            if let Some((x, y, err)) = turned {
                (cx, cy, c_err, c_pair) = (x, y, err, i);
                group += 1;
            }
            out[i] = group;
        }
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    type Track = (Vec<f64>, Vec<f64>, Vec<f64>);

    fn assert_same(track: &Track, min_angle: f64, what: &str) {
        let (la, lo, t) = track;
        let expected = angle_change_segment_ids_scalar(la, lo, t, min_angle, 0.0);
        let got = super::super::angle_change::angle_change_segment_ids(la, lo, t, min_angle, 0.0);
        assert_eq!(got, expected, "{what}, min_angle={min_angle}");
    }

    fn check_all_angles(track: &Track, what: &str) {
        for angle in [0.5, 20.0, 45.0, 90.0, 135.0, 179.999, 180.0] {
            assert_same(track, angle, what);
        }
    }

    /// Random walk with GPS-like 1e-6 degree rounding, stops and duplicate points.
    fn walk(seed: u64, n: usize, lat0: f64, lon0: f64, step: f64) -> Track {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let (mut la, mut lo, mut t) = (vec![], vec![], vec![]);
        let (mut lat, mut lon, mut time) = (lat0, lon0, 1.7e9);
        let mut heading: f64 = rng.gen_range(0.0..360.0);
        for _ in 0..n {
            if rng.gen_bool(0.05) {
                heading = rng.gen_range(0.0..360.0);
            } else {
                heading += rng.gen_range(-8.0..8.0);
            }
            if !rng.gen_bool(0.15) {
                let d = rng.gen_range(0.0..step);
                lat += d * heading.to_radians().cos();
                lon += d * heading.to_radians().sin() / lat.to_radians().cos().max(1e-3);
            }
            time += rng.gen_range(0.0..30.0_f64).floor();
            la.push((lat * 1e6).round() / 1e6);
            lo.push((lon * 1e6).round() / 1e6);
            t.push(time);
        }
        (la, lo, t)
    }

    #[test]
    fn gps_like_walks_match_scalar() {
        for (seed, step) in [(1, 1e-4), (2, 1e-5), (3, 1e-3), (4, 5e-2)] {
            check_all_angles(&walk(seed, 6000, 39.9, 116.4, step), "walk");
        }
    }

    #[test]
    fn grid_ties_and_exact_turns_match_scalar() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
        let la: Vec<f64> = (0..4000)
            .map(|_| rng.gen_range(-3..4) as f64 * 0.001 + 10.0)
            .collect();
        let lo: Vec<f64> = (0..4000)
            .map(|_| rng.gen_range(-3..4) as f64 * 0.001)
            .collect();
        let t: Vec<f64> = (0..4000).map(|i| i as f64).collect();
        check_all_angles(&(la, lo, t), "grid");
    }

    #[test]
    fn extreme_geometry_matches_scalar() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(6);
        let n = 3000;
        let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
        // antimeridian crossings
        let mut lon: f64 = 179.999;
        let lo: Vec<f64> = (0..n)
            .map(|_| {
                lon += rng.gen_range(-1e-3..1e-3);
                (lon + 180.0).rem_euclid(360.0) - 180.0
            })
            .collect();
        let la: Vec<f64> = (0..n).map(|_| rng.gen_range(-1e-3..1e-3)).collect();
        check_all_angles(&(la, lo, t.clone()), "antimeridian");
        // poles, including exactly +-90
        let la: Vec<f64> = (0..n)
            .map(|_| {
                if rng.gen_bool(0.1) {
                    90.0
                } else {
                    89.9999 + rng.gen_range(-1e-4..1e-4)
                }
            })
            .collect();
        let lo: Vec<f64> = (0..n).map(|_| rng.gen_range(-180.0..180.0)).collect();
        check_all_angles(&(la, lo, t.clone()), "poles");
        // near-antipodal jumps mixed with tiny jitter
        let la: Vec<f64> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    45.0 + rng.gen_range(-1e-9..1e-9)
                } else {
                    -45.0
                }
            })
            .collect();
        let lo: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 7.0 } else { -173.0 })
            .collect();
        check_all_angles(&(la, lo, t.clone()), "antipodal");
        // coordinates outside the valid range
        let la: Vec<f64> = (0..n).map(|_| rng.gen_range(-200.0..200.0)).collect();
        let lo: Vec<f64> = (0..n).map(|_| rng.gen_range(-1000.0..1000.0)).collect();
        check_all_angles(&(la, lo, t), "out of range");
    }

    #[test]
    fn nan_and_odd_times_match_scalar() {
        let mut track = walk(7, 4000, 50.0, 8.0, 1e-4);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(8);
        for i in 0..track.0.len() {
            if rng.gen_bool(0.01) {
                track.0[i] = f64::NAN;
            }
            if rng.gen_bool(0.01) {
                track.1[i] = f64::NAN;
            }
            match rng.gen_range(0..40) {
                0 => track.2[i] = f64::NAN,
                1 => track.2[i] = f64::INFINITY,
                2 => track.2[i] -= 1e7,
                _ => {}
            }
        }
        check_all_angles(&track, "nan and odd times");
    }

    #[test]
    fn parameters_outside_the_fast_path_match_scalar() {
        let track = walk(9, 3000, 40.0, 10.0, 1e-4);
        let (la, lo, t) = &track;
        for (angle, speed) in [
            (0.0, 0.0),
            (-5.0, 0.0),
            (181.0, 0.0),
            (f64::NAN, 0.0),
            (f64::INFINITY, 0.0),
            (45.0, -1.0),
            (45.0, 5.0),
            (45.0, f64::NAN),
        ] {
            let expected = angle_change_segment_ids_scalar(la, lo, t, angle, speed);
            let got = super::super::angle_change::angle_change_segment_ids(la, lo, t, angle, speed);
            assert_eq!(got, expected, "angle={angle} speed={speed}");
        }
    }

    #[test]
    fn short_inputs_match_scalar() {
        for n in 0..6 {
            let track = walk(10, n, 40.0, 10.0, 1e-3);
            assert_same(&track, 45.0, "short");
        }
    }

    /// The error bound the exactness argument relies on: |(x, y) - (x, y)_libm| <= C_ABS.
    #[test]
    fn vector_error_is_far_below_the_bound() {
        let (la, lo, _) = walk(11, BLK, 39.9, 116.4, 1e-4);
        let mut b = Bufs::new();
        let m = BLK - 1;
        b.la[..=m].copy_from_slice(&la[..=m]);
        b.lo[..=m].copy_from_slice(&lo[..=m]);
        dispatch!(Level::new(), simd => block_pass(simd, m, &mut b));
        let mut worst = 0.0f64;
        for k in 0..m {
            if b.err[k] == 0.0 || b.err[k].is_infinite() {
                continue;
            }
            let reference = bearing_deg(la[k], lo[k], la[k + 1], lo[k + 1]) * D2R;
            let mut diff =
                (b.ux[k].atan2(b.uy[k]) - reference).abs() % (2.0 * core::f64::consts::PI);
            diff = diff.min(2.0 * core::f64::consts::PI - diff);
            // err = C_ABS / r, so diff * C_ABS / err = diff * r
            worst = worst.max(diff * C_ABS / b.err[k]);
        }
        assert!(
            worst < C_ABS / 10.0,
            "measured {worst:e} vs bound {C_ABS:e}"
        );
    }
}
