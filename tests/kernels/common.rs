//! References and data shared by the test modules.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

const RADIUS_KM: f64 = 6_371.008_8;

/// Haversine distance written out from the formula, independent of the crate and of `geo`.
pub fn distance_km(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (lat1, lat2) = (a.0.to_radians(), b.0.to_radians());
    let dlat = lat2 - lat1;
    let dlng = (b.1 - a.1).to_radians();
    let h = (dlat / 2.0).sin().powi(2) + lat1.cos() * lat2.cos() * (dlng / 2.0).sin().powi(2);
    2.0 * RADIUS_KM * h.sqrt().min(1.0).asin()
}

/// Great-circle degrees of latitude in km: moving only north, distance is linear in this.
pub const KM_PER_DEGREE: f64 = RADIUS_KM * std::f64::consts::PI / 180.0;

#[track_caller]
pub fn close(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "expected NaN, got {actual}");
        return;
    }
    let tolerance = 1e-7 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[track_caller]
pub fn close_all(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
    for (&a, &e) in actual.iter().zip(expected) {
        close(a, e);
    }
}

pub fn rng(seed: u64) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(seed)
}

/// Several users' rows, shuffled together, with some rows unusable.
pub struct Trips {
    pub lats: Vec<f64>,
    pub lngs: Vec<f64>,
    pub times: Vec<f64>,
    pub valid: Vec<bool>,
    /// Row numbers grouped by user, each user in time order.
    pub indices: Vec<usize>,
    /// Cumulative end of each user in `indices`.
    pub ends: Vec<usize>,
}

impl Trips {
    /// Users with 0, 1, 2, 3 (all unusable), 40, 25 and 60 rows. Coordinates come from a small
    /// grid, so locations repeat.
    pub fn random() -> Self {
        let mut rng = rng(7);
        let sizes = [0usize, 1, 2, 3, 40, 25, 60];
        let n: usize = sizes.iter().sum();
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, rng.gen_range(0..=i));
        }
        let mut trips = Trips {
            lats: vec![0.0; n],
            lngs: vec![0.0; n],
            times: vec![0.0; n],
            valid: vec![true; n],
            indices: order,
            ends: Vec::new(),
        };
        let mut start = 0;
        for (user, &size) in sizes.iter().enumerate() {
            let mut time = 1000.0 * user as f64;
            for &row in &trips.indices[start..start + size] {
                time += rng.gen_range(1..100) as f64;
                trips.times[row] = time;
                trips.lats[row] = 48.0 + 0.01 * rng.gen_range(0..4) as f64;
                trips.lngs[row] = 2.0 + 0.01 * rng.gen_range(0..4) as f64;
                if user == 3 || (user > 3 && rng.gen_bool(0.1)) {
                    match rng.gen_range(0..3) {
                        0 => trips.lats[row] = f64::NAN,
                        1 => trips.lngs[row] = f64::INFINITY,
                        _ => trips.valid[row] = false,
                    }
                }
            }
            start += size;
            trips.ends.push(start);
        }
        trips
    }

    /// The same data with every row usable and rows already in `indices` order.
    pub fn presorted() -> Self {
        let mut trips = Self::random();
        for row in 0..trips.lats.len() {
            if !trips.lats[row].is_finite() {
                trips.lats[row] = 48.05;
            }
            if !trips.lngs[row].is_finite() {
                trips.lngs[row] = 2.05;
            }
        }
        let gather = |values: &[f64]| trips.indices.iter().map(|&i| values[i]).collect();
        let (lats, lngs, times) = (
            gather(&trips.lats),
            gather(&trips.lngs),
            gather(&trips.times),
        );
        Trips {
            lats,
            lngs,
            times,
            valid: vec![true; trips.lats.len()],
            indices: (0..trips.lats.len()).collect(),
            ends: trips.ends,
        }
    }

    pub fn users(&self) -> usize {
        self.ends.len()
    }

    /// All rows of a user, in order.
    pub fn rows(&self, user: usize) -> &[usize] {
        let start = if user == 0 { 0 } else { self.ends[user - 1] };
        &self.indices[start..self.ends[user]]
    }

    /// The rows of a user that are not masked and have finite coordinates.
    pub fn usable(&self, user: usize) -> Vec<usize> {
        self.rows(user)
            .iter()
            .copied()
            .filter(|&i| self.valid[i] && self.lats[i].is_finite() && self.lngs[i].is_finite())
            .collect()
    }

    pub fn point(&self, row: usize) -> (f64, f64) {
        (self.lats[row], self.lngs[row])
    }

    /// Distances between consecutive rows of the list.
    pub fn steps(&self, rows: &[usize]) -> Vec<f64> {
        rows.windows(2)
            .map(|w| distance_km(self.point(w[0]), self.point(w[1])))
            .collect()
    }

    /// `(start, end)` of every user in presorted data.
    pub fn ranges(&self) -> Vec<(usize, usize)> {
        let mut start = 0;
        self.ends
            .iter()
            .map(|&end| {
                let range = (start, end);
                start = end;
                range
            })
            .collect()
    }
}

/// Solves `a x = b` by Gaussian elimination with partial pivoting.
pub fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            let pivot_row = a[col].clone();
            for (value, pivot) in a[row].iter_mut().zip(pivot_row).skip(col) {
                *value -= factor * pivot;
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x
}
