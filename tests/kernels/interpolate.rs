//! Gap filling and position queries.

use fastmob_core::trajectory::interpolate::*;
use fastmob_core::trajectory::interpolate_at::*;

use crate::common::{Trips, close, close_all, distance_km, solve};

fn config(method: InterpolationMethod, rate: f64) -> InterpolationConfig {
    InterpolationConfig::new(method, rate, 1.0e6, 0.0, 0)
}

/// `(lats, lngs, times)` of one presorted user.
fn fill(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    config: &InterpolationConfig,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (lats, lngs, times, _) =
        interpolate_trajectory_presorted_impl(lats, lngs, times, &[lats.len()], config).unwrap();
    (lats, lngs, times)
}

#[test]
fn method_names_are_parsed() {
    use InterpolationMethod::*;
    for (name, method) in [
        ("linear", Linear),
        ("cubic_spline", CubicSpline),
        ("kinematic", Kinematic),
        ("random_walk", RandomWalk),
    ] {
        assert_eq!(name.parse::<InterpolationMethod>(), Ok(method));
    }
    assert!("spline".parse::<InterpolationMethod>().is_err());
    assert_eq!("linear".parse(), Ok(PositionQueryMethod::Linear));
    assert_eq!("nearest".parse(), Ok(PositionQueryMethod::Nearest));
    assert!("cubic".parse::<PositionQueryMethod>().is_err());
}

#[test]
fn one_point_is_added_to_each_gap_longer_than_the_sampling_rate() {
    let lats = [0.0, 4.0, 5.0, 6.0];
    let lngs = [0.0, 8.0, 8.0, 10.0];
    // Gaps of 40 s, exactly 10 s, and 25 s.
    let times = [0.0, 40.0, 50.0, 75.0];
    let linear = config(InterpolationMethod::Linear, 10.0);
    let (la, ln, t) = fill(&lats, &lngs, &times, &linear);
    assert_eq!(t, [0.0, 10.0, 40.0, 50.0, 60.0, 75.0]);
    close_all(&la, &[0.0, 1.0, 4.0, 5.0, 5.4, 6.0]);
    close_all(&ln, &[0.0, 2.0, 8.0, 8.0, 8.8, 10.0]);
}

#[test]
fn users_are_filled_independently_and_bad_rows_are_dropped_first() {
    // Row order is scrambled; the NaN row and the masked row must not count.
    let lats = [2.0, 0.0, f64::NAN, 7.0, 9.0];
    let lngs = [2.0, 0.0, 0.0, 7.0, 9.0];
    let times = [20.0, 0.0, 10.0, 100.0, 5.0];
    let linear = config(InterpolationMethod::Linear, 5.0);
    let mask = [true, true, true, true, false];
    let (la, ln, t, users) = interpolate_trajectory_indexed_impl(
        &lats,
        &lngs,
        &times,
        &[1, 4, 2, 0, 3],
        &[4, 4, 5],
        Some(&mask),
        &linear,
    )
    .unwrap();
    assert_eq!(t, [0.0, 5.0, 20.0, 100.0]);
    close_all(&la, &[0.0, 0.5, 2.0, 7.0]);
    close_all(&ln, &[0.0, 0.5, 2.0, 7.0]);
    assert_eq!(users, [0, 0, 0, 2]);
    assert!(
        interpolate_trajectory_presorted_impl(&lats, &lngs, &times[..1], &[5], &linear).is_err()
    );
}

/// Natural cubic spline value at `query`, from the dense second-derivative equations.
fn natural_spline(t: &[f64], y: &[f64], query: f64) -> f64 {
    let n = t.len();
    let h: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let mut a = vec![vec![0.0; n]; n];
    let mut b = vec![0.0; n];
    (a[0][0], a[n - 1][n - 1]) = (1.0, 1.0);
    for i in 1..n - 1 {
        a[i][i - 1] = h[i - 1];
        a[i][i] = 2.0 * (h[i - 1] + h[i]);
        a[i][i + 1] = h[i];
        b[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }
    let m = solve(a, b);
    let i = (0..n - 1).find(|&i| query <= t[i + 1]).unwrap();
    let (before, after) = (query - t[i], t[i + 1] - query);
    (m[i] * after.powi(3) + m[i + 1] * before.powi(3)) / (6.0 * h[i])
        + (y[i] / h[i] - m[i] * h[i] / 6.0) * after
        + (y[i + 1] / h[i] - m[i + 1] * h[i] / 6.0) * before
}

#[test]
fn cubic_spline_is_the_natural_spline_through_the_points() {
    let times = [0.0, 30.0, 40.0, 90.0, 120.0, 180.0];
    let lats = [48.0, 48.01, 48.0, 48.02, 48.015, 48.03];
    let lngs = [2.0, 2.02, 2.05, 2.04, 2.01, 2.0];
    let (la, ln, t) = fill(
        &lats,
        &lngs,
        &times,
        &config(InterpolationMethod::CubicSpline, 7.0),
    );
    assert_eq!(t.len(), 11);
    for (i, &time) in t.iter().enumerate() {
        close(la[i], natural_spline(&times, &lats, time));
        close(ln[i], natural_spline(&times, &lngs, time));
    }
}

#[test]
fn cubic_spline_needs_four_distinct_times() {
    let linear = config(InterpolationMethod::Linear, 1.0);
    let cubic = config(InterpolationMethod::CubicSpline, 1.0);
    let lats = [0.0, 1.0, 1.5, 9.0];
    let three = fill(&lats[..3], &lats[..3], &[0.0, 10.0, 20.0], &cubic);
    assert_eq!(
        three,
        fill(&lats[..3], &lats[..3], &[0.0, 10.0, 20.0], &linear)
    );
    let repeated = [0.0, 10.0, 10.0, 20.0];
    assert_eq!(
        fill(&lats, &lats, &repeated, &cubic),
        fill(&lats, &lats, &repeated, &linear)
    );
    // Short tracks come back unchanged.
    assert_eq!(
        fill(&[3.0], &[4.0], &[5.0], &cubic),
        (vec![3.0], vec![4.0], vec![5.0])
    );
    assert_eq!(fill(&[], &[], &[], &cubic), Default::default());
}

#[test]
fn kinematic_starts_with_the_velocity_of_the_previous_step() {
    // Cubic with x(0) = x0, x'(0) = v0, x(u) = x1 and x'(u) = (x1 - x0) / u. At u/2 it equals
    // x0 + v0 u/2 + 3 D / 8 with D = x1 - x0 - v0 u.
    let lats = [0.0, 0.010, 0.012];
    let lngs = [0.0, 0.000, 0.000];
    let times = [0.0, 100.0, 300.0];
    let (la, _, t) = fill(
        &lats,
        &lngs,
        &times,
        &config(InterpolationMethod::Kinematic, 100.0),
    );
    assert_eq!(t, [0.0, 100.0, 200.0, 300.0]);
    let (v0, u) = (0.0001, 200.0);
    let d = 0.012 - 0.010 - v0 * u;
    close(la[2], 0.010 + v0 * u / 2.0 + 3.0 * d / 8.0);
    // The first gap has no earlier step, so it is linear.
    let (la, _, _) = fill(
        &lats,
        &lngs,
        &times,
        &config(InterpolationMethod::Kinematic, 50.0),
    );
    close(la[1], 0.005);
}

#[test]
fn kinematic_falls_back_to_linear_above_the_speed_limit() {
    let (lats, lngs) = ([0.0, 0.01, 0.012], [0.0; 3]);
    let times = [0.0, 100.0, 300.0];
    let mut slow = config(InterpolationMethod::Kinematic, 100.0);
    slow.max_speed_kmh = 1.0;
    let (la, _, _) = fill(&lats, &lngs, &times, &slow);
    close(la[2], 0.011);
}

#[test]
fn random_walk_displaces_the_linear_point_by_a_seeded_half_normal_step() {
    let n = 2001;
    let lats = vec![10.0; n];
    let lngs = vec![20.0; n];
    let times: Vec<f64> = (0..n).map(|i| 100.0 * i as f64).collect();
    let mut walk = InterpolationConfig::new(InterpolationMethod::RandomWalk, 50.0, 0.0, 0.5, 11);
    let first = fill(&lats, &lngs, &times, &walk);
    assert_eq!(first, fill(&lats, &lngs, &times, &walk));
    let offsets: Vec<f64> = (1..first.0.len())
        .step_by(2)
        .map(|i| distance_km((10.0, 20.0), (first.0[i], first.1[i])))
        .collect();
    let mean = offsets.iter().sum::<f64>() / offsets.len() as f64;
    let expected = 0.5 * (2.0 / std::f64::consts::PI).sqrt();
    assert!((mean / expected - 1.0).abs() < 0.1, "{mean} vs {expected}");

    // User i uses seed + i.
    let (two_lats, two_lngs) = (lats.repeat(2), lngs.repeat(2));
    let two_times = times.repeat(2);
    let both =
        interpolate_trajectory_presorted_impl(&two_lats, &two_lngs, &two_times, &[n, 2 * n], &walk)
            .unwrap();
    walk.seed = 12;
    let second = fill(&lats, &lngs, &times, &walk);
    assert_ne!(first.0, second.0);
    assert_eq!(&both.0[first.0.len()..], second.0);

    walk.step_std_km = 0.0;
    assert!(
        fill(&lats, &lngs, &times, &walk)
            .0
            .iter()
            .all(|&x| x == 10.0)
    );
}

#[test]
fn positions_are_queried_between_the_recorded_points() {
    let lats = [0.0, 10.0, 20.0, 5.0];
    let lngs = [0.0, 100.0, 100.0, 5.0];
    let times = [0.0, 10.0, 30.0, 0.0];
    let queries = [-1.0, 0.0, 2.0, 5.0, 8.0, 10.0, 30.0, 31.0];
    // Two users: the first three rows, then one point.
    let query = |method| {
        interpolate_at_presorted_impl(&lats, &lngs, &times, &[3, 4], &queries, method).unwrap()
    };
    let nan = f64::NAN;
    let linear = query(PositionQueryMethod::Linear);
    let expected = [
        nan, 0.0, 2.0, 5.0, 8.0, 10.0, 20.0, nan, // user 0
        nan, 5.0, nan, nan, nan, nan, nan, nan, // user 1
    ];
    close_all(&linear.0, &expected);
    close(linear.1[3], 50.0);
    let valid: Vec<bool> = expected.iter().map(|x| !x.is_nan()).collect();
    assert_eq!(linear.2, valid);
    let nearest = query(PositionQueryMethod::Nearest);
    // A tie (t = 5) goes to the earlier point.
    close_all(&nearest.0[1..7], &[0.0, 0.0, 0.0, 10.0, 10.0, 20.0]);
    assert_eq!(nearest.2, valid);
}

#[test]
fn indexed_queries_skip_unusable_rows() {
    let trips = Trips::random();
    let queries: Vec<f64> = (0..20).map(|i| 500.0 * i as f64).collect();
    let indexed = interpolate_at_indexed_impl(
        &trips.lats,
        &trips.lngs,
        &trips.times,
        &trips.indices,
        &trips.ends,
        Some(&trips.valid),
        &queries,
        PositionQueryMethod::Linear,
    )
    .unwrap();
    assert_eq!(indexed.0.len(), trips.users() * queries.len());
    // The same users, with the unusable rows removed beforehand.
    let (mut lats, mut lngs, mut times, mut ends) = (vec![], vec![], vec![], vec![]);
    for user in 0..trips.users() {
        for row in trips.usable(user) {
            lats.push(trips.lats[row]);
            lngs.push(trips.lngs[row]);
            times.push(trips.times[row]);
        }
        ends.push(lats.len());
    }
    let clean = interpolate_at_presorted_impl(
        &lats,
        &lngs,
        &times,
        &ends,
        &queries,
        PositionQueryMethod::Linear,
    )
    .unwrap();
    assert_eq!(indexed.2, clean.2);
    assert_eq!(format!("{:?}", indexed.0), format!("{:?}", clean.0));
    assert_eq!(format!("{:?}", indexed.1), format!("{:?}", clean.1));
}

#[test]
fn a_long_user_is_filled_in_pieces_like_one_built_row_by_row() {
    use InterpolationMethod::*;
    // Longer than one piece, with gaps before rows on both sides of the cut.
    let n = 150_000;
    let lats: Vec<f64> = (0..n).map(|i| 40.0 + (i % 97) as f64 * 1e-4).collect();
    let lngs: Vec<f64> = (0..n).map(|i| 2.0 + (i % 89) as f64 * 1e-4).collect();
    let mut times = Vec::with_capacity(n);
    let mut clock = 0.0;
    for i in 0..n {
        clock += if i % 3 == 0 || i == 1 << 16 {
            30.0
        } else {
            5.0
        };
        times.push(clock);
    }
    for method in [Linear, CubicSpline, Kinematic, RandomWalk] {
        let config = InterpolationConfig::new(method, 10.0, 1.0e6, 0.01, 7);
        // The same user split over the indexed path, which fills each user in one go.
        let order: Vec<usize> = (0..n).collect();
        let whole =
            interpolate_trajectory_indexed_impl(&lats, &lngs, &times, &order, &[n], None, &config)
                .unwrap();
        let pieced =
            interpolate_trajectory_presorted_impl(&lats, &lngs, &times, &[n], &config).unwrap();
        assert!(pieced.0.len() > n);
        assert_eq!(pieced, whole, "{method:?}");
    }
}
