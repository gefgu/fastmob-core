//! Distances between two trajectories, checked by trying every matching.

use fastmob_core::models::distance::model_distance_matrix_impl;
use fastmob_core::trajectory::distance::*;
use rand::Rng;

use crate::common::{close, close_all, distance_km, rng};

type Point = (f64, f64);

/// Best value over all monotone matchings from the first pair to the last: every matching's
/// costs are folded with `add`, and the smallest result is kept.
fn warp(a: &[Point], b: &[Point], add: fn(f64, f64) -> f64) -> f64 {
    let here = distance_km(a[0], b[0]);
    let mut steps = Vec::new();
    if a.len() > 1 {
        steps.push(warp(&a[1..], b, add));
    }
    if b.len() > 1 {
        steps.push(warp(a, &b[1..], add));
    }
    if a.len() > 1 && b.len() > 1 {
        steps.push(warp(&a[1..], &b[1..], add));
    }
    match steps.into_iter().reduce(f64::min) {
        Some(rest) => add(here, rest),
        None => here,
    }
}

/// Longest common subsequence, matching points within `epsilon` km.
fn common(a: &[Point], b: &[Point], epsilon: f64) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    if distance_km(a[0], b[0]) <= epsilon {
        1 + common(&a[1..], &b[1..], epsilon)
    } else {
        common(&a[1..], b, epsilon).max(common(a, &b[1..], epsilon))
    }
}

fn hausdorff(a: &[Point], b: &[Point]) -> f64 {
    let directed = |from: &[Point], to: &[Point]| {
        from.iter()
            .map(|&p| {
                to.iter()
                    .map(|&q| distance_km(p, q))
                    .fold(f64::MAX, f64::min)
            })
            .fold(0.0, f64::max)
    };
    directed(a, b).max(directed(b, a))
}

#[test]
fn distances_match_exhaustive_search() {
    let mut rng = rng(3);
    let mut points = |n: usize| -> Vec<Point> {
        (0..n)
            .map(|_| (rng.gen_range(0.0..0.05), rng.gen_range(0.0..0.05)))
            .collect()
    };
    for (n, m) in [(1, 1), (1, 5), (5, 1), (4, 6), (6, 5)] {
        let (a, b) = (points(n), points(m));
        let (la, lo): (Vec<f64>, Vec<f64>) = a.iter().copied().unzip();
        let (lb, lp): (Vec<f64>, Vec<f64>) = b.iter().copied().unzip();
        close(
            dtw_distance_impl(&la, &lo, &lb, &lp).unwrap(),
            warp(&a, &b, |x, y| x + y),
        );
        close(
            frechet_distance_impl(&la, &lo, &lb, &lp).unwrap(),
            warp(&a, &b, f64::max),
        );
        close(
            hausdorff_distance_impl(&la, &lo, &lb, &lp).unwrap(),
            hausdorff(&a, &b),
        );
        for epsilon in [0.0, 2.0, 100.0] {
            close(
                lcss_similarity_impl(&la, &lo, &lb, &lp, epsilon).unwrap(),
                common(&a, &b, epsilon) as f64 / n.min(m) as f64,
            );
        }
    }
}

#[test]
fn sequences_must_be_well_formed_and_non_empty() {
    let one = [0.0];
    let none: [f64; 0] = [];
    for metric in [
        dtw_distance_impl,
        frechet_distance_impl,
        hausdorff_distance_impl,
    ] {
        assert!(metric(&one, &none, &one, &one).is_err());
        assert!(metric(&one, &one, &one, &none).is_err());
        assert!(metric(&none, &none, &one, &one).is_err());
        assert!(metric(&one, &one, &none, &none).is_err());
    }
    assert!(lcss_similarity_impl(&none, &none, &one, &one, 1.0).is_err());
    assert!(lcss_similarity_impl(&one, &one, &one, &one, -1.0).is_err());
}

#[test]
fn the_distance_matrix_is_row_major_with_a_zero_diagonal() {
    let points = [(0.0, 0.0), (1.0, 0.0), (0.0, 2.0)];
    let (lats, lngs): (Vec<f64>, Vec<f64>) = points.iter().copied().unzip();
    let expected: Vec<f64> = points
        .iter()
        .flat_map(|&a| points.iter().map(move |&b| distance_km(a, b)))
        .collect();
    close_all(
        &model_distance_matrix_impl(&lats, &lngs).unwrap(),
        &expected,
    );
    assert!(model_distance_matrix_impl(&lats, &lngs[..2]).is_err());
}
