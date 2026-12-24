//! Maximum-likelihood fits of distance distributions.

use fastmob_core::measures::fitting::distance_distribution::*;

use crate::common::close;

/// `bins` geometric bins over `[1, 100]`, each integrated at 8 evenly spaced points.
fn grid(bins: usize) -> (Vec<f64>, Vec<f64>) {
    let edge = |i: usize| 100f64.powf(i as f64 / bins as f64);
    let (mut nodes, mut weights) = (Vec::new(), Vec::new());
    for bin in 0..bins {
        let width = (edge(bin + 1) - edge(bin)) / 8.0;
        for point in 0..8 {
            nodes.push(edge(bin) + (point as f64 + 0.5) * width);
            weights.push(width);
        }
    }
    (nodes, weights)
}

fn density(family: Family, x: f64, p: &[f64]) -> f64 {
    match family {
        Family::PowerLaw => x.powf(-p[0]),
        Family::Exponential => (-x / p[0]).exp(),
        Family::LogNormal => (-(x.ln() - p[0]).powi(2) / (2.0 * p[1] * p[1])).exp() / x,
        Family::ShiftedPowerLaw => (x + p[0]).powf(-p[1]),
        Family::TruncatedPowerLaw => (x + p[0]).powf(-p[1]) * (-x / p[2]).exp(),
    }
}

/// The counts that `n` values drawn from the family are expected to give.
fn expected_counts(family: Family, p: &[f64], nodes: &[f64], weights: &[f64], n: f64) -> Vec<f64> {
    let mass: Vec<f64> = nodes
        .chunks(8)
        .zip(weights.chunks(8))
        .map(|(x, w)| {
            x.iter()
                .zip(w)
                .map(|(&x, w)| w * density(family, x, p))
                .sum()
        })
        .collect();
    let total: f64 = mass.iter().sum();
    mass.iter().map(|m| n * m / total).collect()
}

fn range(low: f64, high: f64, log: bool) -> SearchRange {
    SearchRange { low, high, log }
}

fn ranges(family: Family) -> Vec<SearchRange> {
    match family {
        Family::PowerLaw => vec![range(0.01, 10.0, false)],
        Family::Exponential => vec![range(0.01, 1e5, true)],
        Family::LogNormal => vec![range(-5.0, 10.0, false), range(0.02, 10.0, true)],
        Family::ShiftedPowerLaw => vec![range(0.01, 100.0, true), range(0.01, 6.0, false)],
        Family::TruncatedPowerLaw => vec![
            range(0.01, 100.0, true),
            range(0.01, 6.0, false),
            range(1.0, 1e5, true),
        ],
    }
}

/// The parameter at the unconstrained number `u`: a logistic position in its range.
fn parameter(u: f64, range: &SearchRange) -> f64 {
    let t = 1.0 / (1.0 + (-u).exp());
    if range.log {
        (range.low.ln() + (range.high.ln() - range.low.ln()) * t).exp()
    } else {
        range.low + (range.high - range.low) * t
    }
}

fn search(starts: &[f64]) -> Search<'_> {
    Search {
        starts,
        step: 0.5,
        max_iter: 400,
        polish: true,
    }
}

const CASES: [(&str, Family, &[f64]); 5] = [
    ("powerlaw", Family::PowerLaw, &[1.7]),
    ("exponential", Family::Exponential, &[12.0]),
    ("lognormal", Family::LogNormal, &[1.5, 0.8]),
    ("shifted_powerlaw", Family::ShiftedPowerLaw, &[3.0, 2.0]),
    (
        "truncated_powerlaw",
        Family::TruncatedPowerLaw,
        &[3.0, 1.2, 40.0],
    ),
];

#[test]
fn expected_counts_give_back_their_parameters() {
    let (nodes, weights) = grid(40);
    for (name, family, truth) in CASES {
        assert_eq!(name.parse(), Ok(family));
        let counts = expected_counts(family, truth, &nodes, &weights, 1e6);
        let data = BinnedData {
            nodes: &nodes,
            weights: &weights,
            counts: &counts,
            values: None,
        };
        let ranges = ranges(family);
        let starts: Vec<f64> = [-1.0, 0.0, 1.0]
            .iter()
            .flat_map(|&u| vec![u; ranges.len()])
            .collect();
        let (u, value) =
            maximise_likelihood(family, &ranges, None, &data, &search(&starts)).unwrap();
        for ((&u, range), &true_value) in u.iter().zip(&ranges).zip(truth) {
            let found = parameter(u, range);
            assert!(
                (found - true_value).abs() < 2e-3 * true_value,
                "{name}: {found} for {true_value}"
            );
        }
        // No parameters give the counts a higher likelihood than their own shares.
        let best: f64 = counts.iter().map(|c| -c * (c / 1e6).ln()).sum();
        assert!(
            (value - best).abs() < 1e-7 * best,
            "{name}: {value} vs {best}"
        );
    }
    assert!("rayleigh".parse::<Family>().is_err());
}

#[test]
fn a_fixed_parameter_is_held_while_the_others_are_searched() {
    let (nodes, weights) = grid(40);
    let family = Family::ShiftedPowerLaw;
    let counts = expected_counts(family, &[3.0, 2.0], &nodes, &weights, 1e6);
    let data = BinnedData {
        nodes: &nodes,
        weights: &weights,
        counts: &counts,
        values: None,
    };
    let ranges = ranges(family);
    let (u, at_truth) =
        maximise_likelihood(family, &ranges, Some((1, 2.0)), &data, &search(&[0.0])).unwrap();
    assert_eq!(u.len(), 1);
    assert!((parameter(u[0], &ranges[0]) - 3.0).abs() < 0.01);
    let (_, elsewhere) =
        maximise_likelihood(family, &ranges, Some((1, 4.0)), &data, &search(&[0.0])).unwrap();
    assert!(elsewhere > at_truth + 100.0, "{elsewhere} vs {at_truth}");
}

#[test]
fn with_every_parameter_fixed_the_likelihood_is_only_evaluated() {
    let (nodes, weights) = grid(2);
    let counts = [3.0, 1.0];
    let data = BinnedData {
        nodes: &nodes,
        weights: &weights,
        counts: &counts,
        values: None,
    };
    let family = Family::PowerLaw;
    let (u, value) =
        maximise_likelihood(family, &ranges(family), Some((0, 2.0)), &data, &search(&[])).unwrap();
    assert!(u.is_empty());
    let mass = expected_counts(family, &[2.0], &nodes, &weights, 1.0);
    close(value, -(3.0 * mass[0].ln() + mass[1].ln()));
}

#[test]
fn individual_values_are_fitted_by_their_own_likelihood() {
    // Enough values to take more than one block of the parallel sum.
    let values: Vec<f64> = (0..20_000)
        .map(|i| 1.0 + f64::from(i % 997) / 100.0)
        .collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let (nodes, weights) = grid(200);
    let data = BinnedData {
        nodes: &nodes,
        weights: &weights,
        counts: &[0.0; 200],
        values: Some(&values),
    };
    let family = Family::Exponential;
    let ranges = ranges(family);
    let (u, value) = maximise_likelihood(family, &ranges, None, &data, &search(&[0.0])).unwrap();
    // An exponential from 1 whose upper limit is far away: kappa is the mean excess over 1.
    let kappa = parameter(u[0], &ranges[0]);
    assert!((kappa - (mean - 1.0)).abs() < 0.01 * kappa, "{kappa}");
    let total: f64 = nodes
        .iter()
        .zip(&weights)
        .map(|(x, w)| w * (-x / kappa).exp())
        .sum();
    let expected: f64 = values.iter().map(|v| v / kappa + total.ln()).sum();
    assert!((value - expected).abs() < 1e-9 * expected, "{value}");
}

#[test]
fn inputs_that_do_not_fit_together_are_errors() {
    let (nodes, weights) = grid(2);
    let family = Family::LogNormal;
    let ranges = ranges(family);
    let fit = |nodes: &[f64], ranges: &[SearchRange], fixed, starts: &[f64]| {
        let data = BinnedData {
            nodes,
            weights: &weights,
            counts: &[1.0, 1.0],
            values: None,
        };
        maximise_likelihood(family, ranges, fixed, &data, &search(starts))
    };
    assert!(fit(&nodes, &ranges, None, &[0.0, 0.0]).is_ok());
    assert!(fit(&nodes[1..], &ranges, None, &[0.0, 0.0]).is_err());
    assert!(fit(&nodes, &ranges[..1], None, &[0.0, 0.0]).is_err());
    assert!(fit(&nodes, &ranges, Some((2, 1.0)), &[0.0]).is_err());
    assert!(fit(&nodes, &ranges, None, &[]).is_err());
    assert!(fit(&nodes, &ranges, None, &[0.0, 0.0, 0.0]).is_err());
}
