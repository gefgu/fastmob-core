//! Gravity and radiation models and the social graph.

use fastmob_core::models::od::*;
use fastmob_core::models::radiation::*;
use fastmob_core::models::social_graph::*;

use crate::common::{close, close_all, distance_km};

const POINTS: [(f64, f64); 5] = [(0.0, 0.0), (0.0, 0.1), (0.3, 0.0), (0.5, 0.5), (1.0, 0.2)];
const MASS: [f64; 5] = [4.0, 1.0, 2.0, 5.0, 3.0];
const OUTFLOW: [f64; 5] = [100.0, 50.0, 0.0, 1000.0, 20.0];

fn columns() -> (Vec<f64>, Vec<f64>) {
    POINTS.iter().copied().unzip()
}

/// Unnormalised gravity score of the pair `(i, j)`.
fn score(i: usize, j: usize, kind: &str, arg: f64, origin_exp: f64, dest_exp: f64) -> f64 {
    if i == j {
        return 0.0;
    }
    let d = distance_km(POINTS[i], POINTS[j]);
    let decay = if kind == "exponential" {
        (-d * arg).exp()
    } else {
        d.powf(arg)
    };
    decay * MASS[i].powf(origin_exp) * MASS[j].powf(dest_exp)
}

fn normalised(values: Vec<f64>) -> Vec<f64> {
    let total: f64 = values.iter().sum();
    values.iter().map(|v| v / total).collect()
}

#[test]
fn the_gravity_matrix_follows_the_formula() {
    let (lats, lngs) = columns();
    for (kind, arg) in [("power_law", -2.0), ("exponential", 0.05)] {
        let raw: Vec<f64> = (0..25)
            .map(|k| score(k / 5, k % 5, kind, arg, 0.5, 1.5))
            .collect();
        let matrix = |gravity_type, out_format| {
            gravity_matrix_impl(
                &lats,
                &lngs,
                &MASS,
                &OUTFLOW,
                kind,
                arg,
                0.5,
                1.5,
                gravity_type,
                out_format,
            )
            .unwrap()
        };
        let global = normalised(raw.clone());
        close_all(&matrix("globally constrained", "probabilities"), &global);
        let flows: Vec<f64> = global.iter().map(|p| p * 1170.0).collect();
        close_all(&matrix("globally constrained", "flows"), &flows);

        let single: Vec<f64> = raw
            .chunks(5)
            .flat_map(|row| normalised(row.to_vec()))
            .collect();
        close_all(&matrix("singly constrained", "probabilities"), &single);
        let flows: Vec<f64> = single
            .iter()
            .enumerate()
            .map(|(k, p)| p * OUTFLOW[k / 5])
            .collect();
        close_all(&matrix("singly constrained", "flows"), &flows);
    }
}

#[test]
fn rows_without_any_weight() {
    let (lats, lngs) = columns();
    let none = [0.0; 5];
    for gravity_type in ["globally constrained", "singly constrained"] {
        let matrix = gravity_matrix_impl(
            &lats,
            &lngs,
            &none,
            &OUTFLOW,
            "power_law",
            -2.0,
            1.0,
            1.0,
            gravity_type,
            "flows",
        )
        .unwrap();
        assert_eq!(matrix, vec![0.0; 25]);
    }
    // A single row used for sampling falls back to a uniform choice.
    let row = gravity_od_row_impl(1, &lats, &lngs, &none, "power_law", -2.0, 1.0, 1.0).unwrap();
    close_all(&row, &[0.2; 5]);
}

#[test]
fn one_od_row_is_normalised_and_the_cached_form_is_its_running_sum() {
    let (lats, lngs) = columns();
    for origin in 0..5 {
        let expected = normalised(
            (0..5)
                .map(|j| score(origin, j, "power_law", -2.0, 1.0, 2.0))
                .collect(),
        );
        let row =
            gravity_od_row_impl(origin, &lats, &lngs, &MASS, "power_law", -2.0, 1.0, 2.0).unwrap();
        close_all(&row, &expected);
        let cache = CachedGravityOdRows::new(&lats, &lngs, &MASS, "power_law", -2.0, 1.0, 2.0);
        let running: Vec<f64> = expected
            .iter()
            .scan(0.0, |sum, p| {
                *sum += p;
                Some(*sum)
            })
            .collect();
        close_all(&cache.get(origin), &running);
        close_all(&cache.get(origin), &running);
    }
    let error = gravity_od_row_impl(5, &lats, &lngs, &MASS, "power_law", -2.0, 1.0, 1.0);
    assert!(error.unwrap_err().contains("origin"));
    close(deterrence(2.0, "exponential", 1.5), (-3.0f64).exp());
    close(deterrence(2.0, "power_law", -3.0), 0.125);
    assert_eq!(validate_equal_lengths(&[]), Ok(0));
    assert!(
        validate_equal_lengths(&[("a", 1), ("b", 2)])
            .unwrap_err()
            .starts_with('b')
    );
}

#[test]
fn radiation_probabilities_follow_the_intervening_opportunities() {
    let (lats, lngs) = columns();
    let (origins, destinations, probabilities) =
        model_radiation_probabilities_impl(&lats, &lngs, &MASS, &OUTFLOW).unwrap();
    let total: f64 = MASS.iter().sum();
    let mut expected = Vec::new();
    for i in [0, 1, 3, 4] {
        let distance = |j: usize| distance_km(POINTS[i], POINTS[j]);
        let mut others: Vec<usize> = (0..5).filter(|&j| j != i).collect();
        others.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
        for j in others {
            // Mass strictly closer to the origin than the destination.
            let between: f64 = (0..5)
                .filter(|&k| k != i && distance(k) < distance(j))
                .map(|k| MASS[k])
                .sum();
            let p = MASS[i] * MASS[j]
                / ((MASS[i] + between) * (MASS[i] + between + MASS[j]))
                / (1.0 - MASS[i] / total);
            expected.push((i, j, p));
        }
    }
    let pairs: Vec<(usize, usize)> = origins.iter().copied().zip(destinations).collect();
    assert_eq!(
        pairs,
        expected.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>()
    );
    close_all(
        &probabilities,
        &expected.iter().map(|e| e.2).collect::<Vec<_>>(),
    );
    for chunk in probabilities.chunks(4) {
        close(chunk.iter().sum(), 1.0);
    }
    // All the mass at the origin leaves nowhere to go.
    let lonely =
        model_radiation_probabilities_impl(&lats[..2], &lngs[..2], &[3.0, 0.0], &[5.0, 0.0]);
    assert!(lonely.unwrap().0.is_empty());
    assert!(model_radiation_probabilities_impl(&lats, &lngs, &MASS[..2], &OUTFLOW).is_err());
}

#[test]
fn radiation_flows_distribute_each_origins_outflow() {
    let (lats, lngs) = columns();
    let outflow = [200_000.0, 50.0, 0.0, 10.9, -3.0];
    let sample =
        |seed| model_radiation_sample_flows_impl(&lats, &lngs, &MASS, &outflow, seed).unwrap();
    let (origins, destinations, flows) = sample(1);
    assert_eq!(sample(1).2, flows);
    assert_ne!(sample(2).2, flows);
    for (i, &out) in outflow.iter().enumerate() {
        let sent: f64 = (0..flows.len())
            .filter(|&k| origins[k] == i)
            .map(|k| flows[k])
            .sum();
        assert_eq!(sent, out.max(0.0).floor(), "origin {i}");
    }
    let (all_origins, all_destinations, probabilities) =
        model_radiation_probabilities_impl(&lats, &lngs, &MASS, &outflow).unwrap();
    for k in (0..flows.len()).filter(|&k| origins[k] == 0) {
        let at = (0..probabilities.len())
            .find(|&p| all_origins[p] == 0 && all_destinations[p] == destinations[k])
            .unwrap();
        assert!((flows[k] / 200_000.0 - probabilities[at]).abs() < 0.01);
    }
}

#[test]
fn friendships_become_a_symmetric_adjacency_list() {
    // Duplicates, a self-loop and an unknown node are ignored.
    let (starts, neighbors) = edges_to_csr(&[0, 1, 2, 2, 0], &[1, 0, 2, 0, 9], 4);
    assert_eq!(starts, [0, 2, 3, 4, 4]);
    assert_eq!(neighbors, [1, 2, 0, 0]);
}

#[test]
fn a_random_geometric_graph_joins_points_within_the_radius() {
    let neighbors_of = |starts: &[usize], list: &[usize], node: usize| {
        list[starts[node]..starts[node + 1]].to_vec()
    };
    let (starts, list) = random_geometric_graph(30, 2.0, 1);
    for node in 0..30 {
        let others: Vec<usize> = (0..30).filter(|&j| j != node).collect();
        assert_eq!(neighbors_of(&starts, &list, node), others);
    }
    assert!(random_geometric_graph(30, 0.0, 1).1.is_empty());
    assert_eq!(random_geometric_graph(0, 1.0, 1), (vec![0], Vec::new()));
    let (starts, list) = random_geometric_graph(200, 0.2, 5);
    assert_eq!(random_geometric_graph(200, 0.2, 5).1, list);
    for node in 0..200 {
        for other in neighbors_of(&starts, &list, node) {
            assert!(neighbors_of(&starts, &list, other).contains(&node));
        }
    }
    // Far fewer pairs than the complete graph, about the area of a circle of radius 0.2.
    let density = list.len() as f64 / (200.0 * 199.0);
    assert!(density > 0.05 && density < 0.15, "{density}");
}

#[test]
fn an_empty_gravity_matrix_is_empty() {
    let matrix = gravity_matrix_impl(
        &[],
        &[],
        &[],
        &[],
        "power_law",
        -2.0,
        1.0,
        1.0,
        "singly constrained",
        "flows",
    );
    assert_eq!(matrix, Ok(Vec::new()));
}
