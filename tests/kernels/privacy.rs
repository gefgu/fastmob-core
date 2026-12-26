//! Re-identification risk, checked by trying every piece of knowledge against every user.

use fastmob_core::preprocessing::h3::{INVALID_CELL, batch_latlng_to_cells};
use fastmob_core::privacy::*;
use h3o::{CellIndex, LatLng, Resolution};
use rand::Rng;

use crate::common::{close, close_all, rng};

/// A visit: `(cell, time)`.
type Visit = (u64, u32);

fn count<T: PartialEq>(items: &[T], item: &T) -> usize {
    items.iter().filter(|x| *x == item).count()
}

/// Could the user with these visits be the one the attacker knows `known` about? `known` is a
/// subset of the target's visits (first three attacks) or of the target's locations.
fn matches(kind: AttackKind, target: &[Visit], known: &[usize], other: &[Visit], tol: f64) -> bool {
    let cells = |visits: &[Visit]| -> Vec<u64> { visits.iter().map(|v| v.0).collect() };
    let (target_cells, other_cells) = (cells(target), cells(other));
    let locations = distinct(target);
    match kind {
        AttackKind::Location | AttackKind::Time => {
            let key = |v: &Visit| (v.0, if kind == AttackKind::Time { v.1 } else { 0 });
            let wanted: Vec<_> = known.iter().map(|&i| key(&target[i])).collect();
            let have: Vec<_> = other.iter().map(key).collect();
            wanted.iter().all(|w| count(&have, w) >= count(&wanted, w))
        }
        AttackKind::Sequence => {
            let mut rest = other_cells.iter();
            known
                .iter()
                .all(|&i| rest.any(|&cell| cell == target_cells[i]))
        }
        AttackKind::UniqueLocation => known.iter().all(|&i| other_cells.contains(&locations[i])),
        _ => {
            let value = |visits: &[u64], cell: u64| {
                let n = count(visits, &cell) as f64;
                if kind == AttackKind::Probability {
                    n / visits.len() as f64
                } else {
                    n
                }
            };
            if !known.iter().all(|&i| other_cells.contains(&locations[i])) {
                return false;
            }
            let largest = |visits: &[u64]| {
                known
                    .iter()
                    .map(|&i| value(visits, locations[i]))
                    .fold(0.0, f64::max)
            };
            let scale = |visits: &[u64]| {
                if kind == AttackKind::Proportion {
                    largest(visits)
                } else {
                    1.0
                }
            };
            known.iter().all(|&i| {
                let mine = value(&target_cells, locations[i]) / scale(&target_cells);
                let theirs = value(&other_cells, locations[i]) / scale(&other_cells);
                mine >= theirs * (1.0 - tol) && mine <= theirs * (1.0 + tol)
            })
        }
    }
}

fn distinct(visits: &[Visit]) -> Vec<u64> {
    let mut cells: Vec<u64> = visits.iter().map(|v| v.0).collect();
    cells.sort_unstable();
    cells.dedup();
    cells
}

/// One over the number of users matching the most identifying `k` items.
fn risk(kind: AttackKind, users: &[Vec<Visit>], target: usize, k: usize, tol: f64) -> f64 {
    let visits = &users[target];
    let items = match kind {
        AttackKind::Location | AttackKind::Sequence | AttackKind::Time => visits.len(),
        _ => distinct(visits).len(),
    };
    (0u32..1 << items)
        .filter(|set| set.count_ones() as usize == k.min(items))
        .filter_map(|set| {
            let known: Vec<usize> = (0..items).filter(|i| set >> i & 1 == 1).collect();
            let matching = users
                .iter()
                .filter(|other| matches(kind, visits, &known, other, tol))
                .count();
            if matching > 0 {
                Some(1.0 / matching as f64)
            } else {
                None
            }
        })
        .fold(0.0, f64::max)
}

const KINDS: [(&str, AttackKind); 7] = [
    ("location", AttackKind::Location),
    ("sequence", AttackKind::Sequence),
    ("time", AttackKind::Time),
    ("unique_location", AttackKind::UniqueLocation),
    ("frequency", AttackKind::Frequency),
    ("probability", AttackKind::Probability),
    ("proportion", AttackKind::Proportion),
];

fn cell(lat: f64) -> u64 {
    batch_latlng_to_cells(&[lat], &[2.0], Resolution::Nine, None)[0]
}

#[test]
fn every_attack_matches_an_exhaustive_search() {
    let places: Vec<u64> = (0..4).map(|i| cell(40.0 + f64::from(i))).collect();
    let mut rng = rng(13);
    for _ in 0..20 {
        let users: Vec<Vec<Visit>> = (0..6)
            .map(|_| {
                (0..rng.gen_range(1..7))
                    .map(|_| (places[rng.gen_range(0..4)], rng.gen_range(0..3)))
                    .collect()
            })
            .collect();
        let visits = users.concat();
        let ids: Vec<u64> = visits.iter().map(|v| v.0).collect();
        let times: Vec<u32> = visits.iter().map(|v| v.1).collect();
        let coords = vec![1.0; visits.len()];
        let ends: Vec<usize> = users
            .iter()
            .scan(0, |end, user| {
                *end += user.len();
                Some(*end)
            })
            .collect();
        let targets: Vec<usize> = (0..users.len()).collect();
        for (name, kind) in KINDS {
            assert_eq!(AttackKind::try_from(name), Ok(kind));
            for (k, tol) in [(1, 0.0), (2, 0.0), (3, 0.5)] {
                let result = privacy_assess_risk_impl(
                    &coords,
                    &coords,
                    Some(&times),
                    None,
                    &ends,
                    &targets,
                    kind,
                    k,
                    tol,
                    false,
                    None,
                    &ids,
                )
                .unwrap();
                let expected: Vec<f64> = targets
                    .iter()
                    .map(|&u| risk(kind, &users, u, k, tol))
                    .collect();
                assert_eq!(result.user_indices, targets, "{name}");
                close_all(&result.risks, &expected);
                assert!(result.probs.is_empty());
            }
        }
    }
    assert_eq!(AttackKind::try_from("home_work"), Ok(AttackKind::HomeWork));
    assert!(AttackKind::try_from("unknown").is_err());
}

fn centre(cell: u64) -> (f64, f64) {
    let point = LatLng::from(CellIndex::try_from(cell).unwrap());
    (point.lat(), point.lng())
}

#[test]
fn forcing_instances_reports_every_item_of_every_combination() {
    let (a, b) = (cell(10.0), cell(20.0));
    // Rows 3, 0, 1 are user 0 (a, a, b) through `indices`; row 2 is user 1 (a). Row 4 has no
    // location.
    let ids = [a, b, a, a, INVALID_CELL];
    let coords = [0.0; 5];
    let indices = [3, 0, 4, 1, 2];
    let run = |kind, k| {
        privacy_assess_risk_impl(
            &coords,
            &coords,
            None,
            Some(&indices),
            &[4, 5],
            &[0, 7],
            kind,
            k,
            0.0,
            true,
            None,
            &ids,
        )
        .unwrap()
    };
    let result = run(AttackKind::Location, 2);
    // The pairs of (a, a, b): {a, a}, {a, b}, {a, b}. Only user 0 matches each.
    assert_eq!(result.instances, [1, 1, 2, 2, 3, 3]);
    assert_eq!(result.elems, [1, 2, 1, 2, 1, 2]);
    assert_eq!(result.row_indices, [3, 0, 3, 1, 0, 1]);
    assert_eq!(result.force_user_indices, [0; 6]);
    close_all(&result.probs, &[1.0; 6]);
    let expected: Vec<(f64, f64)> = [a, a, a, b, a, b].map(centre).to_vec();
    close_all(
        &result.force_lats,
        &expected.iter().map(|p| p.0).collect::<Vec<_>>(),
    );
    close_all(
        &result.force_lngs,
        &expected.iter().map(|p| p.1).collect::<Vec<_>>(),
    );
    assert!(result.risks.is_empty() && result.user_indices.is_empty());

    // Location summaries stand for no particular row. Items go from least visited up.
    let result = run(AttackKind::UniqueLocation, 1);
    assert_eq!(result.row_indices, [usize::MAX; 2]);
    close_all(&result.probs, &[1.0, 0.5]);
    close(result.force_lats[0], centre(b).0);
    // For the probability attack the value is the location's share of the visits.
    let result = run(AttackKind::Probability, 1);
    close_all(&result.probs, &[1.0 / 3.0, 2.0 / 3.0]);
}

#[test]
fn inputs_are_validated() {
    let coords = [0.0; 2];
    let ids = [cell(1.0); 2];
    let run = |lngs: &[f64], times: &[u32], indices: Option<&[usize]>, ends: &[usize], k| {
        privacy_assess_risk_impl(
            &coords,
            lngs,
            Some(times),
            indices,
            ends,
            &[0],
            AttackKind::Location,
            k,
            0.0,
            false,
            None,
            &ids,
        )
        .err()
        .expect("expected an error")
    };
    let times = [0, 0];
    assert!(run(&coords, &times, None, &[2], 0).contains("knowledge_length"));
    assert!(run(&coords[..1], &times, None, &[2], 1).contains("same length"));
    assert!(run(&coords, &times[..1], None, &[2], 1).contains("time_keys"));
    assert!(run(&coords, &times, None, &[2, 1], 1).contains("non-decreasing"));
    assert!(run(&coords, &times, None, &[3], 1).contains("bounds"));
    assert!(run(&coords, &times, Some(&[2]), &[1], 1).contains("index"));
}
