//! The location measures on a long user, against hash maps and one pass over the rows. A user
//! whose first rows hardly repeat a place is grouped by sorting, on the thread pool when long; one
//! whose rows do repeat is grouped in a hash table. Every test runs both.

use std::collections::{HashMap, HashSet};

use fastmob_core::measures::individual::home_location::home_location_from_ends_impl;
use fastmob_core::measures::individual::individual_mobility_network::individual_mobility_network_presorted_impl;
use fastmob_core::measures::individual::k_radius_of_gyration::k_radius_of_gyration_from_ends_impl;
use fastmob_core::measures::individual::location_frequency::frequency_rank_presorted_impl;
use fastmob_core::measures::individual::recency_rank::recency_rank_presorted_impl;
use fastmob_core::measures::individual::spatial_counts::number_of_locations_from_ends_impl;

use crate::common::{close, distance_km};

const ROWS: usize = 70_000;

/// Moduli of `row * row` giving about 4000 places, few of them repeated early on, and about 50.
const PLACES: [usize; 2] = [7919, 97];

/// Coordinates on a grid, both signs, visited unevenly.
fn coordinates(modulus: usize) -> (Vec<f64>, Vec<f64>) {
    (0..ROWS)
        .map(|row| {
            let step = row * row % modulus;
            (
                (step % 127) as f64 * 0.5 - 30.0,
                (step % 211) as f64 * 0.5 - 13.0,
            )
        })
        .unzip()
}

#[test]
fn the_two_shapes_are_on_either_side_of_the_choice() {
    let distinct = |modulus| {
        let (latitudes, longitudes) = coordinates(modulus);
        (0..4096)
            .map(|row| (latitudes[row].to_bits(), longitudes[row].to_bits()))
            .collect::<HashSet<_>>()
            .len()
    };
    assert!(distinct(PLACES[0]) > 3072);
    assert!(distinct(PLACES[1]) <= 3072);
}

#[test]
fn a_long_users_locations_match_hash_maps() {
    for modulus in PLACES {
        locations_match_hash_maps(modulus);
    }
}

fn locations_match_hash_maps(modulus: usize) {
    let (latitudes, longitudes) = coordinates(modulus);
    let ends = [ROWS - 5, ROWS];
    let bits = |row: usize| (latitudes[row].to_bits(), longitudes[row].to_bits());

    let counts = number_of_locations_from_ends_impl(&latitudes, &longitudes, &ends).unwrap();
    let distinct: HashSet<_> = (0..ends[0]).map(bits).collect();
    assert_eq!(counts[0], distinct.len() as u64);

    // Most visited first, then by latitude and longitude.
    let mut visits: HashMap<(u64, u64), u64> = HashMap::new();
    for row in 0..ends[0] {
        *visits.entry(bits(row)).or_default() += 1;
    }
    let mut ranked: Vec<(u64, f64, f64)> = visits
        .into_iter()
        .map(|((lat, lng), count)| (count, f64::from_bits(lat), f64::from_bits(lng)))
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
    });
    let (lats, lngs, ranks, users) =
        frequency_rank_presorted_impl(&latitudes, &longitudes, &ends, None).unwrap();
    for (rank, &(_, lat, lng)) in ranked.iter().enumerate() {
        assert_eq!(
            (lats[rank], lngs[rank], ranks[rank], users[rank]),
            (lat, lng, rank as u64 + 1, 0)
        );
    }
    assert_eq!(users[ranked.len()], 1);

    // Latest visit first.
    let mut seen = HashSet::new();
    let latest: Vec<_> = (0..ends[0])
        .rev()
        .map(bits)
        .filter(|&location| seen.insert(location))
        .collect();
    let (lats, lngs, _, _) =
        recency_rank_presorted_impl(&latitudes, &longitudes, &ends, None).unwrap();
    let found: Vec<_> = (0..latest.len())
        .map(|row| (lats[row].to_bits(), lngs[row].to_bits()))
        .collect();
    assert_eq!(found, latest);
}

#[test]
fn a_long_users_transitions_match_a_hash_map() {
    for modulus in PLACES {
        transitions_match_a_hash_map(modulus);
    }
}

fn transitions_match_a_hash_map(modulus: usize) {
    let (latitudes, longitudes) = coordinates(modulus);
    let bits = |row: usize| (latitudes[row].to_bits(), longitudes[row].to_bits());

    for self_loops in [false, true] {
        let mut order = Vec::new();
        let mut trips = HashMap::new();
        for row in 1..ROWS {
            let key = (bits(row - 1), bits(row));
            if !self_loops && key.0 == key.1 {
                continue;
            }
            *trips.entry(key).or_insert_with(|| {
                order.push(key);
                0u64
            }) += 1;
        }

        let (from_lat, from_lng, to_lat, to_lng, counts, _) =
            individual_mobility_network_presorted_impl(
                &latitudes,
                &longitudes,
                &[ROWS],
                self_loops,
                None,
            )
            .unwrap();
        assert_eq!(counts.len(), order.len());
        for (edge, key) in order.iter().enumerate() {
            let found = (
                (from_lat[edge].to_bits(), from_lng[edge].to_bits()),
                (to_lat[edge].to_bits(), to_lng[edge].to_bits()),
            );
            assert_eq!((found, counts[edge]), (*key, trips[key]));
        }
    }
}

#[test]
fn a_long_users_home_is_the_most_visited_night_place() {
    let hours: Vec<f64> = (0..ROWS).map(|row| (row % 24) as f64).collect();
    for modulus in PLACES {
        let (latitudes, longitudes) = coordinates(modulus);
        let mut visits: HashMap<(u64, u64), u64> = HashMap::new();
        for row in (0..ROWS).filter(|&row| hours[row] >= 22.0 || hours[row] < 7.0) {
            *visits
                .entry((latitudes[row].to_bits(), longitudes[row].to_bits()))
                .or_default() += 1;
        }
        // Most visits, then the smallest latitude and longitude.
        let (lat, lng) = visits
            .iter()
            .map(|(&(lat, lng), &count)| (count, f64::from_bits(lat), f64::from_bits(lng)))
            .max_by(|a, b| {
                a.0.cmp(&b.0)
                    .then(b.1.total_cmp(&a.1))
                    .then(b.2.total_cmp(&a.2))
            })
            .map(|(_, lat, lng)| (lat, lng))
            .unwrap();

        let (lats, lngs) =
            home_location_from_ends_impl(&latitudes, &longitudes, &hours, &[ROWS], 22.0, 7.0)
                .unwrap();
        assert_eq!((lats, lngs), (vec![lat], vec![lng]));
    }
}

#[test]
fn a_long_users_k_radius_covers_the_places_visited_most_and_first() {
    // Times out of row order, so that the first visit of a place is not its first row.
    let times: Vec<f64> = (0..ROWS).map(|row| (row * 31 % ROWS) as f64).collect();
    for modulus in PLACES {
        let (latitudes, longitudes) = coordinates(modulus);
        let mut places: HashMap<(u64, u64), (u64, f64)> = HashMap::new();
        for row in 0..ROWS {
            let place = places
                .entry((latitudes[row].to_bits(), longitudes[row].to_bits()))
                .or_insert((0, f64::INFINITY));
            place.0 += 1;
            place.1 = place.1.min(times[row]);
        }
        let mut ranked: Vec<_> = places.into_iter().collect();
        ranked.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.1.1.total_cmp(&b.1.1)));

        for k in [1, 3, 40] {
            let top: Vec<(f64, f64, f64)> = ranked[..k]
                .iter()
                .map(|&((lat, lng), (count, _))| {
                    (f64::from_bits(lat), f64::from_bits(lng), count as f64)
                })
                .collect();
            let total: f64 = top.iter().map(|place| place.2).sum();
            let centre = (
                top.iter().map(|p| p.0 * p.2).sum::<f64>() / total,
                top.iter().map(|p| p.1 * p.2).sum::<f64>() / total,
            );
            let mean_square = top
                .iter()
                .map(|p| p.2 * distance_km((p.0, p.1), centre).powi(2))
                .sum::<f64>()
                / total;

            let found =
                k_radius_of_gyration_from_ends_impl(&latitudes, &longitudes, &times, &[ROWS], k)
                    .unwrap();
            close(found[0], mean_square.sqrt());
        }
    }
}
