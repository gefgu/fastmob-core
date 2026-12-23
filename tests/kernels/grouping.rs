//! The location measures on a user long enough to be grouped on the thread pool, against
//! hash maps and one pass over the rows.

use std::collections::{HashMap, HashSet};

use fastmob_core::measures::individual::individual_mobility_network::individual_mobility_network_presorted_impl;
use fastmob_core::measures::individual::location_frequency::frequency_rank_presorted_impl;
use fastmob_core::measures::individual::recency_rank::recency_rank_presorted_impl;
use fastmob_core::measures::individual::spatial_counts::number_of_locations_from_ends_impl;

const ROWS: usize = 70_000;

/// Coordinates on a grid of about 3000 places, both signs, visited unevenly.
fn coordinates() -> (Vec<f64>, Vec<f64>) {
    (0..ROWS)
        .map(|row| {
            let step = row * row % 7919;
            ((step % 61) as f64 - 30.0, (step % 53) as f64 * 0.5 - 13.0)
        })
        .unzip()
}

#[test]
fn a_long_users_locations_match_hash_maps() {
    let (latitudes, longitudes) = coordinates();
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
    let (latitudes, longitudes) = coordinates();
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
