//! Daily mobility motifs and k-radius of gyration.

use fastmob_core::measures::individual::k_radius_of_gyration::*;
use fastmob_core::measures::individual::motifs::*;
use rustc_hash::FxHashMap;

use crate::common::{KM_PER_DEGREE, close, close_all};

const HOUR: i64 = 3_600_000_000;
const HOME: u16 = 1;
const OTHER: u16 = 2;

/// The documented id of a graph: the node count, then the largest row-major adjacency matrix
/// (first cell most significant) over all orderings that keep node 0 first.
fn motif(nodes: usize, edges: &[(usize, usize)]) -> i64 {
    fn orderings(rest: Vec<usize>) -> Vec<Vec<usize>> {
        if rest.is_empty() {
            return vec![Vec::new()];
        }
        rest.iter()
            .flat_map(|&first| {
                let others = rest.iter().copied().filter(|&x| x != first).collect();
                orderings(others).into_iter().map(move |mut tail| {
                    tail.insert(0, first);
                    tail
                })
            })
            .collect()
    }
    let best = orderings((1..nodes).collect())
        .into_iter()
        .map(|order| {
            let label = |node: usize| match node {
                0 => 0,
                _ => 1 + order.iter().position(|&x| x == node).unwrap(),
            };
            (0..nodes * nodes).fold(0i64, |bits, cell| {
                let set = edges
                    .iter()
                    .any(|&(a, b)| label(a) * nodes + label(b) == cell);
                (bits << 1) | i64::from(set)
            })
        })
        .max()
        .unwrap();
    ((nodes as i64) << 36) | best
}

#[test]
fn the_canonical_form_ignores_the_labels_of_the_places_away_from_home() {
    let graphs: [(usize, &[(usize, usize)]); 4] = [
        (1, &[]),
        (2, &[(0, 1), (1, 0)]),
        (4, &[(0, 3), (3, 1), (1, 0), (0, 2), (2, 0)]),
        (6, &[(0, 5), (5, 4), (4, 3), (3, 2), (2, 1), (1, 0)]),
    ];
    for (nodes, edges) in graphs {
        let list: Vec<(u32, u32)> = edges.iter().map(|&(a, b)| (a as u32, b as u32)).collect();
        assert_eq!(
            canonical_adjacency_form(nodes as u32, list.clone()),
            Ok(motif(nodes, edges))
        );
        assert_eq!(
            canonical_adjacency_form_internal(nodes, &list),
            Ok(motif(nodes, edges))
        );
    }
    assert_eq!(canonical_adjacency_form(0, Vec::new()), Ok(0));
    assert!(canonical_adjacency_form(7, Vec::new()).is_err());
}

/// Visits as `(location, start hour, end hour)`, hours counted from the epoch.
struct Visits {
    locations: Vec<u32>,
    purposes: Vec<u16>,
    starts: Vec<i64>,
    ends: Vec<i64>,
    durations: Vec<f64>,
}

/// Location 0 and 9 are homes.
fn visits(list: &[(u32, i64, i64)]) -> Visits {
    Visits {
        locations: list.iter().map(|v| v.0).collect(),
        purposes: list
            .iter()
            .map(|v| if v.0 == 0 || v.0 == 9 { HOME } else { OTHER })
            .collect(),
        starts: list.iter().map(|v| v.1 * HOUR).collect(),
        ends: list.iter().map(|v| v.2 * HOUR).collect(),
        durations: list.iter().map(|v| (v.2 - v.1) as f64).collect(),
    }
}

type Motifs = (Vec<usize>, Vec<i32>, Vec<i64>);

/// The same result from all four ways of passing the input.
fn run(v: &Visits, ends: &[usize], options: DailyMotifOptions) -> Motifs {
    let indices: Vec<usize> = (0..v.locations.len()).collect();
    let durations = Some(v.durations.as_slice());
    // Every location's purpose in a table; home is the default for anything left out.
    let mut lookup = FxHashMap::default();
    for user in 0..ends.len() {
        for (&location, &purpose) in v.locations.iter().zip(&v.purposes) {
            if location != 0 {
                lookup.insert((user as u32, location), purpose);
            }
        }
    }
    let (l, p, s, e) = (&v.locations, &v.purposes, &v.starts, &v.ends);
    let presorted =
        compute_daily_motifs_presorted_with_options(l, p, s, e, durations, ends, HOME, options)
            .unwrap();
    let indexed = compute_daily_motifs_indexed_with_options(
        l, p, s, e, durations, &indices, ends, HOME, options,
    )
    .unwrap();
    let joined = compute_daily_motifs_presorted_joined_with_options(
        l, s, e, durations, ends, HOME, &lookup, HOME, options,
    )
    .unwrap();
    let joined_indexed = compute_daily_motifs_indexed_joined_with_options(
        l, s, e, durations, &indices, ends, HOME, &lookup, HOME, options,
    )
    .unwrap();
    assert_eq!(presorted, indexed);
    assert_eq!(presorted, joined);
    assert_eq!(presorted, joined_indexed);
    if options == DailyMotifOptions::default() {
        let plain = compute_daily_motifs_presorted(l, p, s, e, durations, ends, HOME).unwrap();
        assert_eq!(plain, presorted);
        let plain =
            compute_daily_motifs_indexed(l, p, s, e, durations, &indices, ends, HOME).unwrap();
        assert_eq!(plain, presorted);
        let plain =
            compute_daily_motifs_presorted_joined(l, s, e, durations, ends, HOME, &lookup, HOME)
                .unwrap();
        assert_eq!(plain, presorted);
        let plain = compute_daily_motifs_indexed_joined(
            l, s, e, durations, &indices, ends, HOME, &lookup, HOME,
        )
        .unwrap();
        assert_eq!(plain, presorted);
    }
    presorted
}

#[test]
fn each_day_becomes_one_graph_closed_at_home() {
    let v = visits(&[
        // Day 0: home, work, shop, home.
        (0, 1, 8),
        (1, 9, 17),
        (2, 17, 18),
        (0, 19, 23),
        // Day 1: ends away from home, so the trip back home is added.
        (1, 33, 40),
        // Day 2: ends away; day 3 starts at another home before 03:00, which closes it.
        (1, 57, 60),
        (9, 73, 78),
        // A second user with no home at all.
        (1, 9, 10),
    ]);
    let (users, days, motifs) = run(&v, &[7, 8], DailyMotifOptions::default());
    assert_eq!(users, [0; 4]);
    assert_eq!(days, [0, 1, 2, 3]);
    assert_eq!(
        motifs,
        [
            motif(3, &[(0, 1), (1, 2), (2, 0)]),
            motif(2, &[(0, 1), (1, 0)]),
            // home -> work -> the other home
            motif(3, &[(0, 1), (1, 2)]),
            // primary home -> the other home, which needs no way back
            motif(2, &[(0, 1)]),
        ]
    );
}

#[test]
fn more_than_six_places_have_no_id() {
    let mut list = vec![(0, 0, 1)];
    list.extend((1..7).map(|i| (i, i64::from(i), i64::from(i) + 1)));
    let v = visits(&list);
    assert_eq!(run(&v, &[7], DailyMotifOptions::default()).2, [-1]);
}

#[test]
fn a_late_stay_can_start_the_next_day() {
    // Day 0 ends at the other home at 23:00; day 1 starts with work there.
    let v = visits(&[(0, 0, 8), (9, 20, 23), (1, 33, 40)]);
    let plain = run(&v, &[3], DailyMotifOptions::default());
    // Day 1: primary home -> work -> primary home.
    assert_eq!(plain.2[1], motif(2, &[(0, 1), (1, 0)]));
    let carry = DailyMotifOptions::default().carry_over_previous_night(true);
    // Day 1: other home -> work -> primary home. The primary home stays node 0.
    assert_eq!(run(&v, &[3], carry).2[1], motif(3, &[(1, 2), (2, 0)]));
    // A stay that ended at 22:00 does not carry over.
    let v = visits(&[(0, 0, 8), (9, 20, 22), (1, 33, 40)]);
    assert_eq!(
        run(&v, &[3], carry).2,
        run(&v, &[3], DailyMotifOptions::default()).2
    );
}

#[test]
fn the_primary_home_is_where_the_nights_are_spent() {
    // Home 9 is visited more often, home 0 holds the longer night.
    let v = visits(&[(9, 12, 13), (9, 14, 15), (0, 22, 30), (1, 33, 34)]);
    let (_, _, motifs) = run(&v, &[4], DailyMotifOptions::default());
    // Day 1 is primary home (0) -> work -> primary home.
    assert_eq!(motifs[1], motif(2, &[(0, 1), (1, 0)]));
    // Without night visits the most visited home counts.
    let v = visits(&[(9, 12, 13), (9, 14, 15), (0, 16, 17), (9, 36, 37)]);
    let (_, _, motifs) = run(&v, &[4], DailyMotifOptions::default());
    assert_eq!(motifs[1], motif(1, &[]));
}

#[test]
fn motif_columns_and_ends_are_checked() {
    let v = visits(&[(0, 0, 1), (1, 2, 3)]);
    let (l, p, s, e) = (&v.locations, &v.purposes, &v.starts, &v.ends);
    assert!(compute_daily_motifs_presorted(l, &p[..1], s, e, None, &[2], HOME).is_err());
    assert!(compute_daily_motifs_presorted(l, p, &s[..1], e, None, &[2], HOME).is_err());
    assert!(compute_daily_motifs_presorted(l, p, s, &e[..1], None, &[2], HOME).is_err());
    assert!(compute_daily_motifs_presorted(l, p, s, e, Some(&[1.0]), &[2], HOME).is_err());
    assert!(compute_daily_motifs_presorted(l, p, s, e, None, &[3], HOME).is_err());
    assert!(compute_daily_motifs_presorted(l, p, s, e, None, &[2, 1], HOME).is_err());
    assert!(compute_daily_motifs_indexed(l, p, s, e, None, &[0, 2], &[2], HOME).is_err());
}

#[test]
fn k_radius_uses_the_k_most_visited_locations() {
    // Latitudes along a meridian: place 0 three times, places 2 and 6 twice, place 9 once.
    let lats = [0.0, 6.0, 2.0, 0.0, 9.0, 2.0, 6.0, 0.0];
    let lngs = [0.0; 8];
    // Place 2 was first visited before place 6, so it wins the tie.
    let times = [1.0, 3.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    // Weighted centre and radius of 0 (x3) and 2 (x2), in degrees.
    let top_two = (3.0 * 0.8f64.powi(2) + 2.0 * 1.2f64.powi(2)) / 5.0;
    let expected = [0.0, top_two.sqrt() * KM_PER_DEGREE];
    for (k, want) in [1, 2].into_iter().zip(expected) {
        let ranges = k_radius_of_gyration_impl(&lats, &lngs, &times, &[(0, 8), (8, 8)], k).unwrap();
        close_all(&ranges, &[want, 0.0]);
        let ends = k_radius_of_gyration_from_ends_impl(&lats, &lngs, &times, &[8], k).unwrap();
        close(ends[0], want);
        let indices: Vec<usize> = (0..8).rev().collect();
        let indexed =
            k_radius_of_gyration_indexed_impl(&lats, &lngs, &times, &indices, &[8], k, None)
                .unwrap();
        close(indexed[0], want);
        let coords = vec![(6.0, 0.0), (0.0, 0.0), (2.0, 0.0)];
        let direct = k_radius_of_gyration_km(coords, vec![1, 3, 2], k).unwrap();
        close(direct, want);
    }
    // Masked and non-finite rows are not counted.
    let mask = [false, true, true, false, true, true, true, false];
    let indices: Vec<usize> = (0..8).collect();
    let masked =
        k_radius_of_gyration_indexed_impl(&lats, &lngs, &times, &indices, &[8], 1, Some(&mask))
            .unwrap();
    assert_eq!(masked, [0.0]);
    assert_eq!(k_radius_of_gyration_km(Vec::new(), Vec::new(), 3), Ok(0.0));
    assert!(k_radius_of_gyration_km(vec![(0.0, 0.0)], Vec::new(), 1).is_err());
    assert!(k_radius_of_gyration_impl(&lats, &lngs, &times[..2], &[(0, 8)], 1).is_err());
}
