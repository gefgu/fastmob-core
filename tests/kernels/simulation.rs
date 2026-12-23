//! The random simulators, run with settings that leave one legal outcome, plus their sampling
//! helpers.

use fastmob_core::models::ditras::simulate_ditras_agents_impl;
use fastmob_core::models::epr::*;
use fastmob_core::models::geosim::simulate_geosim_impl;
use fastmob_core::models::shared::*;
use fastmob_core::models::sts_epr::simulate_sts_epr_impl;

use crate::common::{close, rng};

/// Six places on a line; place `i` is at latitude `LATS[i]`.
const LATS: [f64; 6] = [0.0, 0.01, 0.03, 0.07, 0.15, 0.31];
const LNGS: [f64; 6] = [0.0; 6];
const MASS: [f64; 6] = [1.0; 6];
const HOUR: i64 = 3600;

fn place(lat: f64) -> usize {
    LATS.iter().position(|&x| x == lat).expect("a known place")
}

/// `(place, time)` of each record of every agent (ids start at 1).
fn visits(
    result: &(Vec<i64>, Vec<f64>, Vec<f64>, Vec<i64>),
    agents: usize,
) -> Vec<Vec<(usize, i64)>> {
    let mut out = vec![Vec::new(); agents];
    for k in 0..result.0.len() {
        assert_eq!(result.2[k], 0.0);
        out[result.0[k] as usize - 1].push((place(result.1[k]), result.3[k]));
    }
    out
}

fn distinct(visits: &[(usize, i64)]) -> usize {
    let mut places: Vec<usize> = visits.iter().map(|v| v.0).collect();
    places.sort_unstable();
    places.dedup();
    places.len()
}

fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

#[test]
fn waiting_times_follow_the_truncated_power_law() {
    let (xmin, alpha, lambda) = (0.5, 1.8, 0.2);
    let n = 100_000;
    let samples = model_truncated_power_law_samples(xmin, alpha, lambda, n, 3);
    assert_eq!(
        samples,
        model_truncated_power_law_samples(xmin, alpha, lambda, n, 3)
    );
    assert!(samples.iter().all(|&x| x >= xmin));
    // Integral of the density up to `end`, by the midpoint rule.
    let mass = |end: f64| -> f64 {
        let steps = 200_000;
        let width = (end - xmin) / f64::from(steps);
        (0..steps)
            .map(|i| {
                let x = xmin + (f64::from(i) + 0.5) * width;
                x.powf(-alpha) * (-lambda * x).exp() * width
            })
            .sum()
    };
    let total = mass(200.0);
    for point in [0.7, 1.0, 2.0, 5.0, 15.0] {
        let below = samples.iter().filter(|&&x| x <= point).count() as f64 / n as f64;
        assert!(
            (below - mass(point) / total).abs() < 0.01,
            "at {point}: {below}"
        );
    }
}

#[test]
fn choices_follow_their_weights() {
    let mut rng = rng(2);
    let n = 60_000;
    let share = |counts: &[usize; 4]| counts.map(|c| c as f64 / n as f64);
    let near = |got: [f64; 4], want: [f64; 4]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 0.01, "{got:?} vs {want:?}");
        }
    };
    let mut counts = [0usize; 4];
    for _ in 0..n {
        counts[cdf_choice(&mut rng, &[1.0, 1.0, 3.0, 4.0])] += 1;
    }
    near(share(&counts), [0.25, 0.0, 0.5, 0.25]);
    let mut counts = [0usize; 4];
    for _ in 0..n {
        counts[cdf_choice(&mut rng, &[0.0; 4])] += 1;
    }
    near(share(&counts), [0.25; 4]);
    assert_eq!(cdf_choice(&mut rng, &[]), 0);

    // Places 0, 2 and 3 were visited 6, 1 and 3 times; place 0 is excluded.
    let (visited, visit_counts) = ([0, 2, 3], [6, 0, 1, 3]);
    let mut counts = [0usize; 4];
    for _ in 0..n {
        counts[weighted_choice_excluding(&mut rng, &visited, &visit_counts, 10.0, 0)] += 1;
    }
    near(share(&counts), [0.0, 0.0, 0.25, 0.75]);
    assert_eq!(
        weighted_choice_excluding(&mut rng, &[0], &visit_counts, 6.0, 0),
        0
    );

    let mut seeds: Vec<u64> = (0..100)
        .flat_map(|agent| (0..3).map(move |stream| derive_agent_seed(9, agent, stream)))
        .collect();
    seeds.sort_unstable();
    seeds.dedup();
    assert_eq!(seeds.len(), 300);
}

fn epr(
    rho: f64,
    deterrence: f64,
    agents: usize,
    starts: Option<&[i64]>,
) -> (Vec<i64>, Vec<f64>, Vec<f64>, Vec<i64>) {
    simulate_epr_agents_from_cached_od_impl(
        &LATS,
        &LNGS,
        &MASS,
        "power_law",
        deterrence,
        1.0,
        1.0,
        rho,
        0.0,
        0.8,
        17.0,
        1.0,
        1000,
        1000 + 500 * HOUR,
        agents,
        Some(4),
        starts,
    )
    .unwrap()
}

#[test]
fn epr_agents_move_between_places_at_increasing_times() {
    let starts = [2, 5, 3];
    let result = epr(1.0, -2.0, 3, Some(&starts));
    assert_eq!(result, epr(1.0, -2.0, 3, Some(&starts)));
    assert_eq!(result, in_pool(1, || epr(1.0, -2.0, 3, Some(&starts))));
    for (agent, track) in visits(&result, 3).iter().enumerate() {
        assert_eq!(track[0], (starts[agent] as usize, 1000));
        assert!(track.len() > 20);
        for pair in track.windows(2) {
            // At least xmin = 1 hour apart, and never to the place already there.
            assert!(pair[1].1 - pair[0].1 >= HOUR - 1);
            assert_ne!(pair[1].0, pair[0].0);
        }
        assert!(track.last().unwrap().1 < 1000 + 500 * HOUR);
        // Exploring whenever it can, an agent gets well beyond two places.
        assert!(distinct(track) > 3);
    }
}

#[test]
fn without_exploration_an_agent_alternates_between_two_places() {
    // The first move always explores; with a steep deterrence it goes to the nearest place.
    let starts = [0, 4, 5];
    let result = epr(0.0, -60.0, 3, Some(&starts));
    for (track, (home, neighbour)) in visits(&result, 3).iter().zip([(0, 1), (4, 3), (5, 4)]) {
        for (k, &(place, _)) in track.iter().enumerate() {
            assert_eq!(place, if k % 2 == 0 { home } else { neighbour });
        }
    }
    // Without given starts, places are drawn from the seed.
    let drawn = epr(0.0, -2.0, 40, None);
    let homes: Vec<(usize, i64)> = visits(&drawn, 40).iter().map(|t| t[0]).collect();
    assert_eq!(distinct(&homes), 6);
}

#[test]
fn epr_input_is_validated() {
    let run = |lngs: &[f64], agents, starts| {
        simulate_epr_agents_from_cached_od_impl(
            &LATS,
            lngs,
            &MASS,
            "power_law",
            -2.0,
            1.0,
            1.0,
            0.6,
            0.21,
            0.8,
            17.0,
            1.0,
            0,
            HOUR,
            agents,
            None,
            starts,
        )
    };
    assert!(run(&LNGS[..2], 1, None).is_err());
    assert!(run(&LNGS, 2, Some(&[0][..])).is_err());
    // A start is a row of the locations.
    assert!(run(&LNGS, 1, Some(&[-1][..])).is_err());
    assert!(run(&LNGS, 1, Some(&[6][..])).is_err());
    assert!(run(&LNGS, 1, Some(&[5][..])).is_ok());
    assert!(run(&LNGS, 0, None).unwrap().0.is_empty());
}

/// One entry per hour: home at hour 0, then the listed abstract locations.
fn diary(agents: usize, abstract_locs: &[i32]) -> (Vec<i64>, Vec<i32>, Vec<usize>, Vec<usize>) {
    let len = abstract_locs.len() + 1;
    let times = (0..agents)
        .flat_map(|_| (0..len as i64).map(|h| h * HOUR))
        .collect();
    let locs = (0..agents)
        .flat_map(|_| std::iter::once(0).chain(abstract_locs.iter().copied()))
        .collect();
    let starts = (0..agents).map(|a| a * len).collect();
    let ends = (0..agents).map(|a| (a + 1) * len).collect();
    (times, locs, starts, ends)
}

#[test]
fn ditras_follows_the_diary_between_home_and_away() {
    let abstract_locs = [1, 1, 0, 2, 0, 3, 1, 1, 1, 1, 0, 2, 1];
    let (times, locs, starts, ends) = diary(3, &abstract_locs);
    let homes = [0, 3, 5];
    for rho in [0.0, 1.0] {
        let run = || {
            simulate_ditras_agents_impl(
                &LATS,
                &LNGS,
                &MASS,
                &times,
                &locs,
                &starts,
                &ends,
                "power_law",
                -2.0,
                1.0,
                1.0,
                rho,
                0.0,
                0,
                100 * HOUR,
                3,
                Some(8),
                Some(&homes),
            )
            .unwrap()
        };
        let result = run();
        assert_eq!(result, in_pool(1, run));
        for (agent, track) in visits(&result, 3).iter().enumerate() {
            let home = homes[agent];
            assert_eq!(track.len(), abstract_locs.len() + 1);
            assert_eq!(track[0], (home, 0));
            for (k, &(place, time)) in track.iter().enumerate().skip(1) {
                assert_eq!(time, k as i64 * HOUR);
                assert_eq!(place == home, abstract_locs[k - 1] == 0, "step {k}");
            }
            // Always exploring visits every place; never exploring keeps to one other.
            assert_eq!(distinct(track), if rho == 1.0 { 6 } else { 2 });
        }
    }
}

#[test]
fn ditras_stops_at_the_end_time_and_checks_the_diaries() {
    let (times, locs, starts, ends) = diary(2, &[1, 1, 1]);
    let run = |starts: &[usize], ends: &[usize], locs: &[i32], agents, homes: Option<&[usize]>| {
        simulate_ditras_agents_impl(
            &LATS,
            &LNGS,
            &MASS,
            &times,
            locs,
            starts,
            ends,
            "power_law",
            -2.0,
            1.0,
            1.0,
            0.6,
            0.21,
            0,
            2 * HOUR,
            agents,
            None,
            homes,
        )
    };
    let result = run(&starts, &ends, &locs, 2, None).unwrap();
    assert_eq!(
        visits(&result, 2).iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 2]
    );
    assert!(run(&starts, &ends, &locs, 0, None).unwrap().0.is_empty());
    assert!(run(&starts[..1], &ends, &locs, 2, None).is_err());
    assert!(run(&starts, &ends, &locs, 2, Some(&[0])).is_err());
    assert!(run(&[0, 5], &[4, 4], &locs, 2, None).is_err());
    assert!(run(&starts, &[4, 9], &locs, 2, None).is_err());
    assert!(run(&starts, &ends, &locs[..6], 2, None).is_err());
}

struct Social {
    rho: f64,
    alpha: f64,
    friends: bool,
}

/// `(neighbor_starts, neighbors)` of two agents.
fn pair(friends: bool) -> (Vec<usize>, Vec<usize>) {
    if friends {
        (vec![0, 1, 2], vec![1, 0])
    } else {
        (vec![0, 0, 0], Vec::new())
    }
}

/// Two agents with homes at places 0 and 3, moving once an hour for `moves` hours.
fn sts(social: Social, moves: usize, distances: &[f64]) -> Vec<Vec<(usize, i64)>> {
    let (starts, neighbors) = pair(social.friends);
    let (times, locs, diary_starts, diary_ends) = diary(2, &vec![1; moves]);
    let run = || {
        simulate_sts_epr_impl(
            &LATS,
            &LNGS,
            &MASS,
            distances,
            &starts,
            &neighbors,
            &times,
            &locs,
            &diary_starts,
            &diary_ends,
            social.rho,
            0.0,
            social.alpha,
            0,
            1000 * HOUR,
            HOUR,
            HOUR,
            2,
            Some(6),
            Some(&[0, 3]),
            false,
        )
        .unwrap()
    };
    let result = run();
    assert_eq!(result, in_pool(1, run));
    let order: Vec<(i64, i64)> = result
        .3
        .iter()
        .copied()
        .zip(result.0.iter().copied())
        .collect();
    assert!(order.is_sorted());
    let tracks = visits(&result, 2);
    assert!(tracks.iter().all(|t| t.len() == moves + 1));
    tracks
}

#[test]
fn sts_epr_without_exploration_or_friends_stays_home() {
    let tracks = sts(
        Social {
            rho: 0.0,
            alpha: 0.0,
            friends: false,
        },
        8,
        &[],
    );
    assert!(tracks[0].iter().all(|v| v.0 == 0));
    assert!(tracks[1].iter().all(|v| v.0 == 3));
}

#[test]
fn sts_epr_exploration_visits_new_places_until_none_are_left() {
    let distances: Vec<f64> = LATS
        .iter()
        .flat_map(|a| LATS.iter().map(move |b| (a - b).abs() * 111.0))
        .collect();
    for distances in [&[][..], &distances[..]] {
        let tracks = sts(
            Social {
                rho: 1.0,
                alpha: 0.0,
                friends: false,
            },
            12,
            distances,
        );
        for track in tracks {
            assert_eq!(distinct(&track[..6]), 6);
            assert_eq!(distinct(&track), 6);
        }
    }
}

#[test]
fn sts_epr_social_exploration_copies_a_friend() {
    let tracks = sts(
        Social {
            rho: 1.0,
            alpha: 1.0,
            friends: true,
        },
        6,
        &[],
    );
    // The only place the friend knows that the agent does not is the friend's home.
    assert_eq!(tracks[0][1].0, 3);
    assert_eq!(tracks[1][1].0, 0);
}

#[test]
fn sts_epr_input_is_validated_and_starts_follow_relevance() {
    let relevance = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
    let run = |n: usize, distances: &[f64], starts: &[usize], relevance: &[f64], by_relevance| {
        simulate_sts_epr_impl(
            &LATS[..n],
            &LNGS[..n],
            &relevance[..n],
            distances,
            starts,
            &[],
            &[],
            &[],
            &[],
            &[],
            0.6,
            0.21,
            0.2,
            0,
            HOUR,
            HOUR,
            HOUR,
            5,
            None,
            None,
            by_relevance,
        )
    };
    let starts = [0; 6];
    assert!(run(2, &[], &starts, &MASS, false).is_err());
    assert!(run(6, &[1.0], &starts, &MASS, false).is_err());
    assert!(run(6, &[], &starts[..2], &MASS, false).is_err());
    let result = run(6, &[], &starts, &relevance, true).unwrap();
    assert_eq!(result.1, [LATS[4]; 5]);
    // No relevance at all: any place will do.
    assert_eq!(
        run(6, &[], &starts, &[0.0; 6], true).unwrap().0,
        [1, 2, 3, 4, 5]
    );
}

fn geosim(social: Social, window: i64, agents: usize) -> Vec<Vec<(usize, i64)>> {
    let (starts, neighbors) = if social.friends {
        pair(true)
    } else {
        (vec![0; agents + 1], Vec::new())
    };
    let result = simulate_geosim_impl(
        &LATS,
        &LNGS,
        &starts,
        &neighbors,
        social.rho,
        0.0,
        social.alpha,
        0.8,
        17.0,
        1.0,
        0,
        200 * HOUR,
        window,
        HOUR,
        agents,
        Some(12),
        Some(&[0, 3]),
    )
    .unwrap();
    visits(&result, agents)
}

#[test]
fn geosim_without_exploration_stays_home() {
    let tracks = geosim(
        Social {
            rho: 0.0,
            alpha: 0.0,
            friends: false,
        },
        0,
        2,
    );
    assert!(tracks[0].len() > 5 && tracks[0].iter().all(|v| v.0 == 0));
    assert!(tracks[1].iter().all(|v| v.0 == 3));
}

#[test]
fn geosim_exploration_covers_every_place_first() {
    let tracks = geosim(
        Social {
            rho: 1.0,
            alpha: 0.0,
            friends: false,
        },
        0,
        3,
    );
    for track in tracks {
        assert_eq!(distinct(&track[..6]), 6);
    }
}

#[test]
fn geosim_friends_visit_and_return_to_each_others_places() {
    let social = |rho| {
        geosim(
            Social {
                rho,
                alpha: 1.0,
                friends: true,
            },
            0,
            2,
        )
    };
    let tracks = social(1.0);
    // Whoever moves first goes to the friend's home, the only place to learn from them.
    let first = if tracks[0][1].1 < tracks[1][1].1 {
        0
    } else {
        1
    };
    assert_eq!(tracks[first][1].0, [3, 0][first]);
    assert!(tracks.iter().all(|t| distinct(t) == 6));
    // Never exploring and with no place in common, each stays home.
    let tracks = social(0.0);
    assert!(tracks[0].iter().all(|v| v.0 == 0) && tracks[1].iter().all(|v| v.0 == 3));
}

#[test]
fn geosim_input_is_validated() {
    let run = |n: usize, starts: &[usize]| {
        simulate_geosim_impl(
            &LATS[..n],
            &LNGS[..n],
            starts,
            &[],
            0.6,
            0.21,
            0.2,
            0.8,
            17.0,
            1.0,
            0,
            HOUR,
            HOUR,
            HOUR,
            1,
            None,
            None,
        )
    };
    assert!(run(1, &[0, 0]).is_err());
    assert!(run(6, &[0]).is_err());
    close(run(6, &[0, 0]).unwrap().0.len() as f64, 1.0);
}

#[test]
fn every_simulator_rejects_a_start_outside_the_locations() {
    let (times, locs, starts, ends) = diary(1, &[1, 0]);
    let neighbor_starts = [0, 0];
    let outside: &[usize] = &[6];
    let geosim = simulate_geosim_impl(
        &LATS,
        &LNGS,
        &neighbor_starts,
        &[],
        0.6,
        0.21,
        0.0,
        0.8,
        17.0,
        1.0,
        0,
        10 * HOUR,
        HOUR,
        HOUR,
        1,
        Some(1),
        Some(outside),
    );
    let ditras = simulate_ditras_agents_impl(
        &LATS,
        &LNGS,
        &MASS,
        &times,
        &locs,
        &starts,
        &ends,
        "power_law",
        -2.0,
        1.0,
        1.0,
        0.6,
        0.0,
        0,
        10 * HOUR,
        1,
        Some(1),
        Some(outside),
    );
    let sts_epr = simulate_sts_epr_impl(
        &LATS,
        &LNGS,
        &MASS,
        &[0.0; 36],
        &neighbor_starts,
        &[],
        &times,
        &locs,
        &starts,
        &ends,
        0.6,
        0.21,
        0.0,
        0,
        10 * HOUR,
        HOUR,
        HOUR,
        1,
        Some(1),
        Some(outside),
        false,
    );
    for error in [geosim.err(), ditras.err(), sts_epr.err()] {
        assert!(error.expect("an error").contains("starting_locs"));
    }
}
