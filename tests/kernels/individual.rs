//! Per-user measures, on shuffled users with invalid rows and on the same data presorted.

use std::collections::BTreeMap;

use fastmob_core::measures::individual::individual_mobility_network::*;
use fastmob_core::measures::individual::jump_lengths::*;
use fastmob_core::measures::individual::location_frequency::*;
use fastmob_core::measures::individual::max_distance_from_point::*;
use fastmob_core::measures::individual::maximum_distance::*;
use fastmob_core::measures::individual::radius_of_gyration::*;
use fastmob_core::measures::individual::recency_rank::*;
use fastmob_core::measures::individual::spatial_counts::*;
use fastmob_core::measures::individual::total_distance::*;
use fastmob_core::measures::individual::uncorrelated_entropy::*;
use fastmob_core::measures::individual::waiting_times::*;

use crate::common::{Trips, close, close_all, distance_km};

type Point = (f64, f64);

/// `(point, visits)` of the rows, most visited first, then by latitude and longitude.
fn frequencies(trips: &Trips, rows: &[usize]) -> Vec<(Point, u64)> {
    let mut counts: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for &row in rows {
        let (lat, lng) = trips.point(row);
        *counts.entry((lat.to_bits(), lng.to_bits())).or_default() += 1;
    }
    let mut list: Vec<(Point, u64)> = counts
        .into_iter()
        .map(|((lat, lng), n)| ((f64::from_bits(lat), f64::from_bits(lng)), n))
        .collect();
    list.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(a.0.0.total_cmp(&b.0.0))
            .then(a.0.1.total_cmp(&b.0.1))
    });
    list
}

/// The distinct points of the rows, most recently visited first.
fn by_recency(trips: &Trips, rows: &[usize]) -> Vec<Point> {
    let mut points: Vec<Point> = Vec::new();
    for &row in rows.iter().rev() {
        if !points.contains(&trips.point(row)) {
            points.push(trips.point(row));
        }
    }
    points
}

/// Root mean square distance from the mean latitude and longitude; 0 without points.
fn gyration(trips: &Trips, rows: &[usize]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    let n = rows.len() as f64;
    let centre = (
        rows.iter().map(|&i| trips.lats[i]).sum::<f64>() / n,
        rows.iter().map(|&i| trips.lngs[i]).sum::<f64>() / n,
    );
    let squares = rows
        .iter()
        .map(|&i| distance_km(centre, trips.point(i)).powi(2));
    (squares.sum::<f64>() / n).sqrt()
}

fn longest(steps: &[f64]) -> f64 {
    steps.iter().copied().fold(f64::NAN, f64::max)
}

/// Both layouts of the same data: `(shuffled with invalid rows, presorted and clean)`.
fn data() -> (Trips, Trips) {
    (Trips::random(), Trips::presorted())
}

/// Splits `values` at cumulative `ends`.
fn split<T: Clone>(values: &[T], ends: &[usize]) -> Vec<Vec<T>> {
    let mut start = 0;
    ends.iter()
        .map(|&end| {
            let part = values[start..end].to_vec();
            start = end;
            part
        })
        .collect()
}

#[test]
fn radius_of_gyration_is_the_rms_distance_from_the_centroid() {
    let (raw, sorted) = data();
    let (values, has_points) = radius_of_gyration_indexed_impl(
        &raw.lats,
        &raw.lngs,
        &raw.indices,
        &raw.ends,
        Some(&raw.valid),
    );
    let expected: Vec<f64> = (0..raw.users())
        .map(|u| gyration(&raw, &raw.usable(u)))
        .collect();
    close_all(&values, &expected);
    let expected: Vec<bool> = (0..raw.users())
        .map(|u| !raw.usable(u).is_empty())
        .collect();
    assert_eq!(has_points, expected);

    let (values, has_points) =
        radius_of_gyration_presorted_impl(&sorted.lats, &sorted.lngs, &sorted.ends);
    let expected: Vec<f64> = (0..sorted.users())
        .map(|u| gyration(&sorted, sorted.rows(u)))
        .collect();
    close_all(&values, &expected);
    assert_eq!(has_points, [false, true, true, true, true, true, true]);

    let (lats, lngs) = (&sorted.lats, &sorted.lngs);
    close(rog_for_presorted_slices(lats, lngs, 6, 46), expected[4]);
    close(
        rog_for_indexed_slice(lats, lngs, &sorted.indices, 6, 46),
        expected[4],
    );
}

#[test]
fn jump_lengths_are_the_steps_between_usable_points() {
    let (raw, sorted) = data();
    let indices: Vec<u64> = raw.indices.iter().map(|&i| i as u64).collect();
    let ends: Vec<u64> = raw.ends.iter().map(|&i| i as u64).collect();
    let (starts, value_ends, values) =
        jump_lengths_indexed_impl(&raw.lats, &raw.lngs, &indices, &ends, Some(&raw.valid)).unwrap();
    assert_eq!(starts.len(), raw.users());
    assert_eq!(starts[1..], value_ends[..raw.users() - 1]);
    for (user, jumps) in split(&values, &value_ends).iter().enumerate() {
        close_all(jumps, &raw.steps(&raw.usable(user)));
    }
    let range = jump_lengths_for_indexed_range(
        &raw.lats,
        &raw.lngs,
        &indices,
        ends[3],
        ends[4],
        Some(&raw.valid),
    );
    close_all(&range, &raw.steps(&raw.usable(4)));

    let (_, value_ends, values) =
        jump_lengths_presorted_impl(&sorted.lats, &sorted.lngs, &sorted.ends).unwrap();
    for (user, jumps) in split(&values, &value_ends).iter().enumerate() {
        close_all(jumps, &sorted.steps(sorted.rows(user)));
    }

    let all = jump_lengths_km(sorted.lats.clone(), sorted.lngs.clone()).unwrap();
    close_all(&all, &sorted.steps(&sorted.indices));
    assert!(jump_lengths_km(Vec::new(), Vec::new()).unwrap().is_empty());
    assert!(jump_lengths_km(vec![0.0], Vec::new()).is_err());
    let mask = [true];
    assert!(jump_lengths_indexed_impl(&raw.lats, &raw.lngs, &indices, &ends, Some(&mask)).is_err());
}

#[test]
fn total_and_maximum_distance_summarise_the_steps() {
    let (raw, sorted) = data();
    let total = total_distance_indexed_impl(
        &raw.lats,
        &raw.lngs,
        &raw.indices,
        &raw.ends,
        Some(&raw.valid),
    )
    .unwrap();
    let maximum = maximum_distance_indexed_impl(
        &raw.lats,
        &raw.lngs,
        &raw.indices,
        &raw.ends,
        Some(&raw.valid),
    )
    .unwrap();
    let steps: Vec<Vec<f64>> = (0..raw.users())
        .map(|u| raw.steps(&raw.usable(u)))
        .collect();
    let sums: Vec<f64> = steps.iter().map(|s| s.iter().sum()).collect();
    let maxima: Vec<f64> = steps.iter().map(|s| longest(s)).collect();
    close_all(&total, &sums);
    close_all(&maximum, &maxima);

    let steps: Vec<Vec<f64>> = (0..sorted.users())
        .map(|u| sorted.steps(sorted.rows(u)))
        .collect();
    let sums: Vec<f64> = steps.iter().map(|s| s.iter().sum()).collect();
    let maxima: Vec<f64> = steps.iter().map(|s| longest(s)).collect();
    let (lats, lngs, ends) = (&sorted.lats, &sorted.lngs, &sorted.ends);
    close_all(
        &total_distance_presorted_impl(lats, lngs, ends).unwrap(),
        &sums,
    );
    close_all(
        &total_distance_impl(lats, lngs, &sorted.ranges()).unwrap(),
        &sums,
    );
    close_all(&maximum_distance_impl(lats, lngs, ends).unwrap(), &maxima);
    close_all(
        &maximum_distance_ranges_impl(lats, lngs, &sorted.ranges()).unwrap(),
        &maxima,
    );
}

#[test]
fn max_distance_from_home_is_the_farthest_point() {
    let (raw, sorted) = data();
    let home_lats = vec![48.0; raw.users()];
    let home_lngs = vec![2.0; raw.users()];
    let farthest = |trips: &Trips, rows: Vec<usize>| {
        rows.iter()
            .map(|&i| distance_km((48.0, 2.0), trips.point(i)))
            .fold(0.0, f64::max)
    };
    // These kernels skip only masked rows, so use data whose coordinates are all finite.
    let masked: Vec<bool> = raw
        .lats
        .iter()
        .zip(&raw.lngs)
        .zip(&raw.valid)
        .map(|((lat, lng), &v)| v && lat.is_finite() && lng.is_finite())
        .collect();
    let expected: Vec<f64> = (0..raw.users())
        .map(|u| farthest(&raw, raw.usable(u)))
        .collect();
    let indexed = max_distance_from_point_indexed_impl(
        &home_lats,
        &home_lngs,
        &raw.lats,
        &raw.lngs,
        &raw.indices,
        &raw.ends,
        Some(&masked),
    )
    .unwrap();
    close_all(&indexed, &expected);

    let expected: Vec<f64> = (0..sorted.users())
        .map(|u| farthest(&sorted, sorted.rows(u).to_vec()))
        .collect();
    let (lats, lngs) = (&sorted.lats, &sorted.lngs);
    let ranges =
        max_distance_from_point_impl(&home_lats, &home_lngs, lats, lngs, &sorted.ranges()).unwrap();
    close_all(&ranges, &expected);
    let ends = max_distance_from_point_from_ends_impl(
        &home_lats,
        &home_lngs,
        lats,
        lngs,
        &sorted.ends,
        None,
    )
    .unwrap();
    close_all(&ends, &expected);
    // A mask leaves out the masked rows.
    let none = vec![false; lats.len()];
    let ends = max_distance_from_point_from_ends_impl(
        &home_lats,
        &home_lngs,
        lats,
        lngs,
        &sorted.ends,
        Some(&none),
    )
    .unwrap();
    assert_eq!(ends, vec![0.0; sorted.users()]);
}

#[test]
fn max_distance_from_home_needs_one_home_per_user() {
    let one = [0.0];
    let two = [0.0, 0.0];
    assert!(max_distance_from_point_impl(&one, &two, &one, &one, &[(0, 1)]).is_err());
    assert!(max_distance_from_point_impl(&two, &two, &one, &one, &[(0, 1)]).is_err());
    assert!(max_distance_from_point_impl(&one, &one, &two, &one, &[(0, 1)]).is_err());
    assert!(max_distance_from_point_from_ends_impl(&two, &two, &one, &one, &[1], None).is_err());
    assert!(
        max_distance_from_point_indexed_impl(&two, &two, &one, &one, &[0], &[1], None).is_err()
    );
}

#[test]
fn location_frequency_counts_and_orders_each_users_locations() {
    let (raw, sorted) = data();
    for (trips, presorted) in [(&raw, false), (&sorted, true)] {
        let expected: Vec<Vec<(Point, u64)>> = (0..trips.users())
            .map(|u| frequencies(trips, &trips.usable(u)))
            .collect();
        let flat: Vec<(usize, Point, u64)> = expected
            .iter()
            .enumerate()
            .flat_map(|(u, list)| list.iter().map(move |&(p, n)| (u, p, n)))
            .collect();
        let lats: Vec<f64> = flat.iter().map(|x| (x.1).0).collect();
        let lngs: Vec<f64> = flat.iter().map(|x| (x.1).1).collect();
        let users: Vec<usize> = flat.iter().map(|x| x.0).collect();
        let ranks: Vec<u64> = expected
            .iter()
            .flat_map(|list| 1..=list.len() as u64)
            .collect();
        let totals: Vec<u64> = expected
            .iter()
            .map(|list| list.iter().map(|x| x.1).sum())
            .collect();
        let shares: Vec<f64> = flat
            .iter()
            .map(|x| x.2 as f64 / totals[x.0] as f64)
            .collect();
        let rank_means = |values: &[f64]| -> Vec<f64> {
            let most = expected.iter().map(Vec::len).max().unwrap();
            (0..most)
                .map(|rank| {
                    let at: Vec<f64> = values
                        .iter()
                        .zip(&ranks)
                        .filter(|&(_, &r)| r == rank as u64 + 1)
                        .map(|(&v, _)| v)
                        .collect();
                    at.iter().sum::<f64>() / at.len() as f64
                })
                .collect()
        };
        let counts: Vec<f64> = flat.iter().map(|x| x.2 as f64).collect();
        let (la, ln, mask) = (&trips.lats, &trips.lngs, Some(trips.valid.as_slice()));
        let finite_and_valid = |i: usize| trips.valid[i];
        let (indices, ends) = (&trips.indices, &trips.ends);

        let values = |normalize| {
            if presorted {
                location_frequency_presorted_values_impl(la, ln, ends, normalize, mask).unwrap()
            } else {
                location_frequency_indexed_values_impl(la, ln, indices, ends, normalize, mask)
                    .unwrap()
            }
        };
        for (normalize, wanted) in [(false, &counts), (true, &shares)] {
            let result = values(normalize);
            assert_eq!((&result.0, &result.1, &result.3), (&lats, &lngs, &users));
            close_all(&result.2, wanted);
            close_all(&result.6, &rank_means(wanted));
            assert_eq!(result.4.len(), trips.users());
            assert_eq!(result.5.last(), Some(&flat.len()));
        }

        let rank = if presorted {
            frequency_rank_presorted_impl(la, ln, ends, mask).unwrap()
        } else {
            frequency_rank_indexed_impl(la, ln, indices, ends, mask).unwrap()
        };
        assert_eq!(
            rank,
            (lats.clone(), lngs.clone(), ranks.clone(), users.clone())
        );

        // The predicate variants agree with the mask variants.
        if presorted {
            let result = location_frequency_presorted_values_with_row_validity_impl(
                la,
                ln,
                ends,
                true,
                finite_and_valid,
            )
            .unwrap();
            assert_eq!(result, values(true));
            let ranked = frequency_rank_presorted_with_row_validity_impl(la, ln, ends, |_| true);
            assert_eq!(ranked.unwrap(), rank);
            let locs =
                location_frequency_locs_for_presorted_with_row_validity_impl(la, ln, ends, |_| {
                    true
                })
                .unwrap();
            assert_eq!(locs.concat().len(), flat.len());
        } else {
            let data = location_frequency_indexed_impl(la, ln, indices, ends, mask).unwrap();
            assert_eq!((&data.0, &data.1), (&lats, &lngs));
            assert_eq!(data.2, flat.iter().map(|x| x.2).collect::<Vec<_>>());
            let same = location_frequency_indexed_with_row_validity_impl(
                la,
                ln,
                indices,
                ends,
                finite_and_valid,
            )
            .unwrap();
            assert_eq!(same, data);
            let result = location_frequency_indexed_values_with_row_validity_impl(
                la,
                ln,
                indices,
                ends,
                true,
                finite_and_valid,
            )
            .unwrap();
            assert_eq!(result, values(true));
            let ranked = frequency_rank_indexed_with_row_validity_impl(
                la,
                ln,
                indices,
                ends,
                finite_and_valid,
            );
            assert_eq!(ranked.unwrap(), rank);
        }
    }
}

#[test]
fn recency_rank_lists_distinct_locations_latest_first() {
    let (raw, sorted) = data();
    for (trips, presorted) in [(&raw, false), (&sorted, true)] {
        let expected: Vec<Vec<Point>> = (0..trips.users())
            .map(|u| by_recency(trips, &trips.usable(u)))
            .collect();
        let lats: Vec<f64> = expected.concat().iter().map(|p| p.0).collect();
        let lngs: Vec<f64> = expected.concat().iter().map(|p| p.1).collect();
        let ranks: Vec<u64> = expected
            .iter()
            .flat_map(|list| 1..=list.len() as u64)
            .collect();
        let users: Vec<usize> = (0..trips.users())
            .flat_map(|u| std::iter::repeat_n(u, expected[u].len()))
            .collect();
        let (la, ln, mask) = (&trips.lats, &trips.lngs, Some(trips.valid.as_slice()));
        let result = if presorted {
            recency_rank_presorted_impl(la, ln, &trips.ends, mask).unwrap()
        } else {
            let grouped =
                recency_rank_indexed_impl(la, ln, &trips.indices, &trips.ends, mask).unwrap();
            assert_eq!((&grouped.0, &grouped.1), (&lats, &lngs));
            assert_eq!(grouped.3.last(), Some(&lats.len()));
            recency_rank_indexed_values_impl(la, ln, &trips.indices, &trips.ends, mask).unwrap()
        };
        assert_eq!(result, (lats, lngs, ranks, users));
    }
}

#[test]
fn visits_and_locations_are_counted_per_user() {
    let (raw, sorted) = data();
    let n = raw.lats.len();
    let visits =
        number_of_visits_indexed_impl(n, &raw.indices, &raw.ends, Some(&raw.valid)).unwrap();
    let expected: Vec<u64> = (0..raw.users())
        .map(|u| raw.rows(u).iter().filter(|&&i| raw.valid[i]).count() as u64)
        .collect();
    assert_eq!(visits, expected);
    let all: Vec<u64> = (0..raw.users()).map(|u| raw.rows(u).len() as u64).collect();
    assert_eq!(
        number_of_visits_indexed_impl(n, &raw.indices, &raw.ends, None).unwrap(),
        all
    );
    assert_eq!(number_of_visits_impl(n, &sorted.ranges()).unwrap(), all);
    assert_eq!(number_of_visits_from_ends_impl(n, &raw.ends).unwrap(), all);

    let distinct = |trips: &Trips, rows: &[usize]| frequencies(trips, rows).len() as u64;
    let locations = number_of_locations_indexed_impl(
        &raw.lats,
        &raw.lngs,
        &raw.indices,
        &raw.ends,
        Some(&raw.valid),
    )
    .unwrap();
    let expected: Vec<u64> = (0..raw.users())
        .map(|u| distinct(&raw, &raw.usable(u)))
        .collect();
    assert_eq!(locations, expected);
    let expected: Vec<u64> = (0..sorted.users())
        .map(|u| distinct(&sorted, sorted.rows(u)))
        .collect();
    let (lats, lngs) = (&sorted.lats, &sorted.lngs);
    assert_eq!(
        number_of_locations_impl(lats, lngs, &sorted.ranges()).unwrap(),
        expected
    );
    assert_eq!(
        number_of_locations_from_ends_impl(lats, lngs, &sorted.ends).unwrap(),
        expected
    );
}

#[test]
fn uncorrelated_entropy_is_the_shannon_entropy_of_visit_shares() {
    // Shares 1/2, 1/4, 1/4 (1.5 bits), a single location, and no usable row.
    let lats = [1.0, 2.0, 1.0, 3.0, 5.0, 5.0, f64::NAN];
    let lngs = [0.0; 7];
    let indices = [0, 1, 2, 3, 4, 5, 6];
    let ends = [4, 6, 7];
    let entropy = |normalize| {
        uncorrelated_entropy_indexed_impl(&lats, &lngs, &indices, &ends, normalize, None).unwrap()
    };
    close_all(&entropy(false), &[1.5, 0.0, 0.0]);
    close_all(&entropy(true), &[1.5 / 3f64.log2(), 0.0, 0.0]);
}

#[test]
fn waiting_times_are_the_gaps_between_timed_rows() {
    let (raw, sorted) = data();
    let gaps = |times: &[f64], rows: &[usize]| -> Vec<f64> {
        rows.windows(2).map(|w| times[w[1]] - times[w[0]]).collect()
    };
    let mut times = raw.times.clone();
    times[raw.rows(4)[3]] = f64::NAN;
    for (times, mask) in [
        (&raw.times, None),
        (&times, None),
        (&times, Some(raw.valid.as_slice())),
    ] {
        let expected: Vec<Vec<f64>> = (0..raw.users())
            .map(|u| {
                let rows: Vec<usize> = raw
                    .rows(u)
                    .iter()
                    .copied()
                    .filter(|&i| mask.is_none_or(|m| m[i]) && times[i].is_finite())
                    .collect();
                gaps(times, &rows)
            })
            .collect();
        let (starts, ends, values) =
            waiting_times_indexed_impl(times, &raw.indices, &raw.ends, mask).unwrap();
        assert_eq!(starts.len(), raw.users());
        assert_eq!(split(&values, &ends), expected);
        let flat = waiting_times_indexed_flat_impl(times, &raw.indices, &raw.ends, mask).unwrap();
        assert_eq!(flat, expected.concat());
    }

    let expected: Vec<Vec<f64>> = (0..sorted.users())
        .map(|u| gaps(&sorted.times, sorted.rows(u)))
        .collect();
    let (_, ends, values) = waiting_times_impl(&sorted.times, &sorted.ends).unwrap();
    assert_eq!(split(&values, &ends), expected);
    assert_eq!(
        waiting_times_flat_impl(&sorted.times, &sorted.ends).unwrap(),
        expected.concat()
    );
    let owned = waiting_times_seconds(sorted.times.clone(), sorted.ends.clone()).unwrap();
    assert_eq!(owned.2, expected.concat());
    assert_eq!(waiting_times_for_range(&[1.0, 4.0, 9.0], 0, 3), [3.0, 5.0]);
    assert_eq!(
        waiting_times_for_indexed_range(&[9.0, 4.0, 1.0], &[2, 1, 0], 1, 3),
        [5.0]
    );
}

#[test]
fn the_mobility_network_counts_moves_between_usable_points() {
    let (a, b, c) = ((1.0, 1.0), (2.0, 2.0), (3.0, 3.0));
    // User 0: a b a b b (NaN) c; user 1: no rows; user 2: c c.
    let points = [a, b, a, b, b, (f64::NAN, 0.0), c, c, c];
    let lats: Vec<f64> = points.iter().map(|p| p.0).collect();
    let lngs: Vec<f64> = points.iter().map(|p| p.1).collect();
    let ends = [7, 7, 9];
    let expected = |self_loops| {
        let mut edges = vec![(a, b, 2u64, 0usize), (b, a, 1, 0), (b, c, 1, 0)];
        if self_loops {
            edges.insert(2, (b, b, 1, 0));
            edges.push((c, c, 1, 2));
        }
        (
            edges.iter().map(|e| (e.0).0).collect::<Vec<_>>(),
            edges.iter().map(|e| (e.0).1).collect::<Vec<_>>(),
            edges.iter().map(|e| (e.1).0).collect::<Vec<_>>(),
            edges.iter().map(|e| (e.1).1).collect::<Vec<_>>(),
            edges.iter().map(|e| e.2).collect::<Vec<_>>(),
            edges.iter().map(|e| e.3).collect::<Vec<_>>(),
        )
    };
    // Scrambled storage, visited in the same order through indices.
    let order = [8, 2, 5, 0, 1, 7, 3, 6, 4];
    let scrambled_lats: Vec<f64> = order.iter().map(|&i| lats[i]).collect();
    let scrambled_lngs: Vec<f64> = order.iter().map(|&i| lngs[i]).collect();
    let indices: Vec<usize> = (0..9)
        .map(|row| order.iter().position(|&i| i == row).unwrap())
        .collect();
    for self_loops in [false, true] {
        let presorted =
            individual_mobility_network_presorted_impl(&lats, &lngs, &ends, self_loops, None);
        assert_eq!(presorted.unwrap(), expected(self_loops));
        let indexed = individual_mobility_network_indexed_impl(
            &scrambled_lats,
            &scrambled_lngs,
            &indices,
            &ends,
            self_loops,
            None,
        );
        assert_eq!(indexed.unwrap(), expected(self_loops));
    }
    // Masking the first b leaves user 0 with a a b b c.
    let mask = [true, false, true, true, true, true, true, true, true];
    let masked =
        individual_mobility_network_presorted_impl(&lats, &lngs, &ends, false, Some(&mask))
            .unwrap();
    assert_eq!(masked.0, [1.0, 2.0]);
    assert_eq!(masked.2, [2.0, 3.0]);
    assert_eq!(masked.4, [1, 1]);
    assert!(
        individual_mobility_network_presorted_impl(&lats, &lngs, &ends, false, Some(&[])).is_err()
    );
}
