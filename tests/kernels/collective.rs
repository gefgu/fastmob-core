//! Collective and evaluation measures.

use fastmob_core::measures::collective::square_displacement::*;
use fastmob_core::measures::collective::visitation_law::visitation_distances_km;
use fastmob_core::measures::evaluation::cpc::*;
use fastmob_core::measures::evaluation::wasserstein::empirical_wasserstein_1d;
use rand::Rng;

use crate::common::{KM_PER_DEGREE, close, close_all, distance_km, rng};

#[test]
fn mean_square_displacement_averages_each_users_displacement_after_the_delay() {
    // Latitudes along a meridian, so displacements are multiples of one degree.
    let lats = [0.0, 3.0, 5.0, 9.0, 10.0, 12.0, f64::NAN, 0.0];
    let lngs = [0.0; 8];
    let times = [0.0, 50.0, 100.0, 101.0, 0.0, 10.0, 0.0, f64::NAN];
    let indices = [0, 1, 2, 3, 4, 5, 6, 7];
    // User 0 ends at 5 degrees, user 1 at 2, user 2 has no usable row.
    let msd = |delta, mask| {
        mean_square_displacement_indexed_impl(
            &lats,
            &lngs,
            &times,
            &indices,
            &[4, 6, 8],
            delta,
            mask,
        )
        .unwrap()
    };
    close(msd(100.0, None), (25.0 + 4.0) / 2.0 * KM_PER_DEGREE.powi(2));
    close(msd(0.0, None), 0.0);
    let mask = [false, true, true, true, false, false, true, true];
    close(msd(100.0, Some(&mask)), 36.0 * KM_PER_DEGREE.powi(2));
    assert_eq!(msd(100.0, Some(&[false; 8])), 0.0);
    assert!(
        mean_square_displacement_indexed_impl::<f64>(&lats, &lngs, &[], &indices, &[8], 1.0, None)
            .is_err()
    );
    close(
        square_displacement_km2(0.0, 0.0, 2.0, 0.0),
        4.0 * KM_PER_DEGREE.powi(2),
    );
}

#[test]
fn visitation_distances_are_home_to_location() {
    let homes = [(0.0, 0.0), (48.0, 2.0)];
    let places = [(1.0, 0.0), (48.5, 2.5)];
    let split = |p: &[(f64, f64)]| -> (Vec<f64>, Vec<f64>) { p.iter().copied().unzip() };
    let (a, b) = split(&homes);
    let (c, d) = split(&places);
    let got = visitation_distances_km(a.clone(), b.clone(), c.clone(), d.clone()).unwrap();
    close_all(&got, &[KM_PER_DEGREE, distance_km(homes[1], places[1])]);
    let short = vec![0.0];
    assert!(visitation_distances_km(short.clone(), b.clone(), c.clone(), d.clone()).is_err());
    assert!(visitation_distances_km(a.clone(), b.clone(), short.clone(), d).is_err());
    assert!(visitation_distances_km(a, b, short.clone(), short).is_err());
}

type Edge = (Option<u32>, Option<u32>, f64);

#[test]
fn common_part_of_commuters_is_twice_the_shared_flow() {
    let a: Vec<Edge> = vec![
        (Some(1), Some(2), 3.0),
        (Some(1), Some(2), 2.0),
        (Some(2), Some(1), 4.0),
        (Some(3), Some(3), 100.0), // self-loop
        (None, Some(1), 100.0),
        (Some(1), None, 100.0),
        (Some(9), Some(1), 0.0),
    ];
    let b: Vec<Edge> = vec![(Some(1), Some(2), 1.0), (Some(4), Some(5), 6.0)];
    // Flows 9 and 7, shared min(5, 1) = 1.
    close(
        common_part_of_commuters(a.clone(), b.clone()).unwrap(),
        2.0 / 16.0,
    );
    close(
        common_part_of_commuters(b.clone(), a.clone()).unwrap(),
        2.0 / 16.0,
    );
    assert_eq!(
        common_part_of_commuters(Vec::<Edge>::new(), Vec::new()),
        Ok(0.0)
    );

    let (counts_a, total_a) = sparse_edge_counts(a).unwrap();
    let (counts_b, total_b) = sparse_edge_counts(b).unwrap();
    assert_eq!((total_a, total_b, counts_a[&(1, 2)]), (9.0, 7.0, 5.0));
    // Links: 2 and 2, one shared.
    close(common_part_of_links_from_counts(&counts_a, &counts_b), 0.5);
    let empty = EdgeCounts::<u32>::default();
    assert_eq!(common_part_of_links_from_counts(&empty, &empty), 0.0);

    for weight in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(sparse_edge_counts([(Some(1), Some(2), weight)]).is_err());
        assert!(
            common_part_of_commuters([(Some(1), Some(2), 1.0)], [(None::<i32>, None, weight)])
                .is_err()
        );
    }
}

#[test]
fn common_part_of_commuters_distance_compares_2_km_histograms() {
    // Bins [0,2), [2,4), [4,..]: a = 2, 1, 1 and b = 1, 0, 3 share 1 + 0 + 1 of a's 4.
    let a = [0.0, 1.9, 2.0, 6.0, f64::NAN, -1.0];
    let b = [0.5, 4.0, 5.0, 6.0];
    close(common_part_of_commuters_distance(&a, &b), 0.5);
    assert_eq!(common_part_of_commuters_distance(&[], &b), 0.0);
    assert_eq!(common_part_of_commuters_distance(&a, &[]), 0.0);
    assert_eq!(common_part_of_commuters_distance(&[0.0], &[0.0]), 0.0);
    assert_eq!(common_part_of_commuters_distance(&[f64::NAN], &[1.0]), 0.0);
    assert_eq!(
        common_part_of_commuters_distance(&[1.0], &[f64::INFINITY]),
        0.0
    );
}

/// Area between the two empirical CDFs, integrated piece by piece.
fn cdf_area(a: &[f64], b: &[f64]) -> f64 {
    let mut xs: Vec<f64> = a.iter().chain(b).copied().collect();
    xs.sort_by(f64::total_cmp);
    let below = |sample: &[f64], x: f64| {
        sample.iter().filter(|&&v| v <= x).count() as f64 / sample.len() as f64
    };
    xs.windows(2)
        .map(|w| (below(a, w[0]) - below(b, w[0])).abs() * (w[1] - w[0]))
        .sum()
}

#[test]
fn wasserstein_is_the_area_between_the_cdfs() {
    let mut rng = rng(5);
    for (n, m) in [(1, 1), (8, 8), (3, 7), (7, 3), (20, 13)] {
        let a: Vec<f64> = (0..n).map(|_| f64::from(rng.gen_range(-5..5))).collect();
        let b: Vec<f64> = (0..m).map(|_| f64::from(rng.gen_range(-5..5))).collect();
        close(empirical_wasserstein_1d(&a, &b).unwrap(), cdf_area(&a, &b));
    }
    assert!(empirical_wasserstein_1d(&[], &[1.0]).is_err());
    assert!(empirical_wasserstein_1d(&[1.0], &[]).is_err());
}
