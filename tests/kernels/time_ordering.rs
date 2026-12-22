//! Grouping rows by user in time order, checked against a stable sort.

use fastmob_core::measures::individual::time_ordering::*;
use rand::Rng;

use crate::common::rng;

const NULL: i64 = i64::MIN;

/// Rows of each present code, ordered by (timestamp, row).
fn reference(codes: &[u32], times: &[i64], groups: usize) -> OrderedIndexRanges {
    let mut per_group = vec![Vec::new(); groups];
    for (row, &code) in codes.iter().enumerate() {
        per_group[code as usize].push(row as u64);
    }
    let (mut indices, mut ranges) = (Vec::new(), Vec::new());
    for mut rows in per_group {
        if rows.is_empty() {
            continue;
        }
        rows.sort_by_key(|&row| (times[row as usize], row));
        let start = indices.len() as u64;
        indices.extend(rows);
        ranges.push((start, indices.len() as u64));
    }
    (indices, ranges)
}

#[track_caller]
fn check(codes: &[u32], times: &[i64], groups: usize) {
    let actual = time_ordered_indices_for_u32_codes(codes, times, groups).unwrap();
    assert!(actual == reference(codes, times, groups));
}

/// `n` timestamps that are multiples of `unit`, some of them null.
fn times(n: usize, unit: i64, nulls: bool, seed: u64) -> Vec<i64> {
    let mut rng = rng(seed);
    (0..n)
        .map(|_| {
            if nulls && rng.gen_bool(0.05) {
                NULL
            } else {
                rng.gen_range(-500..5000i64) * unit
            }
        })
        .collect()
}

fn codes(n: usize, groups: u32, seed: u64) -> Vec<u32> {
    let mut rng = rng(seed);
    (0..n).map(|_| rng.gen_range(0..groups)).collect()
}

#[test]
fn every_timestamp_resolution_sorts_the_same_way() {
    for unit in [1_000_000_000, 1_000_000, 1_000, 1, 7] {
        for nulls in [false, true] {
            check(&codes(300, 5, 1), &times(300, unit, nulls, 2), 5);
        }
    }
}

#[test]
fn a_time_span_too_wide_to_pack_is_still_sorted() {
    let times = [i64::MAX, -1, NULL, i64::MIN + 1, 3, i64::MAX];
    check(&[0, 1, 0, 1, 0, 0], &times, 2);
    let (indices, ranges) = time_ordered_indices_single_user(&times);
    assert_eq!(indices, [2, 3, 1, 4, 0, 5]);
    assert_eq!(ranges, [(0, 6)]);
}

#[test]
fn large_groups_and_many_groups_sort_correctly() {
    // One large group among several (both time layouts), and more groups than are ordered by size.
    let n = 200_000;
    let mut skewed = codes(n, 4, 3);
    skewed.iter_mut().take(150_000).for_each(|c| *c = 0);
    check(&skewed, &times(n, 1_000, true, 4), 4);
    check(&codes(n, 10_000, 5), &times(n, 1, false, 6), 10_000);
    let mut wide = times(n, 7, false, 7);
    (wide[0], wide[1]) = (i64::MAX, i64::MIN + 1);
    check(&skewed, &wide, 4);
    check(&vec![0; n], &wide, 1);
}

#[test]
fn a_single_user_is_ordered_like_one_code() {
    let times = times(1000, 1_000, true, 8);
    assert!(time_ordered_indices_single_user(&times) == reference(&[0; 1000], &times, 1));
    assert_eq!(
        time_ordered_indices_single_user(&[]),
        (Vec::new(), Vec::new())
    );
    assert_eq!(time_ordered_indices_single_user(&[NULL, NULL]).0, [0, 1]);
    assert_eq!(time_ordered_indices_single_user(&[42]).0, [0]);
}

#[test]
fn bad_codes_and_lengths_are_errors() {
    let error = |codes: &[u32], times: &[i64], groups| {
        time_ordered_indices_for_u32_codes(codes, times, groups).unwrap_err()
    };
    assert!(error(&[0], &[], 1).contains("same length"));
    assert!(error(&[0], &[1], 0).contains("greater than zero"));
    assert!(error(&[2], &[1], 2).contains("less than num_groups"));
    assert!(error(&[2], &[i64::MAX], 2).contains("less than num_groups"));
    assert_eq!(
        time_ordered_indices_for_u32_codes(&[], &[], 0).unwrap(),
        (Vec::new(), Vec::new())
    );
}

#[test]
fn run_boundaries_split_at_every_change() {
    assert_eq!(
        run_boundaries(&[5, 5, 7, 5]),
        (vec![0, 2, 3], vec![2, 3, 4])
    );
    assert_eq!(run_boundaries::<i64>(&[]), (Vec::new(), Vec::new()));
    assert_eq!(run_boundaries_i64(&[]), (Vec::new(), Vec::new()));
    assert_eq!(
        presorted_ranges_for_u32_codes(&[1, 1, 0]),
        (vec![0, 2], vec![2, 3])
    );
    // Long enough for several chunks, with runs of many lengths.
    let mut rng = rng(9);
    let mut values = Vec::new();
    while values.len() < 200_000 {
        let value = values.len() as i64;
        let length = rng.gen_range(1..40);
        values.extend(std::iter::repeat_n(value, length));
    }
    let starts: Vec<u64> = (0..values.len())
        .filter(|&i| i == 0 || values[i] != values[i - 1])
        .map(|i| i as u64)
        .collect();
    let mut ends = starts[1..].to_vec();
    ends.push(values.len() as u64);
    assert!(run_boundaries_i64(&values) == (starts, ends));
}

#[test]
fn a_value_in_two_runs_means_the_column_is_not_grouped() {
    let grouped = [3, 3, 1, 1];
    let split = [3, 1, 3];
    assert!(runs_are_grouped(&grouped, &run_boundaries(&grouped).0));
    assert!(!runs_are_grouped(&split, &run_boundaries(&split).0));
}

#[test]
fn time_order_is_validated_overall_and_per_user() {
    assert!(validate_non_decreasing_timestamps(&[]));
    assert!(validate_non_decreasing_timestamps(&[1, 1, 2]));
    assert!(!validate_non_decreasing_timestamps(&[2, 1]));
    let mut long: Vec<i64> = (0..100_000).collect();
    assert!(validate_non_decreasing_timestamps(&long));
    long[70_000] = 0;
    assert!(!validate_non_decreasing_timestamps(&long));

    // Time may go back between users, not inside one.
    assert!(validate_non_decreasing_within_ends(
        &[5, 6, 1, 2],
        &[2, 2, 4]
    ));
    assert!(!validate_non_decreasing_within_ends(&[6, 5, 1, 2], &[2, 4]));
    assert!(!validate_non_decreasing_within_ends(&[1], &[2]));
}

#[test]
fn splitting_ordered_ranges_keeps_the_ends() {
    let (indices, ends) = split_ordered_index_ranges((vec![1, 0, 2], vec![(0, 2), (2, 3)]));
    assert_eq!(indices, [1, 0, 2]);
    assert_eq!(ends, [2, 3]);
}
