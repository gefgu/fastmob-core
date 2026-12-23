//! The Lempel-Ziv entropy estimate and the predictability bound derived from it.

use fastmob_core::measures::individual::entropy::*;

use crate::common::{close, close_all};

fn entropy(sequence: &[u32], normalized: bool) -> f64 {
    let ranges = vec![(0, sequence.len() as u64)];
    real_entropy_users(sequence.to_vec(), ranges, normalized).unwrap()[0]
}

#[test]
fn never_repeating_sequences_have_maximal_entropy() {
    // No substring recurs, so every match length is 1 and the estimate is log2(n).
    for n in [2u32, 5, 64] {
        let sequence: Vec<u32> = (0..n).collect();
        close(entropy(&sequence, false), f64::from(n).log2());
        close(entropy(&sequence, true), 1.0);
    }
    assert_eq!(entropy(&[], false), 0.0);
    assert_eq!(entropy(&[7], false), 0.0);
    assert_eq!(entropy(&[7], true), 0.0);
}

#[test]
fn repetition_lowers_the_entropy() {
    let cycle: Vec<u32> = (0..64).map(|i| i % 4).collect();
    let distinct: Vec<u32> = (0..64).collect();
    let value = entropy(&cycle, false);
    assert!(
        value > 0.0 && value < 0.25 * entropy(&distinct, false),
        "{value}"
    );
    assert!(entropy(&cycle, true) < 0.1);
    // Only equality of the ids matters.
    let renamed: Vec<u32> = cycle.iter().map(|&x| 1000 - 7 * x).collect();
    close(entropy(&renamed, false), value);
}

/// `n log2(n) / sum(L)` straight from the definition: `L` at position `i` is the length of the
/// shortest stretch starting at `i` that does not occur within `sequence[..i]`, or one more than
/// what is left when every stretch does.
fn by_definition(sequence: &[u32]) -> f64 {
    let n = sequence.len();
    let total: usize = (0..n)
        .map(|i| {
            let occurred = |length: usize| {
                sequence[..i]
                    .windows(length)
                    .any(|window| window == &sequence[i..i + length])
            };
            1 + (1..=n - i).take_while(|&length| occurred(length)).count()
        })
        .sum();
    n as f64 * (n as f64).log2() / total as f64
}

#[test]
fn the_estimate_follows_its_definition() {
    close(entropy(&[0, 0, 0, 0], false), 1.0);
    close(entropy(&[0, 0, 0, 1], false), 4.0 * 2.0 / 6.0);
    close(
        entropy(&[0, 1, 0, 1, 0, 1], false),
        6.0 * 6f64.log2() / 13.0,
    );
    // Short sequences and long ones take different paths through the kernel.
    for n in [2u32, 9, 32, 33, 34, 200] {
        for places in [1u32, 2, 3, 11] {
            let sequence: Vec<u32> = (0..n)
                .map(|i| (i * i * 7 + i * 3 + i / 5) % places)
                .collect();
            close(entropy(&sequence, false), by_definition(&sequence));
        }
    }
}

#[test]
fn users_are_independent_and_ranges_are_checked() {
    let ids = vec![1, 2, 3, 4, 9, 9];
    let values = real_entropy_users(ids.clone(), vec![(0, 4), (4, 4), (4, 6)], false).unwrap();
    close_all(&values, &[2.0, 0.0, entropy(&[9, 9], false)]);
    assert!(real_entropy_users(ids.clone(), vec![(3, 2)], false).is_err());
    assert!(trajectory_predictability_batch(ids, vec![(0, 7)]).is_err());
}

#[test]
fn predictability_solves_fanos_equation() {
    let sequences: [&[u32]; 3] = [
        &[0, 1, 0, 1, 2, 0, 1, 0, 1, 3, 0, 1],
        &[0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 0],
        &[0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 2],
    ];
    for sequence in sequences {
        let (s, p, unique, steps) =
            trajectory_predictability_batch(sequence.to_vec(), vec![(0, sequence.len() as u64)])
                .unwrap();
        let mut ids = sequence.to_vec();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!((unique[0], steps[0]), (ids.len(), sequence.len()));
        close(s[0], entropy(sequence, false));
        let (p, n) = (p[0], ids.len() as f64);
        assert!(p > 1.0 / n && p < 1.0, "{p}");
        // H(p) + (1 - p) log2(N - 1) = S
        let fano = -(p * p.log2() + (1.0 - p) * (1.0 - p).log2()) + (1.0 - p) * (n - 1.0).log2();
        assert!((fano - s[0]).abs() < 1e-6, "{fano} vs {}", s[0]);
    }
}

#[test]
fn predictability_limits() {
    // Nothing repeats: entropy log2(N), so no better than a uniform guess. One location: certain.
    let ids = vec![0, 1, 2, 3, 4, 8, 8, 8, 8];
    let (_, p, unique, _) =
        trajectory_predictability_batch(ids, vec![(0, 5), (5, 9), (9, 9)]).unwrap();
    close_all(&p, &[0.2, 1.0, 1.0]);
    assert_eq!(unique, [5, 1, 0]);
}

#[test]
fn a_long_constant_sequence_matches_the_closed_form() {
    // Position i of a constant sequence repeats min(i, n - i) symbols: at most the i before it,
    // and no more than are left. These add up to n²/4.
    let n = 5_000_usize;
    let lambdas = n + n * n / 4;
    let expected = (n as f64 / lambdas as f64) * (n as f64).log2();
    assert_eq!(entropy(&vec![3; n], false), expected);
}
