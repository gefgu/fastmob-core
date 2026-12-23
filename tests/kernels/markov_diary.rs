//! The steps the diary fit is made of: counting transitions, normalising rows, accumulating them.

use fastmob_core::models::markov_diary::{
    markov_diary_build_cdf_impl, markov_diary_normalize_impl, markov_diary_update_chain_impl,
};

#[test]
fn diary_chain_counts_transitions_between_home_and_away() {
    // Two slots a day give the states (slot 0 away, slot 0 home, slot 1 away, slot 1 home).
    // Ranks: 1 is home. The day reads home, home, away, away, home.
    let mut counts = [0.0; 16];

    markov_diary_update_chain_impl(&[1, 1, 2, 2, 1], 0, &mut counts, 2).unwrap();

    let mut expected = [0.0; 16];
    expected[4 + 3] = 1.0; // home at slot 0 -> home at slot 1
    expected[3 * 4 + 2] = 1.0; // home at slot 1 -> a stay of two slots, ending in slot 1, away
    expected[2 * 4 + 1] = 1.0; // away at slot 1 -> home at slot 0
    assert_eq!(counts, expected);
}

#[test]
fn diary_rows_are_normalized_then_accumulated() {
    let mut rows = [0.0; 16];
    rows[..4].copy_from_slice(&[1.0, 3.0, 0.0, 0.0]);

    markov_diary_normalize_impl(&mut rows, 4);
    let cumulative = markov_diary_build_cdf_impl(&rows, 4);

    assert_eq!(rows[..4], [0.25, 0.75, 0.0, 0.0]);
    assert_eq!(cumulative[..4], [0.25, 1.0, 1.0, 1.0]);
    assert!(rows[4..].iter().chain(&cumulative[4..]).all(|&x| x == 0.0));
}
