//! The Markov next-location model, checked by counting matches in the sequence.

use fastmob_core::models::next_location::*;
use rand::Rng;

use crate::common::{close_all, rng};

/// `(code, probability)` of what followed the context in `sequence`, most frequent first.
fn expected(
    sequence: &[u32],
    context: &[u32],
    order: usize,
    backoff: bool,
    top_k: usize,
) -> Vec<(u32, f64)> {
    let longest = order.min(context.len());
    let follows = |length: usize| -> Vec<u32> {
        let suffix = &context[context.len() - length..];
        (length..sequence.len())
            .filter(|&i| &sequence[i - length..i] == suffix)
            .map(|i| sequence[i])
            .collect()
    };
    let shortest = if backoff { 0 } else { longest };
    let Some(next) = (shortest..=longest)
        .rev()
        .map(follows)
        .find(|next| !next.is_empty())
    else {
        return Vec::new();
    };
    let mut codes = next.clone();
    codes.sort_unstable();
    codes.dedup();
    let mut counted: Vec<(u32, usize)> = codes
        .into_iter()
        .map(|code| (code, next.iter().filter(|&&x| x == code).count()))
        .collect();
    counted.sort_by_key(|&(code, count)| (std::cmp::Reverse(count), code));
    counted
        .into_iter()
        .take(top_k)
        .map(|(code, count)| (code, count as f64 / next.len() as f64))
        .collect()
}

#[test]
fn predictions_count_what_followed_the_context() {
    let mut rng = rng(17);
    let users = 4;
    let sequences: Vec<Vec<u32>> = (0..users)
        .map(|u| (0..30 * u).map(|_| rng.gen_range(10..15)).collect())
        .collect();
    let codes: Vec<u32> = sequences.concat();
    let indices: Vec<usize> = (0..codes.len()).collect();
    let ends: Vec<usize> = sequences
        .iter()
        .scan(0, |end, s| {
            *end += s.len();
            Some(*end)
        })
        .collect();
    for order in 0..4 {
        for backoff in [false, true] {
            let config = NextLocationConfig::new(order, backoff);
            let models = markov_fit_indexed(&codes, &indices, &ends, &config).unwrap();
            for _ in 0..40 {
                // Code 15 never occurs, so long contexts holding it must back off.
                let context: Vec<u32> = (0..rng.gen_range(0..5))
                    .map(|_| rng.gen_range(10..16))
                    .collect();
                let top_k = rng.gen_range(0..4);
                let contexts = context.repeat(users);
                let starts: Vec<usize> = (0..users).map(|u| u * context.len()).collect();
                let stops: Vec<usize> = starts.iter().map(|s| s + context.len()).collect();
                let (got, probs, from, to) =
                    markov_predict_batch(&models, &contexts, &starts, &stops, top_k).unwrap();
                for user in 0..users {
                    let want = expected(&sequences[user], &context, order, backoff, top_k);
                    let range = from[user]..to[user];
                    let codes: Vec<u32> = want.iter().map(|w| w.0).collect();
                    assert_eq!(got[range.clone()], codes, "order {order}, {context:?}");
                    close_all(&probs[range], &want.iter().map(|w| w.1).collect::<Vec<_>>());
                }
            }
        }
    }
}

#[test]
fn bad_input_is_rejected() {
    let config = NextLocationConfig::new(1, true);
    assert!(markov_fit_indexed(&[1], &[1], &[1], &config).is_err());
    let models = markov_fit_indexed(&[1, 2], &[0, 1], &[2], &config).unwrap();
    assert!(markov_predict_batch(&models, &[1], &[], &[1], 1).is_err());
    assert!(markov_predict_batch(&models, &[1], &[0], &[], 1).is_err());
    assert!(markov_predict_batch(&models, &[1], &[0], &[2], 1).is_err());
    assert!(markov_predict_batch(&models, &[1], &[1], &[0], 1).is_err());
    // Each user's distinct locations are numbered with 16 bits.
    let many: Vec<u32> = (0..65_537).collect();
    let indices: Vec<usize> = (0..many.len()).collect();
    let error = markov_fit_indexed(&many, &indices, &[many.len()], &config);
    assert!(error.err().unwrap().contains("u16"));
}

#[test]
fn markov_fit_rejects_ends_that_are_reversed_or_past_the_indices() {
    let config = NextLocationConfig::new(1, true);
    for ends in [&[2, 1, 3][..], &[9]] {
        assert!(markov_fit_indexed(&[1, 2, 3], &[0, 1, 2], ends, &config).is_err());
    }
}
