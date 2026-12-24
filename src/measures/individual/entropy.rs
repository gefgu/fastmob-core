//! Real entropy and predictability of location sequences (Song et al., 2010). Sequences are
//! location ids in time order.

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

/// `(real_entropies, predictabilities, unique_location_counts, sequence_lengths)`.
type PredictabilityBatchResult = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>);

/// Real entropy of each `(start, end)` slice of `location_ids`, in bits. With `normalized`,
/// divided by `log2` of the slice length and clamped to `[0, 1]`.
pub fn real_entropy_users(
    location_ids: impl AsRef<[u32]>,
    ranges: Vec<(u64, u64)>,
    normalized: bool,
) -> Result<Vec<f64>, String> {
    let location_ids = location_ids.as_ref();
    validate_ranges(location_ids.len(), &ranges)?;

    let entropies = ranges
        .par_iter()
        .map(|&(start, end)| {
            let sequence = &location_ids[start as usize..end as usize];
            let raw = kontoyiannis_entropy(sequence);
            if normalized && sequence.len() > 1 {
                (raw / (sequence.len() as f64).log2()).clamp(0.0, 1.0)
            } else if normalized {
                0.0
            } else {
                raw
            }
        })
        .collect();

    Ok(entropies)
}

/// Checks that every range lies within the `n_tokens` location ids.
fn validate_ranges(n_tokens: usize, ranges: &[(u64, u64)]) -> Result<(), String> {
    for &(start, end) in ranges {
        if start > end || end as usize > n_tokens {
            return Err("ranges must be valid half-open intervals into tokens".to_string());
        }
    }
    Ok(())
}

/// Lempel-Ziv (Kontoyiannis) estimate of the entropy rate: `n log2(n) / sum(L)`, where `L` at a
/// position is the length of the shortest stretch starting there that does not occur earlier,
/// entirely before the position. When every stretch does, `L` is one more than what is left.
fn kontoyiannis_entropy(sequence: &[u32]) -> f64 {
    let n = sequence.len();
    if n <= 1 {
        return 0.0;
    }

    let lambdas = if n <= PAIRWISE_MAX_LEN {
        lambda_sum_pairwise(sequence)
    } else {
        lambda_sum_automaton(sequence)
    };

    (n as f64 / lambdas as f64) * (n as f64).log2()
}

/// Longest sequence whose pairs of positions are compared directly; longer ones are faster to
/// read once into a suffix automaton.
const PAIRWISE_MAX_LEN: usize = 32;

/// `sum(L)` of `kontoyiannis_entropy` from every pair of positions.
fn lambda_sum_pairwise(sequence: &[u32]) -> usize {
    (0..sequence.len())
        .map(|i| {
            let longest = (0..i)
                .map(|from| {
                    // `sequence[from..i]` ends the earlier copy before position `i`.
                    sequence[from..i]
                        .iter()
                        .zip(&sequence[i..])
                        .take_while(|(earlier, here)| earlier == here)
                        .count()
                })
                .max()
                .unwrap_or(0);
            longest + 1
        })
        .sum()
}

/// No state, or no edge, of a `SuffixAutomaton`.
const NONE: u32 = u32::MAX;

/// A state of a `SuffixAutomaton`: the length of its longest substring, its suffix link and its
/// last added edge.
struct State {
    len: u32,
    link: u32,
    edges: u32,
}

/// The suffix automaton of the sequence read so far: its paths from state 0 are the substrings.
struct SuffixAutomaton {
    states: Vec<State>,
    /// The symbol of each edge and the next edge of the same state.
    edges: Vec<(u32, u32)>,
    /// The state reached from a state by a symbol, keyed on both.
    targets: FxHashMap<u64, u32>,
    /// The state of the whole sequence.
    last: u32,
}

impl SuffixAutomaton {
    fn with_capacity(n: usize) -> Self {
        let mut states = Vec::with_capacity(2 * n);
        states.push(State {
            len: 0,
            link: NONE,
            edges: NONE,
        });
        Self {
            states,
            edges: Vec::with_capacity(3 * n),
            targets: FxHashMap::with_capacity_and_hasher(3 * n, Default::default()),
            last: 0,
        }
    }

    fn key(state: u32, symbol: u32) -> u64 {
        (u64::from(state) << 32) | u64::from(symbol)
    }

    fn push_state(&mut self, len: u32, link: u32) -> u32 {
        self.states.push(State {
            len,
            link,
            edges: NONE,
        });
        (self.states.len() - 1) as u32
    }

    fn add_edge(&mut self, state: u32, symbol: u32, target: u32) {
        let head = self.states[state as usize].edges;
        self.states[state as usize].edges = self.edges.len() as u32;
        self.edges.push((symbol, head));
        self.targets.insert(Self::key(state, symbol), target);
    }

    /// The state reached from `state` by `symbol`, if the longer substring occurs.
    fn next(&self, state: u32, symbol: u32) -> Option<u32> {
        self.targets.get(&Self::key(state, symbol)).copied()
    }

    /// The state of the last `length` symbols of a substring that is in `state`.
    fn shortened(&self, mut state: u32, length: usize) -> u32 {
        while state != 0 {
            let link = self.states[state as usize].link;
            if (self.states[link as usize].len as usize) < length {
                break;
            }
            state = link;
        }
        state
    }

    /// Appends `symbol` to the sequence.
    fn push(&mut self, symbol: u32) {
        let current = self.push_state(self.states[self.last as usize].len + 1, 0);
        let mut state = self.last;
        self.last = current;

        let mut next = None;
        while state != NONE {
            next = self.targets.get(&Self::key(state, symbol)).copied();
            if next.is_some() {
                break;
            }
            self.add_edge(state, symbol, current);
            state = self.states[state as usize].link;
        }
        let Some(next) = next else {
            return;
        };

        let len = self.states[state as usize].len + 1;
        let link = if len == self.states[next as usize].len {
            next
        } else {
            // `next` also stands for longer substrings, which do not end here: split it.
            let clone = self.push_state(len, self.states[next as usize].link);
            let mut edge = self.states[next as usize].edges;
            while edge != NONE {
                let (other, following) = self.edges[edge as usize];
                let target = self.targets[&Self::key(next, other)];
                self.add_edge(clone, other, target);
                edge = following;
            }
            while state != NONE {
                match self.targets.get_mut(&Self::key(state, symbol)) {
                    Some(target) if *target == next => *target = clone,
                    _ => break,
                }
                state = self.states[state as usize].link;
            }
            self.states[next as usize].link = clone;
            clone
        };
        self.states[current as usize].link = link;
    }
}

/// The same sum as `lambda_sum_pairwise`, reading the sequence once into a suffix automaton.
fn lambda_sum_automaton(sequence: &[u32]) -> usize {
    let n = sequence.len();
    let mut automaton = SuffixAutomaton::with_capacity(n);
    // `sequence[i..i + length]` is the longest stretch from `i` that occurs in `sequence[..i]`,
    // the sequence the automaton holds, and `state` is its state.
    let (mut state, mut length, mut total) = (0, 0, n);
    for (i, &symbol) in sequence.iter().enumerate() {
        while i + length < n
            && let Some(next) = automaton.next(state, sequence[i + length])
        {
            state = next;
            length += 1;
        }
        total += length;
        automaton.push(symbol);
        // Without its first symbol the stretch still occurs, now before position `i + 1`.
        if length > 0 {
            length -= 1;
            state = automaton.shortened(state, length);
        }
    }
    total
}

/// Fano's inequality for predictability `p`, minus the entropy: zero at the maximum `p`.
fn fano_equation_term(predictability: f64, real_entropy: f64, n_unique: usize) -> f64 {
    let p = predictability.clamp(1e-12, 1.0 - 1e-12);
    let binary_entropy = -(p * p.log2() + (1.0 - p) * (1.0 - p).log2());
    binary_entropy + (1.0 - p) * ((n_unique - 1) as f64).log2() - real_entropy
}

/// NumPy's `isclose` with its default tolerances.
fn is_close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 + 1e-5 * b.abs()
}

/// Highest predictability compatible with the entropy, found by bisection.
fn solve_max_predictability_with_fano(real_entropy: f64, n_unique: usize) -> f64 {
    if n_unique <= 1 {
        return 1.0;
    }

    let entropy_upper_bound = (n_unique as f64).log2();
    let bounded_entropy = real_entropy.clamp(0.0, entropy_upper_bound);

    if is_close(bounded_entropy, 0.0) {
        return 1.0;
    }
    if is_close(bounded_entropy, entropy_upper_bound) {
        return 1.0 / n_unique as f64;
    }

    let mut low = 1.0 / n_unique as f64;
    let mut high = 1.0;

    for _ in 0..100 {
        let mid = 0.5 * (low + high);
        let value = fano_equation_term(mid, bounded_entropy, n_unique);

        if value.abs() < 1e-8 {
            return mid;
        }

        if value > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }

    0.5 * (low + high)
}

/// Real entropy and maximum predictability of each `(start, end)` slice of `location_ids`.
pub fn trajectory_predictability_batch(
    location_ids: impl AsRef<[u32]>,
    ranges: Vec<(u64, u64)>,
) -> Result<PredictabilityBatchResult, String> {
    let location_ids = location_ids.as_ref();
    validate_ranges(location_ids.len(), &ranges)?;

    let rows: Vec<(f64, f64, usize, usize)> = ranges
        .par_iter()
        .map(|&(start, end)| {
            let sequence = &location_ids[start as usize..end as usize];
            let n_steps = sequence.len();
            let n_unique = sequence.iter().collect::<FxHashSet<_>>().len();
            let real_entropy = kontoyiannis_entropy(sequence);
            let predictability = solve_max_predictability_with_fano(real_entropy, n_unique);
            (real_entropy, predictability, n_unique, n_steps)
        })
        .collect();

    let mut real_entropies = Vec::with_capacity(rows.len());
    let mut predictabilities = Vec::with_capacity(rows.len());
    let mut n_unique_locations = Vec::with_capacity(rows.len());
    let mut n_steps = Vec::with_capacity(rows.len());

    for (real_entropy, predictability, n_unique, steps) in rows {
        real_entropies.push(real_entropy);
        predictabilities.push(predictability);
        n_unique_locations.push(n_unique);
        n_steps.push(steps);
    }

    Ok((
        real_entropies,
        predictabilities,
        n_unique_locations,
        n_steps,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Repeatable pseudo-random symbols below `alphabet`.
    fn symbols(n: usize, alphabet: u64, seed: u64) -> Vec<u32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) % alphabet) as u32
            })
            .collect()
    }

    #[test]
    fn automaton_matches_the_pairwise_sum() {
        for n in 2..90 {
            for alphabet in [1, 2, 3, 5, 40, u64::from(u32::MAX)] {
                for seed in 0..4 {
                    let sequence = symbols(n, alphabet, seed);
                    assert_eq!(
                        lambda_sum_automaton(&sequence),
                        lambda_sum_pairwise(&sequence),
                        "n={n} alphabet={alphabet} {sequence:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn automaton_matches_the_pairwise_sum_on_long_repeats() {
        let periodic: Vec<u32> = (0..600).map(|i| i % 7).collect();
        let mut blocks = symbols(200, 30, 9);
        blocks.extend_from_within(..);
        blocks.extend(symbols(50, 30, 10));
        blocks.extend_from_within(100..300);
        for sequence in [periodic, blocks, vec![4; 500], symbols(2000, 4, 1)] {
            assert_eq!(
                lambda_sum_automaton(&sequence),
                lambda_sum_pairwise(&sequence)
            );
        }
    }
}
