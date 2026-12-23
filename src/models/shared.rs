//! Random draws and visit bookkeeping shared by the generation models.

use rand::Rng;

use crate::constants::SECONDS_PER_HOUR;

/// Draws of a gravity row tried before [`sample_allowed_from_row`] gives up.
const GRAVITY_REJECTION_ATTEMPTS: usize = 16;

/// One draw from the truncated power law `P(x) ∝ x^-alpha · e^(-lambda x)`, `x >= xmin`:
/// propose from the exponential tail, accept with probability `(x / xmin)^-alpha`.
///
/// Loops forever for parameters outside the ranges [`sample_tpl_rng`] asserts.
pub(crate) fn draw_tpl(rng: &mut impl Rng, xmin: f64, alpha: f64, lambda_: f64) -> f64 {
    loop {
        let u: f64 = rng.gen_range(0.0_f64..1.0);
        let x = xmin - (1.0 / lambda_) * (1.0 - u).ln();
        if rng.gen_range(0.0_f64..1.0) < (x / xmin).powf(-alpha) {
            return x;
        }
    }
}

/// [`draw_tpl`] that panics on parameters which would make it loop forever. The models use it
/// for waiting times.
pub(crate) fn sample_tpl_rng(rng: &mut impl Rng, xmin: f64, alpha: f64, lambda_: f64) -> f64 {
    // With a bad xmin or lambda the acceptance probability is 0 or NaN. The Python wrappers
    // validate these, so a violation here is a programming error.
    assert!(
        xmin.is_finite() && xmin > 0.0 && lambda_.is_finite() && lambda_ > 0.0 && alpha.is_finite(),
        "sample_tpl_rng needs finite xmin > 0, lambda > 0 and a finite alpha (got xmin={xmin}, alpha={alpha}, lambda={lambda_})"
    );
    draw_tpl(rng, xmin, alpha, lambda_)
}

/// Draws an index with probability proportional to its weight, given the cumulative weights.
/// Uniform if the total is not a positive finite number; 0 for an empty slice.
pub fn cdf_choice(rng: &mut impl Rng, cdf: &[f64]) -> usize {
    let n = cdf.len();
    if n == 0 {
        return 0;
    }
    let total = cdf[n - 1];
    if total <= 0.0 || !total.is_finite() {
        return rng.gen_range(0..n);
    }
    let threshold = rng.gen_range(0.0_f64..1.0) * total;
    cdf.partition_point(|value| value.is_finite() && *value < threshold)
        .min(n - 1)
}

/// Draws one of `visited_locs` other than `exclude`, weighted by visit count (the EPR
/// "preferential return"). Returns `exclude` if there is nowhere else to go.
///
/// `total_visits` is the sum of the counts of all visited locations.
pub fn weighted_choice_excluding(
    rng: &mut impl Rng,
    visited_locs: &[usize],
    visit_counts: &[u32],
    total_visits: f64,
    exclude: usize,
) -> usize {
    let total = total_visits - visit_counts[exclude] as f64;
    if total <= 0.0 {
        return exclude;
    }
    let threshold = rng.gen_range(0.0_f64..1.0) * total;
    let mut cumsum = 0.0;
    let mut fallback = exclude;
    for &loc in visited_locs {
        if loc == exclude {
            continue;
        }
        fallback = loc;
        cumsum += visit_counts[loc] as f64;
        if cumsum > threshold {
            return loc;
        }
    }
    fallback
}

/// Draws from a cumulative gravity row until `allowed` accepts a location, a few times at
/// most. `None` if the row has no positive finite mass or every attempt was rejected; callers
/// then list the allowed locations with [`collect_row_candidates`].
#[inline(always)]
pub(crate) fn sample_allowed_from_row(
    rng: &mut impl Rng,
    row: &[f64],
    allowed: impl Fn(usize) -> bool,
) -> Option<usize> {
    let total = *row.last()?;
    if total.is_finite() && total > 0.0 {
        for _ in 0..GRAVITY_REJECTION_ATTEMPTS {
            let loc = cdf_choice(rng, row);
            if allowed(loc) {
                return Some(loc);
            }
        }
    }
    None
}

/// Fills `candidates` with the allowed locations of a cumulative row that have positive weight,
/// and `cdf` with their cumulative weights.
#[inline(always)]
pub(crate) fn collect_row_candidates(
    row: &[f64],
    allowed: impl Fn(usize) -> bool,
    candidates: &mut Vec<usize>,
    cdf: &mut Vec<f64>,
) {
    candidates.clear();
    cdf.clear();
    let mut previous = 0.0_f64;
    let mut cumsum = 0.0_f64;
    for (j, &value) in row.iter().enumerate() {
        let weight = value - previous;
        previous = value;
        if allowed(j) && weight.is_finite() && weight > 0.0 {
            candidates.push(j);
            cumsum += weight;
            cdf.push(cumsum);
        }
    }
}

/// Adds one visit of `loc` to an agent's visit history: the list of visited locations, the
/// count per location and the total.
#[inline(always)]
pub(crate) fn record_visit(
    visited_locs: &mut Vec<usize>,
    visit_counts: &mut [u32],
    total_visits: &mut f64,
    loc: usize,
) {
    if visit_counts[loc] == 0 {
        visited_locs.push(loc);
    }
    visit_counts[loc] += 1;
    *total_visits += 1.0;
}

/// Empties a visit history so its buffers can serve the next agent. Only the visited entries of
/// `visit_counts` are reset, which is cheaper than clearing the whole array.
#[inline(always)]
pub(crate) fn clear_visits(
    visited_locs: &mut Vec<usize>,
    visit_counts: &mut [u32],
    total_visits: &mut f64,
) {
    for &loc in visited_locs.iter() {
        visit_counts[loc] = 0;
    }
    visited_locs.clear();
    *total_visits = 0.0;
}

/// Mixes the master seed with an agent number and a stream number (a SplitMix64 finalizer), so
/// every agent gets independent random sequences that do not depend on thread scheduling.
#[inline(always)]
pub fn derive_agent_seed(master_seed: u64, agent: usize, stream: u64) -> u64 {
    let mut value = master_seed
        ^ ((agent as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ stream.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Rough number of records one agent will produce, used to size its buffers.
#[inline(always)]
pub(crate) fn estimate_records_per_agent(start_ts: i64, end_ts: i64, xmin: f64) -> usize {
    if end_ts <= start_ts || xmin <= 0.0 || !xmin.is_finite() {
        return 2;
    }
    let duration_h = (end_ts - start_ts) as f64 / SECONDS_PER_HOUR;
    ((duration_h / xmin).ceil() as usize + 2).clamp(2, 4096)
}

/// Errors if a starting location is not a row of the `n_locations` locations.
pub(crate) fn validate_starting_locs<T: TryInto<usize> + Copy>(
    starts: Option<&[T]>,
    n_locations: usize,
) -> Result<(), String> {
    let inside = |&start: &T| start.try_into().is_ok_and(|start| start < n_locations);
    match starts {
        Some(values) if !values.iter().all(inside) => Err(format!(
            "starting_locs must be row positions in the {n_locations} locations"
        )),
        _ => Ok(()),
    }
}

/// Errors if explicit starting locations are given but there are fewer than `n_agents`.
pub(crate) fn validate_starting_locs_length(
    starts: Option<&[i64]>,
    n_agents: usize,
) -> Result<(), String> {
    match starts {
        Some(values) if values.len() < n_agents => {
            Err("starting_locs length must be at least n_agents".to_string())
        }
        _ => Ok(()),
    }
}
