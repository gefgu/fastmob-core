//! Maximum-likelihood fits of distance distributions, searched with the Nelder-Mead simplex.
//!
//! The optimiser moves one unconstrained number `u` per parameter. The logistic function turns it
//! into a position in `(0, 1)`, placed in the parameter's [`SearchRange`].

use crate::measures::individual::time_ordering::SIMD_LEVEL;
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use rayon::prelude::*;
use std::str::FromStr;

/// Quadrature points of each bin.
const POINTS_PER_BIN: usize = 8;
/// Individual values summed by each parallel task.
const VALUES_PER_TASK: usize = 16384;
/// Returned instead of a NaN or infinite value, so that the search moves away.
const NOT_FINITE: f64 = 1e300;
/// A search stops when its values agree to this relative tolerance...
const VALUE_TOLERANCE: f64 = 1e-9;
/// ...and its points are this close together.
const POINT_TOLERANCE: f64 = 1e-6;
/// Size of the simplex of the final search around the best solution.
const POLISH_STEP: f64 = 0.05;

/// A family of densities, known up to the constant that normalises them over the fitted range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `x^-beta`
    PowerLaw,
    /// `exp(-x / kappa)`
    Exponential,
    /// `exp(-(ln x - mu)² / (2 sigma²)) / x`
    LogNormal,
    /// `(x + r0)^-beta`
    ShiftedPowerLaw,
    /// `(x + r0)^-beta exp(-x / kappa)`
    TruncatedPowerLaw,
}

impl FromStr for Family {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "powerlaw" => Ok(Self::PowerLaw),
            "exponential" => Ok(Self::Exponential),
            "lognormal" => Ok(Self::LogNormal),
            "shifted_powerlaw" => Ok(Self::ShiftedPowerLaw),
            "truncated_powerlaw" => Ok(Self::TruncatedPowerLaw),
            _ => Err(format!("unknown distance distribution {name:?}")),
        }
    }
}

impl Family {
    fn n_parameters(self) -> usize {
        match self {
            Self::PowerLaw | Self::Exponential => 1,
            Self::LogNormal | Self::ShiftedPowerLaw => 2,
            Self::TruncatedPowerLaw => 3,
        }
    }

    /// Replaces `out` with the unnormalised log-density at each of `xs`. `p` holds the parameters
    /// in the order named above, `r0` before `beta` before `kappa`.
    fn log_densities(self, xs: &[f64], p: &[f64; 3], out: &mut Vec<f64>) {
        match self {
            Self::PowerLaw => {
                ln_into(xs, 0.0, out);
                out.iter_mut().for_each(|v| *v *= -p[0]);
            }
            Self::Exponential => {
                out.clear();
                out.extend(xs.iter().map(|&x| -x / p[0]));
            }
            Self::LogNormal => {
                ln_into(xs, 0.0, out);
                out.iter_mut()
                    .for_each(|z| *z = -*z - (*z - p[0]).powi(2) / (2.0 * p[1].powi(2)));
            }
            Self::ShiftedPowerLaw => {
                ln_into(xs, p[0], out);
                out.iter_mut().for_each(|v| *v *= -p[1]);
            }
            Self::TruncatedPowerLaw => {
                ln_into(xs, p[0], out);
                for (v, &x) in out.iter_mut().zip(xs) {
                    *v = -p[1] * *v - x / p[2];
                }
            }
        }
    }
}

/// The range a parameter is searched in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchRange {
    pub low: f64,
    pub high: f64,
    /// Search the range on a logarithmic scale; `low` must then be positive.
    pub log: bool,
}

impl SearchRange {
    fn value(&self, u: f64) -> f64 {
        let t = 1.0 / (1.0 + (-u.clamp(-30.0, 30.0)).exp());
        if self.log {
            (self.low.ln() + (self.high.ln() - self.low.ln()) * t).exp()
        } else {
            self.low + (self.high - self.low) * t
        }
    }
}

/// The data of a fit, on bins that cover the fitted range.
#[derive(Debug, Clone, Copy)]
pub struct BinnedData<'a> {
    /// Quadrature points of the bins, 8 per bin, bin after bin.
    pub nodes: &'a [f64],
    /// The quadrature weight of each point.
    pub weights: &'a [f64],
    /// Observations per bin.
    pub counts: &'a [f64],
    /// The individual observations. When given, the likelihood is theirs and `counts` is ignored.
    pub values: Option<&'a [f64]>,
}

/// Where and how long to search.
#[derive(Debug, Clone, Copy)]
pub struct Search<'a> {
    /// Unconstrained starting points, one after another, one number per searched parameter.
    pub starts: &'a [f64],
    /// Size of the starting simplex.
    pub step: f64,
    /// Most iterations of each search.
    pub max_iter: usize,
    /// Search once more, with a small simplex, around the best solution.
    pub polish: bool,
}

/// Returns the unconstrained numbers of the searched parameters that minimise the negative
/// log-likelihood, and that value. `fixed` holds one parameter, `(index, value)`, out of the
/// search; with no parameter left to search, the likelihood is only evaluated.
pub fn maximise_likelihood(
    family: Family,
    ranges: &[SearchRange],
    fixed: Option<(usize, f64)>,
    data: &BinnedData,
    search: &Search,
) -> Result<(Vec<f64>, f64), String> {
    let n = family.n_parameters();
    if ranges.len() != n {
        return Err(format!(
            "{family:?} has {n} parameters, not {}",
            ranges.len()
        ));
    }
    if fixed.is_some_and(|(index, _)| index >= n) {
        return Err(format!("the fixed parameter must be one of the {n}"));
    }
    let points = data.counts.len() * POINTS_PER_BIN;
    if points == 0 || data.nodes.len() != points || data.weights.len() != points {
        return Err(format!("each bin needs {POINTS_PER_BIN} nodes and weights"));
    }
    let free = n - usize::from(fixed.is_some());
    let mut objective = Objective {
        family,
        ranges,
        fixed,
        data: *data,
        buffer: Vec::with_capacity(points),
    };
    if free == 0 {
        let value = objective.neg_log_likelihood(&[]);
        return Ok((Vec::new(), value));
    }
    if search.starts.is_empty() || !search.starts.len().is_multiple_of(free) {
        return Err(format!("starting points need {free} numbers each"));
    }

    let mut best = (search.starts[..free].to_vec(), f64::INFINITY);
    for start in search.starts.chunks_exact(free) {
        let found = objective.nelder_mead(start, search.step, search.max_iter);
        if found.1 < best.1 {
            best = found;
        }
    }
    if search.polish {
        let polished = objective.nelder_mead(&best.0, POLISH_STEP, search.max_iter);
        if polished.1 < best.1 {
            best = polished;
        }
    }
    Ok(best)
}

struct Objective<'a> {
    family: Family,
    ranges: &'a [SearchRange],
    fixed: Option<(usize, f64)>,
    data: BinnedData<'a>,
    /// Reused between evaluations: one number per quadrature point.
    buffer: Vec<f64>,
}

impl Objective<'_> {
    fn neg_log_likelihood(&mut self, u: &[f64]) -> f64 {
        let mut p = [0.0; 3];
        let mut searched = u.iter();
        for (index, (value, range)) in p.iter_mut().zip(self.ranges).enumerate() {
            *value = match self.fixed {
                Some((fixed, at)) if fixed == index => at,
                _ => range.value(*searched.next().expect("one number per searched parameter")),
            };
        }

        let family = self.family;
        family.log_densities(self.data.nodes, &p, &mut self.buffer);
        // Factoring out the largest log-density keeps the exponentials in range.
        let shift = self.buffer.iter().fold(f64::NEG_INFINITY, |max, &v| {
            if v > max || v.is_nan() { v } else { max }
        });
        for (density, &weight) in self.buffer.iter_mut().zip(self.data.weights) {
            *density = weight * (*density - shift).exp();
        }

        let value = match self.data.values {
            None => grouped_neg_log_likelihood(&self.buffer, self.data.counts),
            Some(values) => {
                let parts: Vec<f64> = values
                    .par_chunks(VALUES_PER_TASK)
                    .map(|chunk| {
                        let mut logs = Vec::new();
                        family.log_densities(chunk, &p, &mut logs);
                        pairwise_sum(&logs)
                    })
                    .collect();
                let log_total = shift + pairwise_sum(&self.buffer).ln();
                values.len() as f64 * log_total - pairwise_sum(&parts)
            }
        };
        if value.is_finite() { value } else { NOT_FINITE }
    }

    /// Minimises the negative log-likelihood from `start`: the worst point of the simplex is
    /// replaced by its reflection, expansion or contraction through the others, and the simplex
    /// shrinks towards its best point when none of those helps.
    fn nelder_mead(&mut self, start: &[f64], step: f64, max_iter: usize) -> (Vec<f64>, f64) {
        let n = start.len();
        let mut simplex: Vec<(Vec<f64>, f64)> = (0..=n)
            .map(|i| {
                let mut point = start.to_vec();
                if i > 0 {
                    point[i - 1] += step;
                }
                let value = self.neg_log_likelihood(&point);
                (point, value)
            })
            .collect();

        for _ in 0..max_iter {
            simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
            if converged(&simplex) {
                break;
            }
            let centroid: Vec<f64> = (0..n)
                .map(|d| simplex[..n].iter().map(|s| s.0[d]).sum::<f64>() / n as f64)
                .collect();
            // The point `scale` of the way from the centroid to `to`; -1 reflects it.
            let toward = |scale: f64, to: &[f64]| -> Vec<f64> {
                (0..n)
                    .map(|d| centroid[d] + scale * (to[d] - centroid[d]))
                    .collect()
            };
            let (worst, worst_value) = simplex[n].clone();

            let reflected = toward(-1.0, &worst);
            let reflected_value = self.neg_log_likelihood(&reflected);
            if reflected_value < simplex[0].1 {
                let expanded = toward(-2.0, &worst);
                let expanded_value = self.neg_log_likelihood(&expanded);
                simplex[n] = if expanded_value < reflected_value {
                    (expanded, expanded_value)
                } else {
                    (reflected, reflected_value)
                };
            } else if reflected_value < simplex[n - 1].1 {
                simplex[n] = (reflected, reflected_value);
            } else {
                let outside = reflected_value < worst_value;
                let contracted = toward(0.5, if outside { &reflected } else { &worst });
                let contracted_value = self.neg_log_likelihood(&contracted);
                if contracted_value < reflected_value.min(worst_value) {
                    simplex[n] = (contracted, contracted_value);
                } else {
                    let best = simplex[0].0.clone();
                    for (point, value) in &mut simplex[1..] {
                        for (coordinate, &target) in point.iter_mut().zip(&best) {
                            *coordinate = target + 0.5 * (*coordinate - target);
                        }
                        *value = self.neg_log_likelihood(point);
                    }
                }
            }
        }
        simplex
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("a simplex has points")
    }
}

/// Whether a simplex sorted by value is too small and too flat to make progress.
fn converged(simplex: &[(Vec<f64>, f64)]) -> bool {
    let (best, worst) = (simplex[0].1, simplex[simplex.len() - 1].1);
    (worst - best).abs() < VALUE_TOLERANCE * (1.0 + best.abs())
        && (0..simplex[0].0.len()).all(|d| {
            let (low, high) = simplex
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), point| {
                    (low.min(point.0[d]), high.max(point.0[d]))
                });
            high - low < POINT_TOLERANCE
        })
}

/// The negative log-likelihood of bin counts; `masses` holds the weighted density at each point.
fn grouped_neg_log_likelihood(masses: &[f64], counts: &[f64]) -> f64 {
    let bins: Vec<f64> = masses
        .as_chunks::<POINTS_PER_BIN>()
        .0
        .iter()
        .map(|bin| pairwise_sum(bin))
        .collect();
    let total = pairwise_sum(&bins);
    let shares: Vec<f64> = bins.iter().map(|mass| mass / total).collect();
    if !shares.iter().all(|share| share.is_finite()) {
        return NOT_FINITE;
    }
    let terms: Vec<f64> = counts
        .iter()
        .zip(&shares)
        .map(|(&count, &share)| count * share.max(1e-300).ln())
        .collect();
    -pairwise_sum(&terms)
}

/// Replaces `out` with `ln(value + offset)` of each value, several at a time.
fn ln_into(values: &[f64], offset: f64, out: &mut Vec<f64>) {
    out.clear();
    out.resize(values.len(), 0.0);
    let level = *SIMD_LEVEL.get_or_init(Level::new);
    dispatch!(level, simd => ln_vectors(simd, values, offset, out));
}

/// The `log` of fdlibm: `value = 2^k m` with `m` in `[sqrt(1/2), sqrt(2))`, and `ln m` from a
/// polynomial in `(m - 1) / (m + 1)`. Its error is below one unit in the last place.
#[inline(always)]
fn ln_vectors<S: Simd>(simd: S, values: &[f64], offset: f64, out: &mut [f64]) {
    // ln 2 in two parts, so that `k * LN_2_HIGH` is exact.
    const LN_2_HIGH: f64 = 6.931_471_803_691_238e-1;
    const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;
    const C: [f64; 7] = [
        6.666_666_666_666_735e-1,
        3.999_999_999_940_942e-1,
        2.857_142_874_366_239e-1,
        2.222_219_843_214_978_4e-1,
        1.818_357_216_161_805e-1,
        1.531_383_769_920_937_3e-1,
        1.479_819_860_511_658_6e-1,
    ];
    // The high bits of sqrt(1/2), where the range of `m` starts.
    const SQRT_HALF: u64 = 0x3fe6_a09e << 32;

    let lanes = S::f64s::LEN;
    let whole = values.len() / lanes * lanes;
    for (chunk, logs) in values[..whole]
        .chunks_exact(lanes)
        .zip(out[..whole].chunks_exact_mut(lanes))
    {
        let x = S::f64s::from_slice(simd, chunk) + offset;
        // Zero, negative, subnormal, infinite and NaN inputs need the general function.
        if !(x.is_normal() & x.simd_gt(S::f64s::splat(simd, 0.0))).all_true() {
            for (log, &value) in logs.iter_mut().zip(chunk) {
                *log = (value + offset).ln();
            }
            continue;
        }
        let bits: S::u64s = x.bitcast();
        // Moves `sqrt(1/2)` to a power of two, so that the exponent bits give `k`.
        let shifted = bits + ((1023_u64 << 52) - SQRT_HALF);
        let k = (shifted >> 52).to_float::<S::f64s>() - 1023.0;
        let m: S::f64s = ((shifted & 0x000f_ffff_ffff_ffff) + SQRT_HALF).bitcast();

        let f = m - 1.0;
        let half_square = f * f * 0.5;
        let s = f / (f + 2.0);
        let z = s * s;
        let w = z * z;
        let even = w * (w * (w * C[5] + C[3]) + C[1]);
        let odd = z * (w * (w * (w * C[6] + C[4]) + C[2]) + C[0]);
        let ln = s * (half_square + odd + even) + k * LN_2_LOW - half_square + f + k * LN_2_HIGH;
        ln.store_slice(logs);
    }
    for (log, &value) in out[whole..].iter_mut().zip(&values[whole..]) {
        *log = (value + offset).ln();
    }
}

/// Pairwise summation in the order NumPy uses, so that the likelihood agrees with the one computed
/// in Python. Its rounding error grows with `log n` rather than `n`.
fn pairwise_sum(values: &[f64]) -> f64 {
    const LANES: usize = 8;
    const BLOCK: usize = 128;
    if values.len() < LANES {
        values.iter().fold(-0.0, |sum, &v| sum + v)
    } else if values.len() <= BLOCK {
        let (chunks, rest) = values.as_chunks::<LANES>();
        let mut lanes = chunks[0];
        for chunk in &chunks[1..] {
            for (lane, &value) in lanes.iter_mut().zip(chunk) {
                *lane += value;
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        rest.iter()
            .fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |sum, &v| sum + v)
    } else {
        let half = values.len() / 2 / LANES * LANES;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_into_agrees_with_the_standard_library() {
        // Many magnitudes and mantissas, enough to fill whole vectors and leave a remainder.
        let mut values: Vec<f64> = (-300..300).map(|e| 1.37_f64.powi(e * 7)).collect();
        values.extend((0..5_003).map(|i| 0.5 + f64::from(i) * 1e-3));
        values.extend([1.0, f64::MIN_POSITIVE, f64::MAX]);
        // Inputs the vector formula does not handle, each amid ordinary ones.
        for special in [0.0, -1.0, f64::NAN, f64::INFINITY, 5e-324] {
            values.extend([2.0, 3.0, special, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        }
        for offset in [0.0, 2.5] {
            let mut logs = Vec::new();
            ln_into(&values, offset, &mut logs);
            assert_eq!(logs.len(), values.len());
            for (&value, &log) in values.iter().zip(&logs) {
                let expected = (value + offset).ln();
                assert!(
                    log == expected
                        || (log.is_nan() && expected.is_nan())
                        || (log - expected).abs() <= 4e-16 * expected.abs(),
                    "ln({value} + {offset}): {log:e} for {expected:e}"
                );
            }
        }
    }
}
