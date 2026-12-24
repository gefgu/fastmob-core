//! EPR ("exploration and preferential return") model: at each step an agent either explores a
//! new place, chosen by a gravity model, or returns to a visited one in proportion to how often
//! it has been there. Waiting times between moves follow a truncated power law.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use crate::constants::SECONDS_PER_HOUR;
use crate::models::od::{CachedGravityOdRows, validate_equal_lengths};
use crate::models::shared::{
    cdf_choice, clear_visits, derive_agent_seed, estimate_records_per_agent, record_visit,
    sample_tpl_rng, validate_starting_locs, validate_starting_locs_length,
    weighted_choice_excluding,
};

/// `(agent ids, latitudes, longitudes, timestamps in seconds)`, agent ids starting at 1.
type EprResult = Result<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<i64>), String>;

/// Model parameters shared by all agents.
#[derive(Clone, Copy)]
pub struct EprConfig<'a> {
    /// Gravity probabilities used to pick places to explore.
    pub od_rows: &'a CachedGravityOdRows<'a>,
    /// Number of locations.
    pub n: usize,
    /// With `S` places visited so far, an agent explores with probability `rho * S^-gamma`.
    pub rho: f64,
    pub gamma: f64,
    /// Waiting times (hours) follow `x^-alpha * e^(-lambda x)` for `x >= xmin`.
    pub alpha: f64,
    pub lambda_: f64,
    pub xmin: f64,
    /// Simulated period, in Unix seconds.
    pub start_ts: u64,
    pub end_ts: u64,
}

/// Buffers each worker thread reuses from agent to agent.
struct AgentThreadState {
    visited_locs: Vec<usize>,
    visit_counts: Vec<u32>,
    total_visits: f64,
}

impl AgentThreadState {
    fn new(n: usize) -> Self {
        Self {
            visited_locs: Vec::with_capacity(300),
            visit_counts: vec![0u32; n],
            total_visits: 0.0,
        }
    }
}

/// Simulates one agent and appends its records to the `out_*` vectors.
///
/// `visited_locs`, `visit_counts` (length `config.n`) and `total_visits` are its visit history
/// and must be empty on entry; the caller clears them before reusing them.
pub fn simulate_one_epr_agent(
    agent_id: usize,
    starting_loc: usize,
    seed: u64,
    config: EprConfig,
    lats: &[f64],
    lons: &[f64],
    out_agents: &mut Vec<i64>,
    out_ts: &mut Vec<i64>,
    out_lats: &mut Vec<f64>,
    out_lons: &mut Vec<f64>,
    visited_locs: &mut Vec<usize>,
    visit_counts: &mut [u32],
    total_visits: &mut f64,
) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

    let mut cur_loc = starting_loc.min(config.n.saturating_sub(1));
    let mut cur_ts = config.start_ts;
    out_agents.push(agent_id as i64);
    out_ts.push(cur_ts as i64);
    out_lats.push(lats[cur_loc]);
    out_lons.push(lons[cur_loc]);
    record_visit(visited_locs, visit_counts, total_visits, cur_loc);

    let wait_h = sample_tpl_rng(&mut rng, config.xmin, config.alpha, config.lambda_);
    cur_ts += (wait_h * SECONDS_PER_HOUR) as u64;

    while cur_ts < config.end_ts {
        let n_visited = visited_locs.len();
        let p_new: f64 = rng.gen_range(0.0_f64..1.0);
        let explore = n_visited == 1
            || (n_visited < config.n
                && p_new <= config.rho * (n_visited as f64).powf(-config.gamma));
        let next_loc = if explore {
            let row = config.od_rows.get(cur_loc);
            cdf_choice(&mut rng, &row)
        } else {
            weighted_choice_excluding(&mut rng, visited_locs, visit_counts, *total_visits, cur_loc)
        };
        cur_loc = next_loc;
        out_agents.push(agent_id as i64);
        out_ts.push(cur_ts as i64);
        out_lats.push(lats[cur_loc]);
        out_lons.push(lons[cur_loc]);
        record_visit(visited_locs, visit_counts, total_visits, cur_loc);
        let wait_h = sample_tpl_rng(&mut rng, config.xmin, config.alpha, config.lambda_);
        cur_ts += (wait_h * SECONDS_PER_HOUR) as u64;
    }
}

/// Simulates `n_agents` EPR agents in parallel.
///
/// `beta` and `tau` set the waiting times (`alpha = 1 + beta`, `lambda = 1 / tau`, in hours).
/// The gravity model is described by `rels` (location relevance), `deterrence_type`/`_arg` and
/// the two exponents. Agents start at `starting_locs_slice` if given, else at a random place.
/// A `master_seed` makes the output reproducible.
pub fn simulate_epr_agents_from_cached_od_impl(
    lats: &[f64],
    lons: &[f64],
    rels: &[f64],
    deterrence_type: &str,
    deterrence_arg: f64,
    origin_exp: f64,
    destination_exp: f64,
    rho: f64,
    gamma: f64,
    beta: f64,
    tau: f64,
    xmin: f64,
    start_ts: i64,
    end_ts: i64,
    n_agents: usize,
    master_seed: Option<u64>,
    starting_locs_slice: Option<&[i64]>,
) -> EprResult {
    let n = validate_equal_lengths(&[
        ("longitudes", lons.len()),
        ("relevances", rels.len()),
        ("latitudes", lats.len()),
    ])?;
    validate_starting_locs_length(starting_locs_slice, n_agents)?;
    if n == 0 || n_agents == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }
    validate_starting_locs(starting_locs_slice, n)?;
    let master_seed = master_seed.unwrap_or_else(rand::random);

    let od_rows = CachedGravityOdRows::new(
        lats,
        lons,
        rels,
        deterrence_type,
        deterrence_arg,
        origin_exp,
        destination_exp,
    );
    let records_per_agent = estimate_records_per_agent(start_ts, end_ts, xmin);

    let epr_config = EprConfig {
        od_rows: &od_rows,
        n,
        rho,
        gamma,
        alpha: 1.0 + beta,
        lambda_: 1.0 / tau,
        xmin,
        start_ts: start_ts as u64,
        end_ts: end_ts as u64,
    };

    let agent_trajectories: Vec<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<i64>)> = (0..n_agents)
        .into_par_iter()
        .map_init(
            || AgentThreadState::new(n),
            |state, agent| {
                let seed = derive_agent_seed(master_seed, agent, 0);
                let sl =
                    match starting_locs_slice {
                        Some(starts) => starts[agent] as usize,
                        None => {
                            let mut start_rng = Xoshiro256PlusPlus::seed_from_u64(
                                derive_agent_seed(master_seed, agent, 1),
                            );
                            start_rng.gen_range(0..n)
                        }
                    };
                let mut out_agents = Vec::with_capacity(records_per_agent);
                let mut out_lats = Vec::with_capacity(records_per_agent);
                let mut out_lons = Vec::with_capacity(records_per_agent);
                let mut out_ts = Vec::with_capacity(records_per_agent);
                simulate_one_epr_agent(
                    agent + 1,
                    sl,
                    seed,
                    epr_config,
                    lats,
                    lons,
                    &mut out_agents,
                    &mut out_ts,
                    &mut out_lats,
                    &mut out_lons,
                    &mut state.visited_locs,
                    &mut state.visit_counts,
                    &mut state.total_visits,
                );
                clear_visits(
                    &mut state.visited_locs,
                    &mut state.visit_counts,
                    &mut state.total_visits,
                );
                (out_agents, out_lats, out_lons, out_ts)
            },
        )
        .collect();

    let total: usize = agent_trajectories.iter().map(|(a, _, _, _)| a.len()).sum();
    let mut out_agents: Vec<i64> = Vec::with_capacity(total);
    let mut out_lats: Vec<f64> = Vec::with_capacity(total);
    let mut out_lons_: Vec<f64> = Vec::with_capacity(total);
    let mut out_ts: Vec<i64> = Vec::with_capacity(total);

    for (agents, lats_chunk, lons_chunk, ts) in agent_trajectories {
        out_agents.extend_from_slice(&agents);
        out_lats.extend_from_slice(&lats_chunk);
        out_lons_.extend_from_slice(&lons_chunk);
        out_ts.extend_from_slice(&ts);
    }

    Ok((out_agents, out_lats, out_lons_, out_ts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::shared::draw_tpl;

    #[test]
    fn waiting_times_follow_the_truncated_power_law() {
        let (xmin, alpha, lambda) = (0.5, 1.8, 0.2);
        let n = 100_000;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let samples: Vec<f64> = (0..n)
            .map(|_| draw_tpl(&mut rng, xmin, alpha, lambda))
            .collect();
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
            let below = samples.iter().filter(|&&x| x <= point).count() as f64 / f64::from(n);
            assert!(
                (below - mass(point) / total).abs() < 0.01,
                "at {point}: {below}"
            );
        }
    }
}
