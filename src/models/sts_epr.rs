//! STS-EPR model: DITRAS diaries (when to be away from home) combined with GeoSim's social
//! choices (where to go), with a gravity model for individual exploration.
//!
//! Time is cut into independency windows. Within a window the agents run in parallel, reading
//! the others' state as it was when the window opened; their moves are applied between windows.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use crate::constants::SECONDS_PER_HOUR;
use crate::models::geosim::{
    Action, GeoSimAgentState, GeoSimScratch, SocialMode, cdf_sample, draw_action_order,
    make_individual_return, make_social_action,
};
use crate::models::od::CachedGravityOdRows;
use crate::models::shared::{
    collect_row_candidates, derive_agent_seed, sample_allowed_from_row, validate_starting_locs,
};

/// `(agent ids, latitudes, longitudes, timestamps in seconds)`, agent ids starting at 1.
type StsEprResult = Result<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<i64>), String>;

/// An agent's position in its diary.
struct DiaryState {
    diary_start: usize,
    diary_end: usize,
    diary_idx: usize,
}

impl DiaryState {
    fn current_ts(&self, diary_timestamps: &[i64]) -> Option<i64> {
        let idx = self.diary_start + self.diary_idx;
        if idx < self.diary_end {
            Some(diary_timestamps[idx])
        } else {
            None
        }
    }

    fn current_abstract_location(&self, diary_abs_locs: &[i32]) -> i32 {
        let idx = self.diary_start + self.diary_idx;
        if idx < self.diary_end {
            diary_abs_locs[idx]
        } else {
            0
        }
    }

    /// Moves to the next entry and returns its time, or a time past `end_ts` if there is none.
    fn advance(&mut self, diary_timestamps: &[i64], end_ts: i64) -> i64 {
        self.diary_idx += 1;
        self.current_ts(diary_timestamps)
            .unwrap_or(end_ts + SECONDS_PER_HOUR as i64)
    }
}

/// Everything one agent mutates during a window, so agents can run in parallel.
///
/// Aligned to a cache line: neighbours are written by different threads, and the unaligned
/// layout measured slower.
#[repr(align(64))]
struct AgentParData {
    rng: Xoshiro256PlusPlus,
    diary: DiaryState,
    scratch: GeoSimScratch,
    moves: Vec<(usize, i64)>,
    // The agent's own copy of its friendship edges; the three vectors share indices.
    neighbor_indices: Vec<usize>,
    edge_sim: Vec<f64>,
    edge_upd: Vec<i64>,
}

/// An unvisited place, other than the current one and home, chosen by gravity.
///
/// Uses the cached OD rows when `od_rows` is given, otherwise the dense `n * n` `distances`
/// (weight `relevance_origin * relevance_destination / distance²`, uniform if all are zero).
fn sts_epr_exploration(
    agent: usize,
    agents: &[GeoSimAgentState],
    distances: &[f64],
    od_rows: Option<&CachedGravityOdRows>,
    relevances: &[f64],
    n: usize,
    rng: &mut impl Rng,
    scratch: &mut GeoSimScratch,
) -> Option<usize> {
    let src = agents[agent].current_location;
    let home = agents[agent].home_location;
    let visit_counts = &agents[agent].visit_counts;

    if let Some(od_rows) = od_rows {
        let row = od_rows.get(src);
        if !row.is_empty() {
            let allowed = |loc: usize| visit_counts[loc] == 0 && loc != src && loc != home;
            if let Some(loc) = sample_allowed_from_row(rng, &row, allowed) {
                return Some(loc);
            }
            collect_row_candidates(&row, allowed, &mut scratch.candidates, &mut scratch.cdf);
            if scratch.candidates.is_empty() {
                return None;
            }
            return Some(cdf_sample(rng, &scratch.candidates, &scratch.cdf));
        }
    }

    let src_rel = relevances[src];
    scratch.candidates.clear();
    scratch.cdf.clear();
    let mut all_zero = true;
    let mut cumsum = 0.0_f64;
    for j in 0..n {
        if visit_counts[j] != 0 || j == src || j == home {
            continue;
        }
        let d = distances[src * n + j].max(0.001);
        let score = (1.0 / (d * d)) * relevances[j] * src_rel;
        scratch.candidates.push(j);
        if score > 0.0 {
            all_zero = false;
        }
        cumsum += score;
        scratch.cdf.push(cumsum);
    }
    if scratch.candidates.is_empty() {
        return None;
    }
    if all_zero {
        return Some(scratch.candidates[rng.gen_range(0..scratch.candidates.len())]);
    }
    Some(cdf_sample(rng, &scratch.candidates, &scratch.cdf))
}

/// The agent's next place for the current diary entry: home for abstract location 0, otherwise
/// GeoSim's explore/return/social choice.
fn sts_epr_choose_location_local(
    agent: usize,
    agents: &[GeoSimAgentState],
    diary: &DiaryState,
    neighbor_indices: &[usize],
    edge_sim: &mut [f64],
    edge_upd: &mut [i64],
    rng: &mut impl Rng,
    rho: f64,
    gamma: f64,
    alpha: f64,
    n_locations: usize,
    current_ts: i64,
    dt_update_s: i64,
    distances: &[f64],
    od_rows: Option<&CachedGravityOdRows>,
    relevances: &[f64],
    diary_abs_locs: &[i32],
    scratch: &mut GeoSimScratch,
) -> usize {
    let abstract_location = diary.current_abstract_location(diary_abs_locs);
    if abstract_location == 0 {
        return agents[agent].home_location;
    }

    let actions = draw_action_order(rng, agents[agent].s, rho, gamma, alpha);
    let mut run = |action: Action| match action {
        Action::SocialExploration | Action::SocialReturn => {
            let mode = match action {
                Action::SocialExploration => SocialMode::Exploration,
                _ => SocialMode::Return,
            };
            make_social_action(
                agent,
                agents,
                neighbor_indices,
                edge_sim,
                edge_upd,
                mode,
                rng,
                current_ts,
                dt_update_s,
                scratch,
            )
        }
        Action::IndividualExploration => sts_epr_exploration(
            agent,
            agents,
            distances,
            od_rows,
            relevances,
            n_locations,
            rng,
            scratch,
        ),
        Action::IndividualReturn => make_individual_return(agent, agents, rng, scratch),
    };
    // Spelled out on purpose: `find_map` over `actions` measured slower.
    let location = run(actions[0])
        .or_else(|| run(actions[1]))
        .or_else(|| run(actions[2]));

    location.unwrap_or(agents[agent].current_location)
}

/// A starting place: uniform, or weighted by relevance if `mode_relevance`.
fn pick_starting_loc(relevances: &[f64], rng: &mut impl Rng, mode_relevance: bool) -> usize {
    let n = relevances.len();
    if !mode_relevance {
        return rng.gen_range(0..n);
    }
    let total: f64 = relevances.iter().sum();
    if total <= 0.0 {
        return rng.gen_range(0..n);
    }
    let threshold = rng.gen_range(0.0_f64..1.0) * total;
    let mut cumsum = 0.0;
    for (i, &r) in relevances.iter().enumerate() {
        cumsum += r;
        if cumsum > threshold {
            return i;
        }
    }
    n - 1
}

/// Simulates `n_agents` STS-EPR agents.
///
/// - `distances`: dense `n * n` matrix, or empty to use a cached power-law gravity model.
/// - `neighbor_starts` / `neighbors`: the friendship graph in CSR form.
/// - `diary_*`: each agent's diary, as in the DITRAS model.
/// - `rho`, `gamma`, `alpha`, `indipendency_window_s`, `dt_update_mob_sim_s`: as in GeoSim.
///   `indipendency_window_s` must be positive, or the simulation does not end.
///
/// For each window:
/// 1. agents handle their diary entries in parallel, reading a frozen public state;
/// 2. their moves are applied and written out in `(time, agent)` order.
pub fn simulate_sts_epr_impl(
    lats: &[f64],
    lngs: &[f64],
    relevances: &[f64],
    distances: &[f64],
    neighbor_starts: &[usize],
    neighbors: &[usize],
    diary_timestamps: &[i64],
    diary_abs_locs: &[i32],
    diary_starts: &[usize],
    diary_ends: &[usize],
    rho: f64,
    gamma: f64,
    alpha: f64,
    start_ts: i64,
    end_ts: i64,
    indipendency_window_s: i64,
    dt_update_mob_sim_s: i64,
    n_agents: usize,
    master_seed: Option<u64>,
    starting_locs: Option<&[usize]>,
    starting_locs_mode_relevance: bool,
) -> StsEprResult {
    let n_locations = lats.len();
    if n_locations < 3 {
        return Err("need at least 3 locations".to_string());
    }
    validate_starting_locs(starting_locs, n_locations)?;
    if !distances.is_empty() && distances.len() != n_locations * n_locations {
        return Err(format!(
            "distances must be empty or have length n_locations*n_locations={}, got {}",
            n_locations * n_locations,
            distances.len()
        ));
    }
    if neighbor_starts.len() != n_agents + 1 {
        return Err(format!(
            "neighbor_starts must have length n_agents+1={}, got {}",
            n_agents + 1,
            neighbor_starts.len()
        ));
    }

    let master_seed = master_seed.unwrap_or_else(rand::random);
    let od_rows = if distances.is_empty() {
        Some(CachedGravityOdRows::new(
            lats,
            lngs,
            relevances,
            "power_law",
            -2.0,
            1.0,
            1.0,
        ))
    } else {
        None
    };

    // Public state: only the commit step below changes it.
    let mut agents: Vec<GeoSimAgentState> = (0..n_agents)
        .map(|_| GeoSimAgentState::new(n_locations, start_ts))
        .collect();

    // Private state. Each agent copies its edges so it can update similarities without
    // sharing memory.
    let mut par_data: Vec<AgentParData> = (0..n_agents)
        .map(|i| {
            let edge_start = neighbor_starts[i];
            let edge_end = neighbor_starts[i + 1];
            AgentParData {
                rng: Xoshiro256PlusPlus::seed_from_u64(derive_agent_seed(master_seed, i, 0)),
                diary: DiaryState {
                    diary_start: if i < diary_starts.len() {
                        diary_starts[i]
                    } else {
                        0
                    },
                    diary_end: if i < diary_ends.len() {
                        diary_ends[i]
                    } else {
                        0
                    },
                    diary_idx: 1,
                },
                scratch: GeoSimScratch::new(),
                moves: Vec::with_capacity(32),
                neighbor_indices: neighbors[edge_start..edge_end].to_vec(),
                edge_sim: vec![0.0_f64; edge_end - edge_start],
                edge_upd: vec![start_ts; edge_end - edge_start],
            }
        })
        .collect();

    // Starting places are drawn from each agent's simulation RNG.
    for (i, agent) in agents.iter_mut().enumerate() {
        let loc = match starting_locs {
            Some(sl) if i < sl.len() => sl[i],
            _ => pick_starting_loc(
                relevances,
                &mut par_data[i].rng,
                starting_locs_mode_relevance,
            ),
        };
        agent.current_location = loc;
        agent.home_location = loc;
        agent.visit(loc);
    }

    let mut out_agents: Vec<i64> = Vec::new();
    let mut out_ts: Vec<i64> = Vec::new();
    let mut out_lats_vec: Vec<f64> = Vec::new();
    let mut out_lngs_vec: Vec<f64> = Vec::new();

    for (i, agent) in agents.iter().enumerate() {
        out_agents.push(i as i64 + 1);
        out_ts.push(start_ts);
        out_lats_vec.push(lats[agent.current_location]);
        out_lngs_vec.push(lngs[agent.current_location]);
    }

    // (timestamp, agent, location), reused across windows.
    let mut commit_buf: Vec<(i64, usize, usize)> = Vec::new();

    let mut window_start = start_ts;
    while window_start < end_ts {
        let window_end = (window_start + indipendency_window_s).min(end_ts);

        // 1. Parallel: each agent simulates its diary entries in this window.
        par_data.par_iter_mut().enumerate().for_each(|(a, data)| {
            while let Some(ts) = data.diary.current_ts(diary_timestamps) {
                if ts >= window_end {
                    break;
                }

                let loc = sts_epr_choose_location_local(
                    a,
                    &agents,
                    &data.diary,
                    &data.neighbor_indices,
                    &mut data.edge_sim,
                    &mut data.edge_upd,
                    &mut data.rng,
                    rho,
                    gamma,
                    alpha,
                    n_locations,
                    ts,
                    dt_update_mob_sim_s,
                    distances,
                    od_rows.as_ref(),
                    relevances,
                    diary_abs_locs,
                    &mut data.scratch,
                );

                data.moves.push((loc, ts));
                data.diary.advance(diary_timestamps, end_ts);
            }
        });

        // 2. Sequential: apply the moves and write the output.
        commit_buf.clear();
        for (a, data) in par_data.iter_mut().enumerate() {
            for &(loc, ts) in &data.moves {
                commit_buf.push((ts, a, loc));
            }
            data.moves.clear();
        }
        commit_buf.sort_unstable_by_key(|&(ts, a, _)| (ts, a));
        for &(ts, a, loc) in &commit_buf {
            agents[a].visit(loc);
            agents[a].current_location = loc;
            out_agents.push(a as i64 + 1);
            out_ts.push(ts);
            out_lats_vec.push(lats[loc]);
            out_lngs_vec.push(lngs[loc]);
        }

        window_start = window_end;
    }

    Ok((out_agents, out_lats_vec, out_lngs_vec, out_ts))
}
