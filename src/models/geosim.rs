//! GeoSim model: EPR in which some moves are *social*, borrowing a place from a friend. Friends
//! are chosen in proportion to how similar their visit histories are to the agent's.
//!
//! Agents move one at a time in time order. A move becomes visible to the other agents only
//! once it is older than the independency window.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::constants::SECONDS_PER_HOUR;
use crate::models::shared::{derive_agent_seed, sample_tpl_rng, validate_starting_locs};

/// `(agent ids, latitudes, longitudes, timestamps in seconds)`, agent ids starting at 1.
type GeoSimResult = Result<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<i64>), String>;

/// The friendship graph in CSR form, with a cached mobility similarity per edge.
pub(crate) struct SocialGraph {
    pub neighbor_starts: Vec<usize>,
    pub neighbors: Vec<usize>,
    pub mobility_similarity: Vec<f64>,
    pub next_update_s: Vec<i64>,
}

impl SocialGraph {
    pub fn new(neighbor_starts: Vec<usize>, neighbors: Vec<usize>, init_ts: i64) -> Self {
        let n_edges = neighbors.len();
        Self {
            neighbor_starts,
            neighbors,
            mobility_similarity: vec![0.0_f64; n_edges],
            next_update_s: vec![init_ts; n_edges],
        }
    }

    pub fn edge_range(&self, agent: usize) -> std::ops::Range<usize> {
        if agent + 1 < self.neighbor_starts.len() {
            self.neighbor_starts[agent]..self.neighbor_starts[agent + 1]
        } else {
            0..0
        }
    }
}

/// Reusable buffers for the candidate lists of a single draw.
pub(crate) struct GeoSimScratch {
    pub candidates: Vec<usize>,
    pub cdf: Vec<f64>,
}

impl GeoSimScratch {
    pub fn new() -> Self {
        Self {
            candidates: Vec::with_capacity(200),
            cdf: Vec::with_capacity(200),
        }
    }
}

/// What the simulation knows about one agent.
pub(crate) struct GeoSimAgentState {
    pub current_location: usize,
    pub home_location: usize,
    /// Locations visited, in the order first visited.
    pub visited_locs: Vec<usize>,
    /// Visits per location; 0 means never visited.
    pub visit_counts: Vec<u32>,
    pub total_visits: f64,
    /// Number of distinct locations visited.
    pub s: f64,
    pub time_next_move: i64,
}

impl GeoSimAgentState {
    pub fn new(n_locations: usize, start_ts: i64) -> Self {
        Self {
            current_location: 0,
            home_location: 0,
            visited_locs: Vec::with_capacity(200),
            visit_counts: vec![0u32; n_locations],
            total_visits: 0.0,
            s: 0.0,
            time_next_move: start_ts,
        }
    }

    pub fn visit(&mut self, loc: usize) {
        if self.visit_counts[loc] == 0 {
            self.s += 1.0;
            self.visited_locs.push(loc);
        }
        self.visit_counts[loc] += 1;
        self.total_visits += 1.0;
    }
}

/// A move waiting for the independency window to pass.
pub(crate) struct PendingMove {
    pub agent: usize,
    pub location: usize,
    pub timestamp: i64,
}

/// Cosine similarity of two visit-count vectors, given each one's visited locations.
pub(crate) fn cosine_similarity_sparse(
    a_locs: &[usize],
    a_counts: &[u32],
    b_locs: &[usize],
    b_counts: &[u32],
) -> f64 {
    let dot: f64 = a_locs
        .iter()
        .map(|&l| (a_counts[l] as f64) * (b_counts[l] as f64))
        .sum();
    let norm_a: f64 = a_locs
        .iter()
        .map(|&l| (a_counts[l] as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm_b: f64 = b_locs
        .iter()
        .map(|&l| (b_counts[l] as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

/// Draws a candidate with probability proportional to its weight; `cdf` holds the cumulative
/// weights of `candidates`, which must not be empty.
#[inline(always)]
pub(crate) fn cdf_sample(rng: &mut impl Rng, candidates: &[usize], cdf: &[f64]) -> usize {
    let total = cdf[cdf.len() - 1];
    let threshold = rng.gen_range(0.0_f64..1.0) * total;
    let idx = cdf
        .partition_point(|&v| v <= threshold)
        .min(candidates.len() - 1);
    candidates[idx]
}

/// What a social move looks for among a friend's places.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum SocialMode {
    /// A place the friend knows and the agent does not.
    Exploration,
    /// A place both of them know.
    Return,
}

/// Recomputes the similarity of the agent's edges that are due for an update. The three slices
/// are the agent's own part of the graph, index by index.
fn update_edge_similarity(
    agent: usize,
    agents: &[GeoSimAgentState],
    neighbors: &[usize],
    similarity: &mut [f64],
    next_update_s: &mut [i64],
    current_ts: i64,
    dt_update_s: i64,
) {
    for edge in 0..neighbors.len() {
        if next_update_s[edge] <= current_ts {
            let neighbor = neighbors[edge];
            similarity[edge] = cosine_similarity_sparse(
                &agents[agent].visited_locs,
                &agents[agent].visit_counts,
                &agents[neighbor].visited_locs,
                &agents[neighbor].visit_counts,
            );
            next_update_s[edge] = current_ts + dt_update_s;
        }
    }
}

/// A place chosen by way of a friend, or `None` if the agent has no friends or the friend has
/// nothing suitable.
///
/// 1. Refresh the similarity of the agent's edges.
/// 2. Pick a friend in proportion to similarity (uniformly if all are zero).
/// 3. Pick one of the friend's places allowed by `mode`, in proportion to the friend's visits.
pub(crate) fn make_social_action(
    agent: usize,
    agents: &[GeoSimAgentState],
    neighbors: &[usize],
    similarity: &mut [f64],
    next_update_s: &mut [i64],
    mode: SocialMode,
    rng: &mut impl Rng,
    current_ts: i64,
    dt_update_s: i64,
    scratch: &mut GeoSimScratch,
) -> Option<usize> {
    if neighbors.is_empty() {
        return None;
    }
    update_edge_similarity(
        agent,
        agents,
        neighbors,
        similarity,
        next_update_s,
        current_ts,
        dt_update_s,
    );

    let contact_idx = if similarity.iter().all(|&s| s == 0.0) {
        rng.gen_range(0..similarity.len())
    } else {
        let total: f64 = similarity.iter().sum();
        let threshold = rng.gen_range(0.0_f64..1.0) * total;
        let mut cumsum = 0.0_f64;
        let mut chosen = similarity.len() - 1;
        for (i, &w) in similarity.iter().enumerate() {
            cumsum += w;
            if cumsum > threshold {
                chosen = i;
                break;
            }
        }
        chosen
    };
    let contact = neighbors[contact_idx];

    let agent_counts = &agents[agent].visit_counts;
    let contact_counts = &agents[contact].visit_counts;
    let contact_locs = &agents[contact].visited_locs;
    let agent_locs = &agents[agent].visited_locs;

    scratch.candidates.clear();
    scratch.cdf.clear();

    match mode {
        SocialMode::Exploration => {
            let mut cumsum = 0.0_f64;
            for &loc in contact_locs {
                if agent_counts[loc] == 0 {
                    scratch.candidates.push(loc);
                    cumsum += contact_counts[loc] as f64;
                    scratch.cdf.push(cumsum);
                }
            }
        }
        SocialMode::Return => {
            let mut cumsum = 0.0_f64;
            for &loc in agent_locs {
                let w = contact_counts[loc] as f64;
                if w > 0.0 {
                    scratch.candidates.push(loc);
                    cumsum += w;
                    scratch.cdf.push(cumsum);
                }
            }
        }
    }

    if scratch.candidates.is_empty() || scratch.cdf.last().copied().unwrap_or(0.0) <= 0.0 {
        return None;
    }

    Some(cdf_sample(rng, &scratch.candidates, &scratch.cdf))
}

/// The four ways an agent can choose its next place.
#[derive(Clone, Copy)]
pub(crate) enum Action {
    SocialExploration,
    IndividualExploration,
    SocialReturn,
    IndividualReturn,
}

/// Draws what kind of move an agent makes and returns the actions to try, in order, until one
/// finds a place.
///
/// The agent explores with probability `rho * S^-gamma` (`S` = distinct places visited) and
/// acts socially with probability `alpha`.
pub(crate) fn draw_action_order(
    rng: &mut impl Rng,
    distinct_locations: f64,
    rho: f64,
    gamma: f64,
    alpha: f64,
) -> [Action; 3] {
    use Action::*;

    let p_explore = rho * distinct_locations.max(1.0).powf(-gamma);
    let explore = rng.gen_range(0.0_f64..1.0) < p_explore;
    let social = rng.gen_range(0.0_f64..1.0) < alpha;

    match (explore, social) {
        (true, true) => [SocialExploration, IndividualExploration, IndividualReturn],
        (true, false) => [IndividualExploration, SocialExploration, IndividualReturn],
        (false, true) => [SocialReturn, IndividualReturn, IndividualExploration],
        (false, false) => [IndividualReturn, SocialReturn, IndividualExploration],
    }
}

/// Returns to a visited place, in proportion to its visit count.
pub(crate) fn make_individual_return(
    agent: usize,
    agents: &[GeoSimAgentState],
    rng: &mut impl Rng,
    scratch: &mut GeoSimScratch,
) -> Option<usize> {
    let state = &agents[agent];
    if state.visited_locs.is_empty() {
        return None;
    }
    scratch.candidates.clear();
    scratch.cdf.clear();
    let mut cumsum = 0.0_f64;
    for &loc in &state.visited_locs {
        scratch.candidates.push(loc);
        cumsum += state.visit_counts[loc] as f64;
        scratch.cdf.push(cumsum);
    }
    if cumsum <= 0.0 {
        return None;
    }
    Some(cdf_sample(rng, &scratch.candidates, &scratch.cdf))
}

/// Any unvisited place, chosen uniformly.
pub(crate) fn make_individual_exploration(
    agent: usize,
    agents: &[GeoSimAgentState],
    n_locations: usize,
    rng: &mut impl Rng,
    scratch: &mut GeoSimScratch,
) -> Option<usize> {
    let counts = &agents[agent].visit_counts;
    scratch.candidates.clear();
    scratch
        .candidates
        .extend((0..n_locations).filter(|&j| counts[j] == 0));
    if scratch.candidates.is_empty() {
        return None;
    }
    Some(scratch.candidates[rng.gen_range(0..scratch.candidates.len())])
}

/// The agent's next place (its current one if no action finds any).
pub(crate) fn choose_location_geosim(
    agent: usize,
    agents: &[GeoSimAgentState],
    graph: &mut SocialGraph,
    rng: &mut impl Rng,
    rho: f64,
    gamma: f64,
    alpha: f64,
    n_locations: usize,
    current_ts: i64,
    dt_update_s: i64,
    scratch: &mut GeoSimScratch,
) -> usize {
    let actions = draw_action_order(rng, agents[agent].s, rho, gamma, alpha);
    let edges = graph.edge_range(agent);
    let mut run = |action: Action| match action {
        Action::SocialExploration | Action::SocialReturn => {
            let mode = match action {
                Action::SocialExploration => SocialMode::Exploration,
                _ => SocialMode::Return,
            };
            make_social_action(
                agent,
                agents,
                &graph.neighbors[edges.clone()],
                &mut graph.mobility_similarity[edges.clone()],
                &mut graph.next_update_s[edges.clone()],
                mode,
                rng,
                current_ts,
                dt_update_s,
                scratch,
            )
        }
        Action::IndividualExploration => {
            make_individual_exploration(agent, agents, n_locations, rng, scratch)
        }
        Action::IndividualReturn => make_individual_return(agent, agents, rng, scratch),
    };
    // Spelled out on purpose: `find_map` over `actions` measured slower.
    let location = run(actions[0])
        .or_else(|| run(actions[1]))
        .or_else(|| run(actions[2]));

    location.unwrap_or(agents[agent].current_location)
}

/// Applies the pending moves stamped `cutoff_ts` or earlier, in `(time, agent)` order: updates
/// the agents and writes the output rows.
pub(crate) fn apply_pending_moves(
    pending: &mut Vec<PendingMove>,
    agents: &mut [GeoSimAgentState],
    cutoff_ts: i64,
    lats: &[f64],
    lngs: &[f64],
    out_agents: &mut Vec<i64>,
    out_ts: &mut Vec<i64>,
    out_lats: &mut Vec<f64>,
    out_lngs: &mut Vec<f64>,
) {
    // Not `Iterator::partition`: this runs once per step, and preallocating `keep` matters.
    let mut keep = Vec::with_capacity(pending.len());
    let mut apply = Vec::new();
    for mv in pending.drain(..) {
        if mv.timestamp <= cutoff_ts {
            apply.push(mv);
        } else {
            keep.push(mv);
        }
    }
    apply.sort_by_key(|m| (m.timestamp, m.agent));
    for mv in apply {
        agents[mv.agent].visit(mv.location);
        agents[mv.agent].current_location = mv.location;
        out_agents.push(mv.agent as i64 + 1);
        out_ts.push(mv.timestamp);
        out_lats.push(lats[mv.location]);
        out_lngs.push(lngs[mv.location]);
    }
    *pending = keep;
}

/// Simulates `n_agents` GeoSim agents.
///
/// - `neighbor_starts` (length `n_agents + 1`) and `neighbors`: the friendship graph in CSR form.
/// - `rho`, `gamma`: exploration probability `rho * S^-gamma`; `alpha`: probability of a social
///   move.
/// - `beta`, `tau`, `xmin`: waiting times in hours, a truncated power law.
/// - `indipendency_window_s`: how old a move must be before others see it.
/// - `dt_update_mob_sim_s`: how often the similarity of a friendship is recomputed.
///
/// 1. Place every agent and draw its first move time.
/// 2. Repeatedly take the agent with the earliest move time, apply the moves that are now old
///    enough, choose its place and draw its next time.
/// 3. Apply the remaining moves.
pub fn simulate_geosim_impl(
    lats: &[f64],
    lngs: &[f64],
    neighbor_starts: &[usize],
    neighbors: &[usize],
    rho: f64,
    gamma: f64,
    alpha: f64,
    beta: f64,
    tau: f64,
    xmin: f64,
    start_ts: i64,
    end_ts: i64,
    indipendency_window_s: i64,
    dt_update_mob_sim_s: i64,
    n_agents: usize,
    master_seed: Option<u64>,
    starting_locs: Option<&[usize]>,
) -> GeoSimResult {
    let n_locations = lats.len();
    if n_locations < 2 {
        return Err("need at least 2 locations".to_string());
    }
    validate_starting_locs(starting_locs, n_locations)?;
    if neighbor_starts.len() != n_agents + 1 {
        return Err(format!(
            "neighbor_starts must have length n_agents+1={}, got {}",
            n_agents + 1,
            neighbor_starts.len()
        ));
    }

    let master_seed = master_seed.unwrap_or_else(rand::random);
    let alpha_param = 1.0 + beta;
    let lambda_ = 1.0 / tau;

    // Each agent has one random stream per use (stream 1 draws its starting place), so that
    // when it moves says nothing about where it goes.
    let stream = |purpose: u64| -> Vec<Xoshiro256PlusPlus> {
        (0..n_agents)
            .map(|i| Xoshiro256PlusPlus::seed_from_u64(derive_agent_seed(master_seed, i, purpose)))
            .collect()
    };
    let mut choice_rngs = stream(0);
    let mut time_rngs = stream(2);

    // 1. Initial places and first move times.
    let mut agents: Vec<GeoSimAgentState> = (0..n_agents)
        .map(|_| GeoSimAgentState::new(n_locations, start_ts))
        .collect();

    let mut graph = SocialGraph::new(neighbor_starts.to_vec(), neighbors.to_vec(), start_ts);

    for (i, agent) in agents.iter_mut().enumerate() {
        let loc = match starting_locs {
            Some(sl) if i < sl.len() => sl[i],
            _ => {
                let mut rng =
                    Xoshiro256PlusPlus::seed_from_u64(derive_agent_seed(master_seed, i, 1));
                rng.gen_range(0..n_locations)
            }
        };
        agent.current_location = loc;
        agent.home_location = loc;
        agent.visit(loc);

        let wait_h = sample_tpl_rng(&mut time_rngs[i], xmin, alpha_param, lambda_);
        agent.time_next_move = start_ts + (wait_h * SECONDS_PER_HOUR) as i64;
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

    let mut heap: BinaryHeap<(Reverse<i64>, usize)> = BinaryHeap::new();
    for (i, agent) in agents.iter().enumerate() {
        heap.push((Reverse(agent.time_next_move), i));
    }

    let mut pending: Vec<PendingMove> = Vec::new();
    let mut scratch = GeoSimScratch::new();

    // 2. Event loop, earliest move first.
    while let Some((Reverse(current_ts), agent)) = heap.peek().copied() {
        if current_ts >= end_ts {
            break;
        }
        heap.pop();

        let cutoff = current_ts - indipendency_window_s;
        apply_pending_moves(
            &mut pending,
            &mut agents,
            cutoff,
            lats,
            lngs,
            &mut out_agents,
            &mut out_ts,
            &mut out_lats_vec,
            &mut out_lngs_vec,
        );

        let loc = choose_location_geosim(
            agent,
            &agents,
            &mut graph,
            &mut choice_rngs[agent],
            rho,
            gamma,
            alpha,
            n_locations,
            current_ts,
            dt_update_mob_sim_s,
            &mut scratch,
        );

        pending.push(PendingMove {
            agent,
            location: loc,
            timestamp: current_ts,
        });

        let wait_h = sample_tpl_rng(&mut time_rngs[agent], xmin, alpha_param, lambda_);
        let next_ts = current_ts + (wait_h * SECONDS_PER_HOUR) as i64;
        agents[agent].time_next_move = next_ts;

        if next_ts < end_ts {
            heap.push((Reverse(next_ts), agent));
        }
    }

    // 3. Flush.
    apply_pending_moves(
        &mut pending,
        &mut agents,
        end_ts,
        lats,
        lngs,
        &mut out_agents,
        &mut out_ts,
        &mut out_lats_vec,
        &mut out_lngs_vec,
    );

    Ok((out_agents, out_lats_vec, out_lngs_vec, out_ts))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mean hours until the first move, of the agents whose first move explores and of those
    /// whose first move returns.
    fn mean_first_waits(seed: u64) -> (f64, f64) {
        let n_agents = 4000;
        let neighbor_starts = vec![0; n_agents + 1];
        let starting_locs = vec![0; n_agents];
        // With one visited place, the first move explores with probability rho = 0.5. The waiting
        // time is near `xmin - tau ln(1 - u)`, so a shared `u` would show.
        let (agents, lats, _, timestamps) = simulate_geosim_impl(
            &[0.0, 1.0],
            &[0.0, 1.0],
            &neighbor_starts,
            &[],
            0.5,
            0.2,
            0.0,
            0.0,
            5.0,
            10.0,
            0,
            1000 * 3600,
            1,
            3600,
            n_agents,
            Some(seed),
            Some(&starting_locs),
        )
        .unwrap();

        let mut seen = vec![false; n_agents];
        let (mut explored, mut returned) = ((0.0, 0), (0.0, 0));
        // Rows are in time order after each agent's start row.
        for row in n_agents..agents.len() {
            let agent = agents[row] as usize - 1;
            if !std::mem::replace(&mut seen[agent], true) {
                let group = if lats[row] == 1.0 {
                    &mut explored
                } else {
                    &mut returned
                };
                group.0 += timestamps[row] as f64 / SECONDS_PER_HOUR;
                group.1 += 1;
            }
        }
        (
            explored.0 / f64::from(explored.1),
            returned.0 / f64::from(returned.1),
        )
    }

    #[test]
    fn first_move_choice_does_not_depend_on_the_first_waiting_time() {
        let (explorers, returners) = mean_first_waits(42);
        assert!(
            (explorers - returners).abs() < 0.5,
            "explorers waited {explorers} h, returners {returners} h"
        );
    }

    #[test]
    fn a_seed_reproduces_the_simulation() {
        assert_eq!(mean_first_waits(7), mean_first_waits(7));
    }
}
