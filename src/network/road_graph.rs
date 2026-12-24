//! Road/rail routing with contraction hierarchies (`fast_paths`).
//!
//! The graph is prepared once, then each shortest-path query is a fast bidirectional search.
//! Edge weights are travel times in deciseconds (`_ds`), so "shortest" means quickest; physical
//! lengths are carried separately and summed along the chosen path.
//!
//! Also holds nearest-node snapping, using a k-d tree over points on the unit sphere.

use crate::utils::haversine::haversine_km;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// A point on the unit sphere and its row in the input.
#[derive(Clone, Copy)]
struct SpherePoint {
    xyz: [f64; 3],
    index: usize,
}

struct KdNode {
    point: SpherePoint,
    axis: usize,
    left: Option<Box<KdNode>>,
    right: Option<Box<KdNode>>,
}

/// `(lat, lng)` in degrees as a 3D unit vector, so straight-line distance orders points the
/// same way great-circle distance does.
fn unit_sphere(lat: f64, lng: f64) -> [f64; 3] {
    let lat = lat.to_radians();
    let lng = lng.to_radians();
    let cos_lat = lat.cos();
    [cos_lat * lng.cos(), cos_lat * lng.sin(), lat.sin()]
}

/// Builds a balanced k-d tree, splitting on x, y, z in turn (reorders `points`).
fn build_kd_tree(points: &mut [SpherePoint], depth: usize) -> Option<Box<KdNode>> {
    if points.is_empty() {
        return None;
    }
    let axis = depth % 3;
    let mid = points.len() / 2;
    points.select_nth_unstable_by(mid, |left, right| {
        left.xyz[axis]
            .total_cmp(&right.xyz[axis])
            .then_with(|| left.index.cmp(&right.index))
    });
    let (left, middle_and_right) = points.split_at_mut(mid);
    let (point, right) = middle_and_right
        .split_first_mut()
        .expect("non-empty midpoint");
    Some(Box::new(KdNode {
        point: *point,
        axis,
        left: build_kd_tree(left, depth + 1),
        right: build_kd_tree(right, depth + 1),
    }))
}

fn squared_distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    (left[0] - right[0]).mul_add(
        left[0] - right[0],
        (left[1] - right[1]).mul_add(
            left[1] - right[1],
            (left[2] - right[2]) * (left[2] - right[2]),
        ),
    )
}

/// Updates `best = (index, squared distance)` with the nearest point under `node`; the lowest
/// index wins a tie.
fn nearest_kd(node: &KdNode, query: [f64; 3], best: &mut (usize, f64)) {
    let distance = squared_distance(query, node.point.xyz);
    if distance < best.1 || (distance == best.1 && node.point.index < best.0) {
        *best = (node.point.index, distance);
    }
    let delta = query[node.axis] - node.point.xyz[node.axis];
    let (near, far) = if delta <= 0.0 {
        (&node.left, &node.right)
    } else {
        (&node.right, &node.left)
    };
    if let Some(child) = near {
        nearest_kd(child, query, best);
    }
    if delta * delta <= best.1
        && let Some(child) = far
    {
        nearest_kd(child, query, best);
    }
}

/// A prepared routing graph.
pub struct RoadGraph {
    fast_graph: fast_paths::FastGraph,
    edge_weight_ds: FxHashMap<(usize, usize), i64>,
    edge_length_m: FxHashMap<(usize, usize), f64>,
    node_lat: Vec<f64>,
    node_lng: Vec<f64>,
}

/// Nearest reference point for every query point, in parallel.
///
/// Returns `(index, distance_m)`: the row of the reference point and the Haversine distance in
/// metres. Non-finite reference points are ignored; a non-finite query, or an empty reference
/// set, gives `-1` and `INFINITY`.
///
/// Useful when there is a node table but no prepared [`RoadGraph`].
pub fn batch_nearest_coordinates(
    query_lat: &[f64],
    query_lng: &[f64],
    reference_lat: &[f64],
    reference_lng: &[f64],
) -> (Vec<i64>, Vec<f64>) {
    let mut reference_points: Vec<SpherePoint> = reference_lat
        .iter()
        .zip(reference_lng.iter())
        .enumerate()
        .filter(|&(_, (&lat, &lng))| lat.is_finite() && lng.is_finite())
        .map(|(index, (&lat, &lng))| SpherePoint {
            xyz: unit_sphere(lat, lng),
            index,
        })
        .collect();
    let Some(tree) = build_kd_tree(&mut reference_points, 0) else {
        return (
            vec![-1; query_lat.len()],
            vec![f64::INFINITY; query_lat.len()],
        );
    };
    query_lat
        .par_iter()
        .zip(query_lng.par_iter())
        .map(|(&lat, &lng)| {
            if !lat.is_finite() || !lng.is_finite() {
                return (-1, f64::INFINITY);
            }
            let mut best = (usize::MAX, f64::INFINITY);
            nearest_kd(&tree, unit_sphere(lat, lng), &mut best);
            let distance_m =
                haversine_km(lat, lng, reference_lat[best.0], reference_lng[best.0]) * 1000.0;
            (best.0 as i64, distance_m)
        })
        .unzip()
}

impl RoadGraph {
    /// Prepares a graph from directed edges with travel-time weights (deciseconds).
    ///
    /// Of several edges between the same pair of nodes the quickest is kept, self-loops are
    /// dropped (`fast_paths` does not allow them) and a weight of 0 is raised to 1.
    pub fn build(edge_from: &[usize], edge_to: &[usize], edge_weight_ds: &[usize]) -> Self {
        Self::build_with_length(edge_from, edge_to, edge_weight_ds, &[])
    }

    /// [`Self::build`] plus the length in metres of each edge, reported by
    /// [`batch_road_distances`]. Lengths do not affect which route is chosen; missing entries
    /// count as 0.
    pub fn build_with_length(
        edge_from: &[usize],
        edge_to: &[usize],
        edge_weight_ds: &[usize],
        edge_length_m: &[f64],
    ) -> Self {
        Self::build_with_length_and_coords(
            edge_from,
            edge_to,
            edge_weight_ds,
            edge_length_m,
            &[],
            &[],
        )
    }

    /// [`Self::build_with_length`] plus the coordinates of each node (indexed by node id), used
    /// for route geometry and snapping. Nodes beyond the arrays have no coordinates.
    pub fn build_with_length_and_coords(
        edge_from: &[usize],
        edge_to: &[usize],
        edge_weight_ds: &[usize],
        edge_length_m: &[f64],
        node_lat: &[f64],
        node_lng: &[f64],
    ) -> Self {
        // 1. Keep one edge per (from, to) pair.
        let mut deduped: FxHashMap<(usize, usize), (usize, f64)> =
            FxHashMap::with_capacity_and_hasher(edge_from.len(), Default::default());
        for i in 0..edge_from.len() {
            let (from, to) = (edge_from[i], edge_to[i]);
            if from == to {
                continue;
            }
            let w = edge_weight_ds[i].max(1);
            let len = edge_length_m.get(i).copied().unwrap_or(0.0);
            deduped
                .entry((from, to))
                .and_modify(|existing| {
                    if w < existing.0 {
                        *existing = (w, len);
                    }
                })
                .or_insert((w, len));
        }

        // 2. Build the contraction hierarchy (the slow step).
        let mut input_graph = fast_paths::InputGraph::new();
        for (&(from, to), &(w, _)) in &deduped {
            input_graph.add_edge(from, to, w);
        }
        input_graph.freeze();
        let fast_graph = fast_paths::prepare(&input_graph);

        // 3. Keep per-edge weight and length for reading paths back.
        let mut edge_weight_ds =
            FxHashMap::with_capacity_and_hasher(deduped.len(), Default::default());
        let mut edge_length_m =
            FxHashMap::with_capacity_and_hasher(deduped.len(), Default::default());
        for ((from, to), (w, len)) in deduped {
            edge_weight_ds.insert((from, to), w as i64);
            edge_length_m.insert((from, to), len);
        }

        Self {
            fast_graph,
            edge_weight_ds,
            edge_length_m,
            node_lat: node_lat.to_vec(),
            node_lng: node_lng.to_vec(),
        }
    }

    /// Scratch state for queries. It is sized to the graph, so reuse one across queries.
    pub fn new_calculator(&self) -> fast_paths::PathCalculator {
        fast_paths::create_calculator(&self.fast_graph)
    }

    /// `(total weight, node path including both ends)`, or `None` if `to` cannot be reached.
    pub fn shortest_path(
        &self,
        calc: &mut fast_paths::PathCalculator,
        from: usize,
        to: usize,
    ) -> Option<(usize, Vec<usize>)> {
        let path = calc.calc_path(&self.fast_graph, from, to)?;
        Some((path.get_weight(), path.get_nodes().clone()))
    }

    /// Weight of the edge `from -> to`, 0 if there is no such edge.
    pub fn edge_weight_ds(&self, from: usize, to: usize) -> i64 {
        *self.edge_weight_ds.get(&(from, to)).unwrap_or(&0)
    }

    /// Length in metres of the edge `from -> to`, 0 if there is no such edge.
    pub fn edge_length_m(&self, from: usize, to: usize) -> f64 {
        *self.edge_length_m.get(&(from, to)).unwrap_or(&0.0)
    }

    /// `(lat, lng)` of `node`, or `None` if the graph has no coordinates for it.
    pub fn node_coord(&self, node: usize) -> Option<(f64, f64)> {
        if node < self.node_lat.len() {
            Some((self.node_lat[node], self.node_lng[node]))
        } else {
            None
        }
    }

    /// Snaps each coordinate to the nearest graph node; see [`batch_nearest_coordinates`].
    pub fn batch_nearest_nodes(
        &self,
        latitudes: &[f64],
        longitudes: &[f64],
    ) -> (Vec<i64>, Vec<f64>) {
        batch_nearest_coordinates(latitudes, longitudes, &self.node_lat, &self.node_lng)
    }
}

/// Queries per parallel chunk.
///
/// A `PathCalculator` allocates memory proportional to the graph, so each chunk creates one and
/// reuses it. Creating one per query costs far more than the query. Four chunks per thread
/// still balances the load.
fn query_chunk_size(n_queries: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    (n_queries / (threads * 4)).max(1)
}

/// Length in metres of the quickest route for each `(from, to)` query.
///
/// Returns `(distance_m, connected)`. A negative node id (not snapped) or an unreachable pair
/// gives `(0.0, false)`; the caller decides on a fallback.
pub fn batch_road_distances(
    graph: &RoadGraph,
    from_nodes: &[i64],
    to_nodes: &[i64],
) -> (Vec<f64>, Vec<bool>) {
    let chunk_size = query_chunk_size(from_nodes.len());

    from_nodes
        .par_chunks(chunk_size)
        .zip(to_nodes.par_chunks(chunk_size))
        .flat_map_iter(|(from_chunk, to_chunk)| {
            let mut calc = graph.new_calculator();
            from_chunk
                .iter()
                .zip(to_chunk.iter())
                .map(move |(&from, &to)| {
                    if from < 0 || to < 0 {
                        return (0.0, false);
                    }
                    match graph.shortest_path(&mut calc, from as usize, to as usize) {
                        Some((_weight_ds, nodes)) => {
                            let d: f64 = nodes
                                .windows(2)
                                .map(|w| graph.edge_length_m(w[0], w[1]))
                                .sum();
                            (d, true)
                        }
                        None => (0.0, false),
                    }
                })
                .collect::<Vec<_>>()
        })
        .unzip()
}

/// `(lats, lngs, cumulative weight, connected, starts, ends)`; see [`batch_road_routes`].
type RouteBatch = (
    Vec<f64>,
    Vec<f64>,
    Vec<i64>,
    Vec<bool>,
    Vec<usize>,
    Vec<usize>,
);

/// Waypoints of one route: `(lats, lngs, cumulative weight, connected)`.
type RouteQueryResult = (Vec<f64>, Vec<f64>, Vec<i64>, bool);

/// The geometry of the quickest route for each `(from, to)` query.
///
/// Returns `(lats, lngs, cum_weight_ds, connected, starts, ends)`. The waypoints of all queries
/// are stored back to back, query `i` owning `starts[i]..ends[i]`. Each route has at most
/// `max_waypoints` points, each with the travel time (deciseconds) from the start. Nodes
/// without coordinates are omitted, but their travel time still counts. An unsnapped or
/// unreachable query has `connected[i] == false` and no waypoints.
pub fn batch_road_routes(
    graph: &RoadGraph,
    from_nodes: &[i64],
    to_nodes: &[i64],
    max_waypoints: usize,
) -> RouteBatch {
    let chunk_size = query_chunk_size(from_nodes.len());

    let per_query: Vec<RouteQueryResult> = from_nodes
        .par_chunks(chunk_size)
        .zip(to_nodes.par_chunks(chunk_size))
        .flat_map_iter(|(from_chunk, to_chunk)| {
            let mut calc = graph.new_calculator();
            from_chunk
                .iter()
                .zip(to_chunk.iter())
                .map(move |(&from, &to)| {
                    if from < 0 || to < 0 {
                        return (Vec::new(), Vec::new(), Vec::new(), false);
                    }
                    match graph.shortest_path(&mut calc, from as usize, to as usize) {
                        Some((_weight_ds, nodes)) => {
                            let mut lats_full = Vec::with_capacity(nodes.len());
                            let mut lngs_full = Vec::with_capacity(nodes.len());
                            let mut cum_full: Vec<i64> = Vec::with_capacity(nodes.len());
                            let mut cum = 0i64;
                            for (i, &node) in nodes.iter().enumerate() {
                                if i > 0 {
                                    cum += graph.edge_weight_ds(nodes[i - 1], node);
                                }
                                if let Some((lat, lng)) = graph.node_coord(node) {
                                    lats_full.push(lat);
                                    lngs_full.push(lng);
                                    cum_full.push(cum);
                                }
                            }
                            let (lat_d, lng_d, cum_d) = subsample_waypoints(
                                &lats_full,
                                &lngs_full,
                                &cum_full,
                                max_waypoints,
                            );
                            (lat_d, lng_d, cum_d, true)
                        }
                        None => (Vec::new(), Vec::new(), Vec::new(), false),
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut out_lats = Vec::new();
    let mut out_lngs = Vec::new();
    let mut out_cum = Vec::new();
    let mut connected = Vec::with_capacity(per_query.len());
    let mut starts = Vec::with_capacity(per_query.len());
    let mut ends = Vec::with_capacity(per_query.len());
    for (lat_d, lng_d, cum_d, is_connected) in per_query {
        let start = out_lats.len();
        out_lats.extend(lat_d);
        out_lngs.extend(lng_d);
        out_cum.extend(cum_d);
        starts.push(start);
        ends.push(out_lats.len());
        connected.push(is_connected);
    }

    (out_lats, out_lngs, out_cum, connected, starts, ends)
}

/// Flow per directed edge.
type EdgeFlowMap = FxHashMap<(usize, usize), f64>;

/// Adds up origin-destination flows on the edges of their quickest routes (like stplanr's
/// `overline`).
///
/// Returns `(edge_from, edge_to, flow, dropped_flow)`, edges sorted by decreasing flow.
/// `dropped_flow` is the total of the queries that have no route or an unsnapped end.
pub fn batch_route_edge_flows(
    graph: &RoadGraph,
    from_nodes: &[i64],
    to_nodes: &[i64],
    flows: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>, f64) {
    let chunk_size = query_chunk_size(from_nodes.len());

    let (edge_maps, dropped): (Vec<EdgeFlowMap>, Vec<f64>) = from_nodes
        .par_chunks(chunk_size)
        .zip(to_nodes.par_chunks(chunk_size))
        .zip(flows.par_chunks(chunk_size))
        .map(|((from_chunk, to_chunk), flow_chunk)| {
            let mut calc = graph.new_calculator();
            let mut local = EdgeFlowMap::default();
            let mut local_dropped = 0.0;
            for ((&from, &to), &flow) in from_chunk
                .iter()
                .zip(to_chunk.iter())
                .zip(flow_chunk.iter())
            {
                if from < 0 || to < 0 {
                    local_dropped += flow;
                    continue;
                }
                match graph.shortest_path(&mut calc, from as usize, to as usize) {
                    Some((_weight_ds, nodes)) => {
                        for w in nodes.windows(2) {
                            *local.entry((w[0], w[1])).or_insert(0.0) += flow;
                        }
                    }
                    None => {
                        local_dropped += flow;
                    }
                }
            }
            (local, local_dropped)
        })
        .unzip();

    let mut merged = EdgeFlowMap::default();
    for m in edge_maps {
        for (k, v) in m {
            *merged.entry(k).or_insert(0.0) += v;
        }
    }
    let dropped_flow: f64 = dropped.iter().sum();

    let mut entries: Vec<((usize, usize), f64)> = merged.into_iter().collect();
    entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut edge_from_out = Vec::with_capacity(entries.len());
    let mut edge_to_out = Vec::with_capacity(entries.len());
    let mut flow_out = Vec::with_capacity(entries.len());
    for ((f, t), flow) in entries {
        edge_from_out.push(f);
        edge_to_out.push(t);
        flow_out.push(flow);
    }

    (edge_from_out, edge_to_out, flow_out, dropped_flow)
}

/// Picks at most `max_points` evenly spaced waypoints, always keeping the first and last.
/// Returns the input unchanged if it is short enough or `max_points < 2`.
pub fn subsample_waypoints(
    lats: &[f64],
    lngs: &[f64],
    times: &[i64],
    max_points: usize,
) -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let n = lats.len();
    if n <= max_points || max_points < 2 {
        return (lats.to_vec(), lngs.to_vec(), times.to_vec());
    }
    let mut idxs = Vec::with_capacity(max_points);
    let step = (n - 1) as f64 / (max_points - 1) as f64;
    for i in 0..max_points {
        let idx = ((i as f64) * step).round() as usize;
        idxs.push(idx.min(n - 1));
    }
    idxs.dedup();
    (
        idxs.iter().map(|&i| lats[i]).collect(),
        idxs.iter().map(|&i| lngs[i]).collect(),
        idxs.iter().map(|&i| times[i]).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortest_path_over_a_chain() {
        // 0 -> 1 -> 2 -> 3, plus a direct but slower 0 -> 3 edge.
        let edge_from = vec![0, 1, 2, 0];
        let edge_to = vec![1, 2, 3, 3];
        let edge_weight = vec![10, 10, 10, 100];
        let graph = RoadGraph::build(&edge_from, &edge_to, &edge_weight);
        let mut calc = graph.new_calculator();
        let (weight, nodes) = graph.shortest_path(&mut calc, 0, 3).expect("path exists");
        assert_eq!(weight, 30);
        assert_eq!(nodes, vec![0, 1, 2, 3]);
    }

    #[test]
    fn disconnected_pair_returns_none() {
        let edge_from = vec![0, 2];
        let edge_to = vec![1, 3];
        let edge_weight = vec![5, 5];
        let graph = RoadGraph::build(&edge_from, &edge_to, &edge_weight);
        let mut calc = graph.new_calculator();
        assert!(graph.shortest_path(&mut calc, 0, 3).is_none());
    }

    #[test]
    fn shortest_path_length_over_a_chain() {
        // Same topology as `shortest_path_over_a_chain`: 0 -> 1 -> 2 -> 3 is
        // faster by weight (30 vs 100) but the direct 0 -> 3 edge is shorter
        // by length (50 vs 600). Distance must be summed along the
        // time-optimal path, not looked up per query pair directly.
        let edge_from = vec![0, 1, 2, 0];
        let edge_to = vec![1, 2, 3, 3];
        let edge_weight = vec![10, 10, 10, 100];
        let edge_length = vec![100.0, 200.0, 300.0, 50.0];
        let graph = RoadGraph::build_with_length(&edge_from, &edge_to, &edge_weight, &edge_length);
        let (distances, connected) = batch_road_distances(&graph, &[0], &[3]);
        assert_eq!(connected, vec![true]);
        assert_eq!(distances, vec![600.0]);
    }

    #[test]
    fn disconnected_pair_reports_not_connected() {
        let edge_from = vec![0, 2];
        let edge_to = vec![1, 3];
        let edge_weight = vec![5, 5];
        let edge_length = vec![10.0, 10.0];
        let graph = RoadGraph::build_with_length(&edge_from, &edge_to, &edge_weight, &edge_length);
        let (distances, connected) = batch_road_distances(&graph, &[0], &[3]);
        assert_eq!(connected, vec![false]);
        assert_eq!(distances, vec![0.0]);
    }

    #[test]
    fn negative_node_id_reports_not_connected() {
        let edge_from = vec![0, 1];
        let edge_to = vec![1, 2];
        let edge_weight = vec![5, 5];
        let edge_length = vec![10.0, 10.0];
        let graph = RoadGraph::build_with_length(&edge_from, &edge_to, &edge_weight, &edge_length);
        let (distances, connected) = batch_road_distances(&graph, &[-1], &[2]);
        assert_eq!(connected, vec![false]);
        assert_eq!(distances, vec![0.0]);
    }

    #[test]
    fn batch_reuses_one_calculator_across_mixed_queries() {
        // 0 -> 1 -> 2 -> 3 chain (connected), plus an isolated 4 -> 5 edge
        // (disconnected from the chain), queried in one batch alongside a
        // negative "unsnapped" node id, to prove per-index correctness when
        // several query kinds are interleaved against one shared calculator.
        let edge_from = vec![0, 1, 2, 4];
        let edge_to = vec![1, 2, 3, 5];
        let edge_weight = vec![10, 10, 10, 10];
        let edge_length = vec![100.0, 200.0, 300.0, 400.0];
        let graph = RoadGraph::build_with_length(&edge_from, &edge_to, &edge_weight, &edge_length);
        let (distances, connected) = batch_road_distances(&graph, &[0, 0, -1, 4], &[3, 5, 2, 5]);
        assert_eq!(connected, vec![true, false, false, true]);
        assert_eq!(distances, vec![600.0, 0.0, 0.0, 400.0]);
    }

    #[test]
    fn subsample_keeps_endpoints_and_caps_length() {
        let lats: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let lngs: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let times: Vec<i64> = (0..20).collect();
        let (lat, lng, t) = subsample_waypoints(&lats, &lngs, &times, 5);
        assert!(lat.len() <= 5);
        assert_eq!(lat.first(), Some(&0.0));
        assert_eq!(lat.last(), Some(&19.0));
        assert_eq!(lng.first(), Some(&0.0));
        assert_eq!(t.last(), Some(&19));
    }

    #[test]
    fn batch_routes_returns_full_chain_geometry_under_cap() {
        let edge_from = vec![0, 1, 2];
        let edge_to = vec![1, 2, 3];
        let edge_weight = vec![10, 10, 10];
        let edge_length = vec![100.0, 100.0, 100.0];
        let node_lat = vec![0.0, 1.0, 2.0, 3.0];
        let node_lng = vec![0.0, 1.0, 2.0, 3.0];
        let graph = RoadGraph::build_with_length_and_coords(
            &edge_from,
            &edge_to,
            &edge_weight,
            &edge_length,
            &node_lat,
            &node_lng,
        );
        let (lats, lngs, cum, connected, starts, ends) = batch_road_routes(&graph, &[0], &[3], 10);
        assert_eq!(connected, vec![true]);
        assert_eq!(starts, vec![0]);
        assert_eq!(ends, vec![4]);
        assert_eq!(lats, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(lngs, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(cum, vec![0, 10, 20, 30]);
    }

    #[test]
    fn batch_routes_decimates_a_long_chain() {
        let n = 20;
        let edge_from: Vec<usize> = (0..n - 1).collect();
        let edge_to: Vec<usize> = (1..n).collect();
        let edge_weight = vec![10; n - 1];
        let edge_length = vec![100.0; n - 1];
        let node_lat: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let node_lng: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let graph = RoadGraph::build_with_length_and_coords(
            &edge_from,
            &edge_to,
            &edge_weight,
            &edge_length,
            &node_lat,
            &node_lng,
        );
        let (lats, lngs, cum, connected, starts, ends) =
            batch_road_routes(&graph, &[0], &[(n - 1) as i64], 5);
        assert_eq!(connected, vec![true]);
        let len = ends[0] - starts[0];
        assert!(len <= 5);
        assert_eq!(lats.first(), Some(&0.0));
        assert_eq!(lats.last(), Some(&((n - 1) as f64)));
        assert_eq!(lngs.first(), Some(&0.0));
        assert_eq!(cum.first(), Some(&0));
        assert_eq!(cum.last(), Some(&(((n - 1) * 10) as i64)));
    }

    #[test]
    fn batch_routes_reports_disconnected_and_unsnapped_as_zero_waypoints() {
        let edge_from = vec![0, 2];
        let edge_to = vec![1, 3];
        let edge_weight = vec![5, 5];
        let edge_length = vec![10.0, 10.0];
        let node_lat = vec![0.0, 1.0, 2.0, 3.0];
        let node_lng = vec![0.0, 1.0, 2.0, 3.0];
        let graph = RoadGraph::build_with_length_and_coords(
            &edge_from,
            &edge_to,
            &edge_weight,
            &edge_length,
            &node_lat,
            &node_lng,
        );
        let (lats, _lngs, _cum, connected, starts, ends) =
            batch_road_routes(&graph, &[0, -1], &[3, 2], 10);
        assert_eq!(connected, vec![false, false]);
        assert_eq!(starts, vec![0, 0]);
        assert_eq!(ends, vec![0, 0]);
        assert!(lats.is_empty());
    }

    #[test]
    fn batch_route_edge_flows_accumulates_along_shared_path() {
        // 0 -> 1 -> 2 -> 3 chain; queries (0,3), (1,3), (2,3) share
        // increasingly short suffixes of the chain, plus one unsnapped query
        // whose flow must land in `dropped_flow` instead of any edge.
        let edge_from = vec![0, 1, 2];
        let edge_to = vec![1, 2, 3];
        let edge_weight = vec![10, 10, 10];
        let graph = RoadGraph::build(&edge_from, &edge_to, &edge_weight);
        let (edge_from_out, edge_to_out, flow_out, dropped_flow) =
            batch_route_edge_flows(&graph, &[0, 1, 2, -1], &[3, 3, 3, 2], &[5.0, 3.0, 0.5, 1.0]);
        assert_eq!(edge_from_out, vec![2, 1, 0]);
        assert_eq!(edge_to_out, vec![3, 2, 1]);
        assert_eq!(flow_out, vec![8.5, 8.0, 5.0]);
        assert_eq!(dropped_flow, 1.0);
    }
}
