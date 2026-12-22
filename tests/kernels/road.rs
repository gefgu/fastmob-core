//! Road routing and snapping, checked against all-pairs shortest paths and a linear scan.

use fastmob_core::network::road_graph::*;
use rand::Rng;

use crate::common::{close, close_all, distance_km, rng};

const NODES: usize = 40;

/// A random directed graph, plus the all-pairs `(weight, length)` found by Floyd-Warshall.
struct Fixture {
    graph: RoadGraph,
    best: Vec<Vec<Option<(usize, f64)>>>,
    lats: Vec<f64>,
    lngs: Vec<f64>,
}

fn fixture() -> Fixture {
    let mut rng = rng(23);
    let (mut from, mut to, mut weight, mut length) = (vec![], vec![], vec![], vec![]);
    let mut best = vec![vec![None; NODES]; NODES];
    for (i, row) in best.iter_mut().enumerate() {
        row[i] = Some((0, 0.0));
    }
    // Nodes 0..35 are connected at random; 35.. have no road.
    for _ in 0..120 {
        let (a, b) = (rng.gen_range(0..35), rng.gen_range(0..35));
        // Large random weights make ties between routes practically impossible.
        let (w, l) = (rng.gen_range(1..1_000_000), rng.gen_range(1.0..100.0));
        (from.push(a), to.push(b), weight.push(w), length.push(l));
        if a != b && best[a][b].is_none_or(|(old, _)| w < old) {
            best[a][b] = Some((w, l));
        }
    }
    // The highest node id must appear in an edge for the graph to know it.
    (
        from.push(NODES - 1),
        to.push(NODES - 1),
        weight.push(1),
        length.push(1.0),
    );
    for k in 0..NODES {
        for i in 0..NODES {
            for j in 0..NODES {
                if let (Some(a), Some(b)) = (best[i][k], best[k][j])
                    && best[i][j].is_none_or(|(w, _): (usize, f64)| a.0 + b.0 < w)
                {
                    best[i][j] = Some((a.0 + b.0, a.1 + b.1));
                }
            }
        }
    }
    let lats: Vec<f64> = (0..NODES).map(|_| rng.gen_range(48.0..48.1)).collect();
    let lngs: Vec<f64> = (0..NODES).map(|_| rng.gen_range(2.0..2.1)).collect();
    let graph = RoadGraph::build_with_length_and_coords(&from, &to, &weight, &length, &lats, &lngs);
    Fixture {
        graph,
        best,
        lats,
        lngs,
    }
}

/// Every pair of the connected nodes, plus queries with unknown ends.
fn queries() -> (Vec<i64>, Vec<i64>) {
    let mut from = vec![-1, 0];
    let mut to = vec![0, -1];
    for a in 0..35 {
        for b in 0..35 {
            if a != b {
                from.push(a);
                to.push(b);
            }
        }
    }
    (from, to)
}

impl Fixture {
    fn expected(&self, from: i64, to: i64) -> Option<(usize, f64)> {
        if from < 0 || to < 0 {
            return None;
        }
        self.best[from as usize][to as usize]
    }
}

#[test]
fn distances_are_the_lengths_of_the_quickest_routes() {
    let f = fixture();
    let (from, to) = queries();
    let (distances, connected) = batch_road_distances(&f.graph, &from, &to);
    for k in 0..from.len() {
        let want = f.expected(from[k], to[k]);
        assert_eq!(connected[k], want.is_some());
        close(distances[k], want.map_or(0.0, |w| w.1));
    }
}

#[test]
fn routes_list_the_nodes_with_cumulative_time() {
    let f = fixture();
    let (from, to) = queries();
    let (lats, lngs, times, connected, starts, ends) =
        batch_road_routes(&f.graph, &from, &to, 1000);
    for k in 0..from.len() {
        let want = f.expected(from[k], to[k]);
        assert_eq!(connected[k], want.is_some());
        let range = starts[k]..ends[k];
        let Some((weight, length)) = want else {
            assert!(range.is_empty());
            continue;
        };
        let path = &lats[range.clone()];
        assert_eq!(path[0], f.lats[from[k] as usize]);
        assert_eq!(path[path.len() - 1], f.lats[to[k] as usize]);
        assert_eq!(times[range.start], 0);
        assert_eq!(times[range.end - 1] as usize, weight);
        assert!(times[range.clone()].is_sorted());
        // The nodes on the way have the edge lengths that add up to the route's.
        let node = |i: usize| f.lats.iter().position(|&x| x == lats[i]).unwrap();
        assert_eq!(lngs[range.start], f.lngs[node(range.start)]);
        let walked: f64 = range
            .clone()
            .skip(1)
            .map(|i| f.graph.edge_length_m(node(i - 1), node(i)))
            .sum();
        close(walked, length);
    }
    // Asking for fewer waypoints keeps both ends.
    let (short, ..) = batch_road_routes(&f.graph, &from, &to, 2);
    assert!(short.len() < lats.len());
}

#[test]
fn edge_flows_add_the_demand_of_every_route_using_the_edge() {
    let f = fixture();
    let (from, to) = queries();
    let flows: Vec<f64> = (0..from.len()).map(|k| 1.0 + (k % 7) as f64).collect();
    let (edge_from, edge_to, flow, dropped) = batch_route_edge_flows(&f.graph, &from, &to, &flows);
    let mut expected = vec![vec![0.0; NODES]; NODES];
    let mut lost = 0.0;
    let mut calc = f.graph.new_calculator();
    for k in 0..from.len() {
        if f.expected(from[k], to[k]).is_none() {
            lost += flows[k];
            continue;
        }
        let (a, b) = (from[k] as usize, to[k] as usize);
        let (weight, path) = f.graph.shortest_path(&mut calc, a, b).unwrap();
        assert_eq!(weight, f.best[a][b].unwrap().0);
        for edge in path.windows(2) {
            expected[edge[0]][edge[1]] += flows[k];
        }
    }
    close(dropped, lost);
    assert!(flow.is_sorted_by(|a, b| a >= b));
    let used = expected.iter().flatten().filter(|&&x| x > 0.0).count();
    assert_eq!(flow.len(), used);
    for k in 0..flow.len() {
        close(flow[k], expected[edge_from[k]][edge_to[k]]);
    }
}

#[test]
fn parallel_edges_keep_the_quickest_one() {
    let graph = RoadGraph::build(&[0, 0, 1], &[1, 1, 2], &[50, 20, 0]);
    let mut calc = graph.new_calculator();
    // A weight of 0 counts as 1.
    assert_eq!(
        graph.shortest_path(&mut calc, 0, 2),
        Some((21, vec![0, 1, 2]))
    );
    assert_eq!(graph.shortest_path(&mut calc, 2, 0), None);
    assert_eq!(
        (graph.edge_weight_ds(0, 1), graph.edge_weight_ds(1, 0)),
        (20, 0)
    );
    assert_eq!(graph.node_coord(0), None);
    let graph = RoadGraph::build_with_length(&[0, 0], &[1, 1], &[50, 20], &[5.0, 9.0]);
    assert_eq!(graph.edge_length_m(0, 1), 9.0);
}

#[test]
fn snapping_finds_the_nearest_node() {
    let f = fixture();
    let mut rng = rng(29);
    let lats: Vec<f64> = (0..200).map(|_| rng.gen_range(47.9..48.2)).collect();
    let lngs: Vec<f64> = (0..200).map(|_| rng.gen_range(1.9..2.2)).collect();
    let (nodes, metres) = f.graph.batch_nearest_nodes(&lats, &lngs);
    for k in 0..200 {
        let distance = |n: usize| distance_km((lats[k], lngs[k]), (f.lats[n], f.lngs[n]));
        let nearest = (0..NODES)
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .unwrap();
        assert_eq!(nodes[k], nearest as i64);
        close(metres[k], distance(nearest) * 1000.0);
    }
    let (nodes, metres) =
        batch_nearest_coordinates(&[f64::NAN, 1.0], &[1.0, 1.0], &[f64::NAN, 1.0], &[0.0, 1.0]);
    assert_eq!(nodes, [-1, 1]);
    close_all(&metres[1..], &[0.0]);
    assert!(metres[0].is_infinite());
    let (nodes, metres) = batch_nearest_coordinates(&[1.0], &[1.0], &[], &[]);
    assert_eq!((nodes, metres[0].is_infinite()), (vec![-1], true));
}

#[test]
fn waypoints_are_subsampled_evenly() {
    let values: Vec<f64> = (0..10).map(f64::from).collect();
    let times: Vec<i64> = (0..10).collect();
    let (lats, _, kept) = subsample_waypoints(&values, &values, &times, 4);
    assert_eq!(lats, [0.0, 3.0, 6.0, 9.0]);
    assert_eq!(kept, [0, 3, 6, 9]);
    assert_eq!(subsample_waypoints(&values, &values, &times, 10).2, times);
    assert_eq!(subsample_waypoints(&values, &values, &times, 1).2, times);
}
