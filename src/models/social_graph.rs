//! Friendship graphs for the social models, in CSR form: node `i`'s neighbours are
//! `neighbors[neighbor_starts[i]..neighbor_starts[i + 1]]`.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// CSR adjacency `(neighbor_starts, neighbors)` of an undirected edge list. Self-loops,
/// duplicates and out-of-range nodes are ignored; neighbours are sorted.
pub fn edges_to_csr(srcs: &[usize], dsts: &[usize], n_nodes: usize) -> (Vec<usize>, Vec<usize>) {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for (&s, &d) in srcs.iter().zip(dsts.iter()) {
        if s != d && s < n_nodes && d < n_nodes {
            adj[s].push(d);
            adj[d].push(s);
        }
    }
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
    }
    to_csr(&adj)
}

/// Random geometric graph: `n_nodes` points uniform in the unit square, joined when within
/// Euclidean distance `radius`. Returns CSR adjacency. Takes O(n²) time.
pub fn random_geometric_graph(n_nodes: usize, radius: f64, seed: u64) -> (Vec<usize>, Vec<usize>) {
    if n_nodes == 0 {
        return (vec![0usize], Vec::new());
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let xs: Vec<f64> = (0..n_nodes).map(|_| rng.gen_range(0.0_f64..1.0)).collect();
    let ys: Vec<f64> = (0..n_nodes).map(|_| rng.gen_range(0.0_f64..1.0)).collect();
    let r2 = radius * radius;

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for i in 0..n_nodes {
        for j in (i + 1)..n_nodes {
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            if dx * dx + dy * dy <= r2 {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    to_csr(&adj)
}

/// Flattens adjacency lists into CSR form.
fn to_csr(adj: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    let mut neighbor_starts = Vec::with_capacity(adj.len() + 1);
    let mut neighbors = Vec::new();
    neighbor_starts.push(0usize);
    for row in adj {
        neighbors.extend_from_slice(row);
        neighbor_starts.push(neighbors.len());
    }
    (neighbor_starts, neighbors)
}
