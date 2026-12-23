//! Imai-Iri simplification (Imai & Iri, 1988): few segments within a distance tolerance.
//!
//! 1. For every point, find the farthest point a segment from it can reach
//!    ([`super::corridor`]).
//! 2. Cover the trajectory in few jumps: from each anchor, go to the end if a segment to it is
//!    feasible, else to the feasible point that itself reaches farthest.
//!
//! Every dropped point is within the tolerance of the segment that replaces it, in the local
//! planar projection.

use crate::utils::haversine::project_local_planar_km;

use super::corridor::Corridor;

/// Indices kept, with `epsilon_km` as the tolerance.
pub fn imai_iri_indices(lats: &[f64], lngs: &[f64], epsilon_km: f64) -> Vec<usize> {
    let n = lats.len();
    if n <= 2 {
        return (0..n).collect();
    }

    let coords = project_local_planar_km(lats, lngs);
    let mut corridor = Corridor::new(&coords, epsilon_km);
    let farthest_reach: Vec<usize> = (0..n - 1).map(|i| corridor.farthest(i)).collect();

    let mut path = vec![0usize];
    let mut anchor = 0usize;

    while anchor < n - 1 {
        let limit = farthest_reach[anchor];
        // Nothing reaches past the last point, which therefore wins outright. `anchor + 1` is
        // always feasible, so every jump moves on.
        let best = if limit == n - 1 {
            limit
        } else {
            corridor.best_end(anchor, limit, |end| farthest_reach[end])
        };

        path.push(best);
        anchor = best;
    }

    path
}
