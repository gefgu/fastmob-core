//! Ramer-Douglas-Peucker simplification, computed by `geo`.

use geo::{LineString, SimplifyIdx};

use crate::utils::haversine::project_local_planar_km;

/// Indices kept. Coordinates are projected to a local plane first, so `epsilon_km` is a distance
/// in km rather than in degrees.
pub fn douglas_peucker_indices(lats: &[f64], lngs: &[f64], epsilon_km: f64) -> Vec<usize> {
    let coords = project_local_planar_km(lats, lngs);
    let line = LineString::from(coords);
    line.simplify_idx(epsilon_km)
}
