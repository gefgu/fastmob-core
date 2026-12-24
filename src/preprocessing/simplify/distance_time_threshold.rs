//! The single-pass simplifications MinDistance, MinTimeDelta and MaxDistance, after
//! MovingPandas' generalizers.

use crate::utils::haversine::{
    haversine_km, point_to_segment_distance_km, project_local_planar_km,
};
use crate::utils::timestamp::Timestamp;

/// Keeps each point at least `min_distance_km` from the previous kept one, and the last point.
pub fn min_distance_indices(lats: &[f64], lngs: &[f64], min_distance_km: f64) -> Vec<usize> {
    let n = lats.len();
    if n == 0 {
        return Vec::new();
    }

    let mut keep = vec![0usize];
    let mut prev = 0usize;

    for i in 1..n {
        let dist = haversine_km(lats[prev], lngs[prev], lats[i], lngs[i]);
        if dist >= min_distance_km {
            keep.push(i);
            prev = i;
        }
    }

    if *keep.last().expect("keep always has at least one index") != n - 1 {
        keep.push(n - 1);
    }
    keep
}

/// Keeps each point at least `min_time_delta_s` after the previous kept one, and the last point.
pub fn min_time_delta_indices<T: Timestamp>(times: &[T], min_time_delta_s: f64) -> Vec<usize> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }

    let mut keep = vec![0usize];
    let mut prev = 0usize;

    for i in 1..n {
        let delta = times[i].to_seconds() - times[prev].to_seconds();
        if delta >= min_time_delta_s {
            keep.push(i);
            prev = i;
        }
    }

    if *keep.last().expect("keep always has at least one index") != n - 1 {
        keep.push(n - 1);
    }
    keep
}

/// A streaming approximation of Douglas-Peucker.
///
/// Points since the anchor are buffered. When one of them is farther than `max_distance_km` from
/// the segment `anchor -> current point`, the point before the current one is kept and becomes the
/// anchor, so no dropped point is farther than that from the segment that replaces it. The first
/// and last points are always kept.
///
/// This differs from MovingPandas, which keeps the point before the current one but measures on
/// from the current one, and so can drop points beyond the tolerance.
pub fn max_distance_indices(lats: &[f64], lngs: &[f64], max_distance_km: f64) -> Vec<usize> {
    let n = lats.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    let coords = project_local_planar_km(lats, lngs);

    let mut keep_rows = vec![0usize];
    let mut anchor = coords[0];
    let mut buffered: Vec<(f64, f64)> = Vec::new();

    for (idx, &current) in coords.iter().enumerate().skip(1) {
        let exceeds = buffered
            .iter()
            .any(|&p| point_to_segment_distance_km(p, anchor, current) > max_distance_km);

        if exceeds {
            anchor = coords[idx - 1];
            buffered.clear();
            keep_rows.push(idx - 1);
        }
        buffered.push(current);
    }

    keep_rows.push(n - 1);
    keep_rows
}
