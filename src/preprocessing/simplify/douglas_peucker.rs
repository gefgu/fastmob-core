//! Ramer-Douglas-Peucker simplification.
//!
//! The recursion is the one of `geo`'s `SimplifyIdx`, with its distance and its choice between
//! equally far points, so the kept points are the same. The two sides of a split do not depend
//! on each other, so long ones run on separate threads.

use geo::{Coord, Distance, Euclidean, Line};

use crate::utils::haversine::project_local_planar_km;

/// Both sides of a split must have this many points to be worth two threads.
const PARALLEL_MIN_LEN: usize = 1 << 13;

/// Position and distance of the point farthest from the segment joining the ends, the last one
/// among equally far points. `points` must have at least 3 entries. `(0, 0.0)` when no distance
/// is a number.
fn farthest(points: &[Coord<f64>]) -> (usize, f64) {
    let chord = Line::new(points[0], points[points.len() - 1]);
    let mut best = (0, 0.0);
    for (i, &point) in points.iter().enumerate().take(points.len() - 1).skip(1) {
        let distance = Euclidean.distance(point, &chord);
        if distance >= best.1 {
            best = (i, distance);
        }
    }
    best
}

/// Marks the points kept between the ends of `points`; `interior` has one flag for each.
fn mark_interior(points: &[Coord<f64>], interior: &mut [bool], epsilon: f64) {
    // An explicit stack: a path that splits off one point at a time would overflow a recursion.
    let mut stack = vec![(points, interior)];
    while let Some((points, interior)) = stack.pop() {
        if points.len() <= 2 {
            continue;
        }
        let (split, distance) = farthest(points);
        // Not `distance <= epsilon`: a NaN tolerance keeps no interior point.
        if split == 0
            || !matches!(
                distance.partial_cmp(&epsilon),
                Some(std::cmp::Ordering::Greater)
            )
        {
            continue;
        }
        let (before, from_split) = interior.split_at_mut(split - 1);
        let (at_split, after) = from_split.split_at_mut(1);
        at_split[0] = true;
        let (left, right) = (&points[..=split], &points[split..]);
        if left.len().min(right.len()) >= PARALLEL_MIN_LEN {
            // Both sides are long, so the depth of this recursion stays below the point count
            // divided by `PARALLEL_MIN_LEN`.
            rayon::join(
                || mark_interior(left, before, epsilon),
                || mark_interior(right, after, epsilon),
            );
        } else {
            stack.push((right, after));
            stack.push((left, before));
        }
    }
}

/// Indices kept. Coordinates are projected to a local plane first, so `epsilon_km` is a distance
/// in km rather than in degrees. A tolerance of 0 or less keeps every point.
pub fn douglas_peucker_indices(lats: &[f64], lngs: &[f64], epsilon_km: f64) -> Vec<usize> {
    let n = lats.len();
    if n <= 2 || epsilon_km <= 0.0 {
        return (0..n).collect();
    }
    let coords: Vec<Coord<f64>> = project_local_planar_km(lats, lngs)
        .into_iter()
        .map(Coord::from)
        .collect();
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    mark_interior(&coords, &mut keep[1..n - 1], epsilon_km);
    (0..n).filter(|&i| keep[i]).collect()
}

#[cfg(test)]
mod tests {
    use geo::{LineString, SimplifyIdx};

    use super::*;

    /// A repeatable walk with repeated points, so that several are equally far from a chord.
    fn walk(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % 5) as f64 - 2.0
        };
        let (mut lat, mut lng) = (45.0, 3.0);
        (0..n)
            .map(|_| {
                lat += 1e-4 * next();
                lng += 1e-4 * next();
                (lat, lng)
            })
            .unzip()
    }

    fn geo_indices(lats: &[f64], lngs: &[f64], epsilon_km: f64) -> Vec<usize> {
        LineString::from(project_local_planar_km(lats, lngs)).simplify_idx(epsilon_km)
    }

    #[test]
    fn keeps_the_same_points_as_geo() {
        for n in [0, 1, 2, 3, 4, 7, 50, 400, 60_000] {
            let (lats, lngs) = walk(n, n as u64 + 3);
            for epsilon in [-1.0, 0.0, 1e-9, 0.01, 0.05, 1.0, f64::NAN, f64::INFINITY] {
                assert_eq!(
                    douglas_peucker_indices(&lats, &lngs, epsilon),
                    geo_indices(&lats, &lngs, epsilon),
                    "n={n} epsilon={epsilon}"
                );
            }
        }
    }

    #[test]
    fn repeated_and_collinear_points_match_geo() {
        let lats = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        for lngs in [
            [2.0; 6],
            [2.0, 2.1, 2.2, 2.3, 2.4, 2.5],
            [2.0, 2.1, 2.0, 2.1, 2.0, 2.0],
        ] {
            for epsilon in [1e-12, 0.001, 100.0] {
                assert_eq!(
                    douglas_peucker_indices(&lats, &lngs, epsilon),
                    geo_indices(&lats, &lngs, epsilon)
                );
            }
        }
    }
}
