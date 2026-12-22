//! Which straight segments from an anchor keep every skipped point within the tolerance: the
//! test shared by Chan-Chin and Imai-Iri.
//!
//! A segment is feasible if each point it skips is within the tolerance of it, in the plane the
//! coordinates are projected to. Walking away from the anchor, each point farther than the
//! tolerance from it allows only a cone of directions that pass close enough to it (the
//! "wedge"). The cones are intersected point by point, until nothing is left. A direction inside
//! the wedge is enough for points no farther from the anchor than the segment is long; farther
//! ones could lie past its end, so their distance to the segment is checked.

use crate::utils::haversine::point_to_segment_distance_km;

/// `angle` shifted by multiples of 2π to within π of `reference`, so that wedge bounds can be
/// compared.
fn normalize_near(angle: f64, reference: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let mut normalized = angle;
    while normalized - reference > std::f64::consts::PI {
        normalized -= two_pi;
    }
    while normalized - reference < -std::f64::consts::PI {
        normalized += two_pi;
    }
    normalized
}

/// Reduces `points` to the vertices of their convex hull (monotone chain). The point of a set
/// farthest from a segment is always one of them.
fn keep_convex_hull(points: &mut Vec<(f64, f64)>) {
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup();
    if points.len() <= 2 {
        return;
    }
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut hull: Vec<(f64, f64)> = Vec::with_capacity(points.len() + 1);
    // Lower chain left to right, then upper chain right to left.
    for &p in points.iter() {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower = hull.len();
    for &p in points.iter().rev().skip(1) {
        while hull.len() > lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop(); // The first point, met again.
    *points = hull;
}

/// Calls `feasible` with every `end > start` such that the segment `start`-`end` is within
/// `tolerance` of all the points between them, in increasing order. `start + 1` always is.
pub(crate) fn for_each_feasible_end(
    coords: &[(f64, f64)],
    start: usize,
    tolerance: f64,
    mut feasible: impl FnMut(usize),
) {
    let Some(&(ax, ay)) = coords.get(start) else {
        return;
    };
    let mut wedge: Option<(f64, f64)> = None;
    // The skipped points farther than the tolerance from the anchor (the others are within it of
    // any segment starting there), now and then reduced to their hull.
    let mut far: Vec<(f64, f64)> = Vec::new();
    let mut farthest_radius = 0.0f64;
    let mut reduce_at = 16;

    for (end, &(px, py)) in coords.iter().enumerate().skip(start + 1) {
        let dx = px - ax;
        let dy = py - ay;
        let distance = (dx * dx + dy * dy).sqrt();
        // The direction to the point, only worked out when something is compared with it.
        let theta = match wedge {
            Some((lo, hi)) => normalize_near(dy.atan2(dx), (lo + hi) / 2.0),
            None if distance > tolerance => dy.atan2(dx),
            None => 0.0,
        };

        let in_wedge = wedge.is_none_or(|(lo, hi)| lo <= theta && theta <= hi);
        if in_wedge
            && (distance >= farthest_radius || {
                if far.len() >= reduce_at {
                    keep_convex_hull(&mut far);
                    reduce_at = (2 * far.len()).max(16);
                }
                far.iter()
                    .all(|&p| point_to_segment_distance_km(p, (ax, ay), (px, py)) <= tolerance)
            })
        {
            feasible(end);
        }

        // From here on the point is one of the skipped ones.
        if distance > tolerance {
            let alpha = (tolerance / distance).clamp(-1.0, 1.0).asin();
            let (lo, hi) = match wedge {
                None => (theta - alpha, theta + alpha),
                Some((lo, hi)) => (lo.max(theta - alpha), hi.min(theta + alpha)),
            };
            if lo > hi {
                return;
            }
            wedge = Some((lo, hi));
            far.push((px, py));
            farthest_radius = farthest_radius.max(distance);
        }
    }
}

/// The farthest index whose segment from `coords[start]` keeps every point between them within
/// `tolerance` (see the module docs). Returns `start` if it is the last index.
pub fn farthest_feasible_index(coords: &[(f64, f64)], start: usize, tolerance: f64) -> usize {
    let mut farthest = start;
    for_each_feasible_end(coords, start, tolerance, |end| farthest = end);
    farthest
}

#[cfg(test)]
mod tests {
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    use super::*;

    #[test]
    fn finds_the_same_ends_as_checking_every_skipped_point() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        for trial in 0..2000 {
            let n = rng.gen_range(2..120);
            // Arcs, whose points are all on their hull, and clouds, whose points mostly are not.
            let coords: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let noise = (rng.gen_range(-0.05..0.05), rng.gen_range(-0.05..0.05));
                    if trial % 2 == 0 {
                        let angle = f64::from(i) * 0.02;
                        (5.0 * angle.cos() + noise.0, 5.0 * angle.sin() + noise.1)
                    } else {
                        (rng.gen_range(-0.3..2.0), noise.1)
                    }
                })
                .collect();
            let tolerance = rng.gen_range(0.02..1.0);
            let expected: Vec<usize> = (1..coords.len())
                .filter(|&end| {
                    coords[1..end].iter().all(|&p| {
                        point_to_segment_distance_km(p, coords[0], coords[end]) <= tolerance
                    })
                })
                .collect();
            let mut actual = Vec::new();
            for_each_feasible_end(&coords, 0, tolerance, |end| actual.push(end));
            assert_eq!(actual, expected, "trial {trial}, tolerance {tolerance}");
        }
    }

    #[test]
    fn the_next_point_is_reachable_whatever_the_tolerance() {
        let coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
        for tolerance in [-1.0, 0.0, f64::NAN] {
            assert!(farthest_feasible_index(&coords, 0, tolerance) >= 1);
        }
    }
}
