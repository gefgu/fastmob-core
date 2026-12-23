//! Which straight segments from an anchor keep every skipped point within the tolerance: the
//! test shared by Chan-Chin and Imai-Iri.
//!
//! A segment is feasible if each point it skips is within the tolerance of it, in the plane the
//! coordinates are projected to. Walking away from the anchor, each point farther than the
//! tolerance from it allows only a cone of directions that pass close enough to it (the
//! "wedge"). The cones are intersected point by point, until nothing is left. A direction inside
//! the wedge is enough for points no farther from the anchor than the segment is long; farther
//! ones could lie past its end, so their distance to the segment is checked.
//!
//! Doing that for every pair of points is slow wherever the wedge stays open for long, so the
//! bounding boxes of consecutive blocks of points are indexed, and the search:
//!
//! - steps over a block that cannot narrow the wedge;
//! - stops once no remaining point is far enough from the anchor to end a segment;
//! - tests only the ends the caller could choose, and in a test looks only into the blocks that
//!   are not wholly within the tolerance of the segment.

use std::sync::Arc;

use rayon::prelude::*;

use crate::utils::haversine::point_to_segment_distance_km;

/// The smallest [`slack`].
const MARGIN_KM: f64 = 1e-9;

/// Points in the smallest block.
const LEAF: usize = 16;

/// Blocks merged into one of the next size up.
const FAN: usize = 4;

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

/// How clear of a bound a shortcut has to be to decide for a point this far from the anchor
/// without computing what defines feasibility: well above the rounding error of either way.
fn slack(distance: f64) -> f64 {
    MARGIN_KM + 1e-13 * distance
}

fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    (dx * dx + dy * dy).sqrt()
}

/// The bounding box of a block of points.
#[derive(Clone, Copy)]
struct Bounds {
    min: (f64, f64),
    max: (f64, f64),
}

impl Bounds {
    const EMPTY: Self = Self {
        min: (f64::INFINITY, f64::INFINITY),
        max: (f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    fn union(self, other: Self) -> Self {
        Self {
            min: (self.min.0.min(other.min.0), self.min.1.min(other.min.1)),
            max: (self.max.0.max(other.max.0), self.max.1.max(other.max.1)),
        }
    }

    fn corners(self) -> [(f64, f64); 4] {
        [
            self.min,
            (self.min.0, self.max.1),
            (self.max.0, self.min.1),
            self.max,
        ]
    }

    /// No point in the box is computed to be farther than this from `a`.
    fn farthest_distance(self, a: (f64, f64)) -> f64 {
        let dx = (self.min.0 - a.0).abs().max((self.max.0 - a.0).abs());
        let dy = (self.min.1 - a.1).abs().max((self.max.1 - a.1).abs());
        (dx * dx + dy * dy).sqrt()
    }

    /// Some point of the block is at least this far from `a`: each side of its box has one on it.
    fn reached_distance(self, a: (f64, f64)) -> f64 {
        let x = a.0.max(self.min.0).min(self.max.0);
        let y = a.1.max(self.min.1).min(self.max.1);
        distance(a, (self.min.0, y))
            .max(distance(a, (self.max.0, y)))
            .max(distance(a, (x, self.min.1)))
            .max(distance(a, (x, self.max.1)))
    }

    /// Whether the whole box is within `limit` of the ray from `a` along the unit vector `ray`.
    fn near_ray(self, a: (f64, f64), ray: (f64, f64), limit: f64) -> bool {
        // A corner behind the anchor is as far from the ray as from the anchor.
        self.corners().into_iter().all(|corner| {
            let offset = (corner.0 - a.0, corner.1 - a.1);
            alongside(ray, offset, limit) || distance(a, corner) <= limit
        })
    }
}

/// The unit vector along `(dx, dy)`, `d` long, turned by the angle of sine `sin`.
fn turned((dx, dy): (f64, f64), d: f64, sin: f64) -> (f64, f64) {
    let (x, y) = (dx / d, dy / d);
    let cos = ((1.0 - sin) * (1.0 + sin)).sqrt();
    (x * cos - y * sin, x * sin + y * cos)
}

/// Whether the offset `p` is ahead on the ray from the origin along the unit vector `ray` and
/// within `limit` of it.
fn alongside(ray: (f64, f64), p: (f64, f64), limit: f64) -> bool {
    p.0 * ray.0 + p.1 * ray.1 > 0.0 && (ray.0 * p.1 - ray.1 * p.0).abs() <= limit
}

/// Consecutive ends still to be tested, which share the state of the walk that reached them.
#[derive(Clone, Copy)]
struct Run {
    first: usize,
    last: usize,
    /// The directions left open by the points before them.
    wedge: Option<(f64, f64)>,
    /// No skipped point is farther from the anchor than this, so an end at least as far needs no
    /// distance check.
    sure_radius: f64,
}

/// Anchors of a path that one thread follows ahead of the others.
const PIECE_LEN: usize = 1 << 14;

/// The path `0, next(0), next(next(0)), ...` up to `n - 1`. `next(i)` must lie after `i`, at
/// most at `n - 1`, and depend on `i` only; `state` is its scratch space.
///
/// Paths are followed from evenly spaced starts side by side. The true path is then followed
/// until it lands on one of them, which it continues as, as paths through the same point do.
/// Paths that never meet only cost time.
pub(crate) fn follow_path<S>(
    n: usize,
    state: impl Fn() -> S + Sync,
    next: impl Fn(&mut S, usize) -> usize + Sync,
) -> Vec<usize> {
    let last = n.saturating_sub(1);
    // Each piece: the anchors from its start to its end, and the first anchor past it.
    let pieces: Vec<(Vec<usize>, usize)> = (0..last.div_ceil(PIECE_LEN))
        .into_par_iter()
        .map(|piece| {
            let mut scratch = state();
            let end = last.min((piece + 1) * PIECE_LEN);
            let mut anchors = Vec::new();
            let mut at = piece * PIECE_LEN;
            while at < end {
                anchors.push(at);
                at = next(&mut scratch, at);
            }
            (anchors, at)
        })
        .collect();

    let mut scratch = state();
    let mut path = Vec::new();
    let mut at = 0;
    while at < last {
        let (anchors, past) = &pieces[at / PIECE_LEN];
        match anchors.binary_search(&at) {
            Ok(position) => {
                path.extend_from_slice(&anchors[position..]);
                at = *past;
            }
            Err(_) => {
                path.push(at);
                at = next(&mut scratch, at);
            }
        }
    }
    path.push(last);
    path
}

/// The points of one trajectory and a tolerance, indexed to find feasible segments.
pub(crate) struct Corridor<'a> {
    coords: &'a [(f64, f64)],
    tolerance: f64,
    /// `levels[l][i]` bounds the `i`th block of `LEAF * FAN^l` points.
    levels: Arc<Vec<Vec<Bounds>>>,
    /// `rest[i]` bounds every point from the `i`th smallest block on.
    rest: Arc<Vec<Bounds>>,
    /// The ends found by the last walk, kept to reuse the allocation.
    runs: Vec<Run>,
    /// The point that last ruled a segment out; it often rules out the next one too.
    witness: usize,
}

impl<'a> Corridor<'a> {
    pub(crate) fn new(coords: &'a [(f64, f64)], tolerance: f64) -> Self {
        let mut levels: Vec<Vec<Bounds>> = Vec::new();
        let mut rest = Vec::new();
        if coords.len() > LEAF {
            let leaves: Vec<Bounds> = coords
                .chunks(LEAF)
                .map(|block| {
                    block.iter().fold(Bounds::EMPTY, |bounds, &p| {
                        // Such a point constrains no segment, and `min` and `max` would take in
                        // its other coordinate, leaving a side of the box without a point on it.
                        if p.0.is_nan() || p.1.is_nan() {
                            bounds
                        } else {
                            bounds.union(Bounds { min: p, max: p })
                        }
                    })
                })
                .collect();
            rest = leaves.clone();
            for i in (1..rest.len()).rev() {
                rest[i - 1] = rest[i - 1].union(rest[i]);
            }
            levels.push(leaves);
            while let Some(below) = levels.last().filter(|level| level.len() > FAN) {
                let above = below
                    .chunks(FAN)
                    .map(|nodes| nodes.iter().copied().fold(Bounds::EMPTY, Bounds::union))
                    .collect();
                levels.push(above);
            }
        }
        Self {
            coords,
            tolerance,
            levels: Arc::new(levels),
            rest: Arc::new(rest),
            runs: Vec::new(),
            witness: 0,
        }
    }

    /// A corridor over the same index for another thread.
    pub(crate) fn another(&self) -> Self {
        Self {
            coords: self.coords,
            tolerance: self.tolerance,
            levels: Arc::clone(&self.levels),
            rest: Arc::clone(&self.rest),
            runs: Vec::new(),
            witness: 0,
        }
    }

    /// The largest block that starts at `first`, ends by `end` and satisfies `take`, as its
    /// bounds and the index after it. `take` must accept every block within one it accepts.
    fn block_at(
        &self,
        first: usize,
        end: usize,
        mut take: impl FnMut(Bounds) -> bool,
    ) -> Option<(Bounds, usize)> {
        let mut found = None;
        let mut size = LEAF;
        // Smallest first: the larger blocks holding one that is turned down are too.
        for (level, blocks) in self.levels.iter().enumerate() {
            // Block sizes are powers of two, so these shifts and masks divide by them.
            let shift = LEAF.trailing_zeros() + level as u32 * FAN.trailing_zeros();
            debug_assert_eq!(size, 1 << shift);
            let next = (first + size).min(self.coords.len());
            if first & (size - 1) != 0 || next > end {
                break;
            }
            let bounds = blocks[first >> shift];
            if !take(bounds) {
                break;
            }
            found = Some((bounds, next));
            size *= FAN;
        }
        found
    }

    fn push(&mut self, run: Run) {
        match self.runs.last_mut() {
            Some(previous)
                if previous.last + 1 == run.first
                    && previous.wedge == run.wedge
                    && previous.sure_radius == run.sure_radius =>
            {
                previous.last = run.last;
            }
            _ => self.runs.push(run),
        }
    }

    /// Walks from `start` up to `limit`, leaving in `runs` the ends that may be feasible, in
    /// increasing order; with `last_only`, those before an end known to be feasible are dropped.
    /// Returns whether the wedge closed, so that no end past the walk is feasible either.
    fn walk(&mut self, start: usize, limit: usize, last_only: bool) -> bool {
        self.runs.clear();
        let coords = self.coords;
        let a = coords[start];
        let tolerance = self.tolerance;
        let mut wedge: Option<(f64, f64)> = None;
        // Unit vectors along the bounds of the wedge, once there is one. Comparing a point or a
        // block with these, short of `MARGIN_KM`, spares the angles of what cannot narrow it.
        let mut rays = [(0.0, 0.0); 2];
        // The distance from the anchor to the farthest point farther than the tolerance lies
        // between these two; they differ only after stepping over blocks.
        let (mut radius_low, mut radius_high) = (0.0f64, 0.0f64);

        let mut i = start + 1;
        while i <= limit {
            // An end this much nearer than a skipped point cannot pass within reach of it.
            let too_near = radius_low - tolerance - slack(radius_low);
            if self
                .rest
                .get(i / LEAF)
                .is_some_and(|rest| rest.farthest_distance(a) < too_near)
            {
                break;
            }

            let block = self.block_at(i, limit + 1, |bounds| {
                let farthest = bounds.farthest_distance(a);
                farthest <= tolerance
                    || wedge.is_some()
                        && rays
                            .iter()
                            .all(|&ray| bounds.near_ray(a, ray, tolerance - slack(farthest)))
            });
            if let Some((bounds, next)) = block {
                let farthest = bounds.farthest_distance(a);
                if farthest > tolerance {
                    let reached = bounds.reached_distance(a);
                    if reached > tolerance {
                        radius_low = radius_low.max(reached);
                    }
                    radius_high = radius_high.max(farthest);
                }
                if farthest >= too_near {
                    self.push(Run {
                        first: i,
                        last: next - 1,
                        wedge,
                        sure_radius: radius_high,
                    });
                }
                i = next;
                continue;
            }

            let stop = ((i / LEAF + 1) * LEAF).min(limit + 1);
            for (end, &(px, py)) in coords.iter().enumerate().take(stop).skip(i) {
                let dx = px - a.0;
                let dy = py - a.1;
                let distance = (dx * dx + dy * dy).sqrt();
                let too_near = distance < radius_low - tolerance - slack(radius_low);
                let slack = slack(distance);

                // How far inside each bound of the wedge the point lies (negative is outside),
                // and how far ahead of the anchor.
                let inside = wedge.map(|_| {
                    let [lo, hi] = rays;
                    let ahead = lo.0 * dx + lo.1 * dy;
                    (lo.0 * dy - lo.1 * dx, dx * hi.1 - dy * hi.0, ahead)
                });
                // Testing the end settles whether it is in the wedge; only those clearly
                // outside are left out here.
                let outside = inside.is_some_and(|(l, h, _)| l < -slack || h < -slack);
                if !outside && !too_near {
                    // The sides alone would let in a point behind a wedge of no width.
                    let certain = inside
                        .is_none_or(|(l, h, ahead)| l >= slack && h >= slack && ahead > 0.0)
                        && distance >= radius_high
                        && distance.is_finite();
                    if last_only && certain {
                        self.runs.clear();
                    }
                    // An end already known to be feasible is left nothing to test.
                    let (wedge, sure_radius) = if certain {
                        (None, 0.0)
                    } else {
                        (wedge, radius_high)
                    };
                    self.push(Run {
                        first: end,
                        last: end,
                        wedge,
                        sure_radius,
                    });
                }

                // From here on the point is one of the skipped ones.
                if distance > tolerance {
                    radius_low = radius_low.max(distance);
                    radius_high = radius_high.max(distance);
                    if wedge.is_some()
                        && rays
                            .iter()
                            .all(|&r| alongside(r, (dx, dy), tolerance - slack))
                    {
                        continue;
                    }
                    let sin = (tolerance / distance).clamp(-1.0, 1.0);
                    let alpha = sin.asin();
                    let theta = dy.atan2(dx);
                    let (lo, hi) = match wedge {
                        None => {
                            rays = [-sin, sin].map(|s| turned((dx, dy), distance, s));
                            (theta - alpha, theta + alpha)
                        }
                        Some((lo, hi)) => {
                            let theta = normalize_near(theta, (lo + hi) / 2.0);
                            if theta - alpha > lo {
                                rays[0] = turned((dx, dy), distance, -sin);
                            }
                            if theta + alpha < hi {
                                rays[1] = turned((dx, dy), distance, sin);
                            }
                            (lo.max(theta - alpha), hi.min(theta + alpha))
                        }
                    };
                    if lo > hi {
                        return true;
                    }
                    wedge = Some((lo, hi));
                }
            }
            i = stop;
        }
        false
    }

    /// Whether the segment `start`-`end`, for an `end` of `run`, is feasible.
    fn accepts(&mut self, start: usize, end: usize, run: Run) -> bool {
        if run.wedge.is_none() && run.sure_radius <= 0.0 {
            return true;
        }
        let (ax, ay) = self.coords[start];
        let (bx, by) = self.coords[end];
        let dx = bx - ax;
        let dy = by - ay;
        if let Some((lo, hi)) = run.wedge {
            let theta = normalize_near(dy.atan2(dx), (lo + hi) / 2.0);
            if !(lo..=hi).contains(&theta) {
                return false;
            }
        }
        let length = (dx * dx + dy * dy).sqrt();
        length >= run.sure_radius || self.covers(start, end, length)
    }

    /// Whether every point between `start` and `end` farther than the tolerance from `start` is
    /// within it of the segment, which is `length` long and points into their wedge.
    fn covers(&mut self, start: usize, end: usize, length: f64) -> bool {
        let coords = self.coords;
        let (a, b) = (coords[start], coords[end]);
        let tolerance = self.tolerance;
        let fails_clearly = |p: (f64, f64)| {
            distance(a, p) > tolerance
                && point_to_segment_distance_km(p, a, b) > tolerance + MARGIN_KM
        };
        if start < self.witness && self.witness < end && fails_clearly(coords[self.witness]) {
            return false;
        }

        // Whether a point is out of the tolerance by no more than rounding.
        let mut borderline = false;
        let mut i = start + 1;
        while i < end {
            let block = self.block_at(i, end, |bounds| {
                bounds.farthest_distance(a) <= tolerance
                    || bounds
                        .corners()
                        .into_iter()
                        .all(|c| point_to_segment_distance_km(c, a, b) <= tolerance - MARGIN_KM)
            });
            if let Some((_, next)) = block {
                i = next;
                continue;
            }
            let stop = ((i / LEAF + 1) * LEAF).min(end);
            for (k, &p) in coords.iter().enumerate().take(stop).skip(i) {
                let far = distance(a, p) > tolerance;
                let within = point_to_segment_distance_km(p, a, b) <= tolerance;
                if far && !within {
                    if fails_clearly(p) {
                        self.witness = k;
                        return false;
                    }
                    borderline = true;
                }
            }
            i = stop;
        }
        // An end no nearer than any skipped point is within reach of them all by its direction.
        !borderline
            || !coords[start + 1..end]
                .iter()
                .map(|&p| distance(a, p))
                .any(|d| d > tolerance && d > length)
    }

    /// The last feasible end among the runs of the last walk from `start`.
    fn last_accepted(&mut self, start: usize) -> usize {
        let runs = std::mem::take(&mut self.runs);
        let found = runs.iter().rev().find_map(|&run| {
            (run.first..=run.last)
                .rev()
                .find(|&end| self.accepts(start, end, run))
        });
        self.runs = runs;
        // The next point is always feasible.
        found.unwrap_or(start + 1)
    }

    /// The farthest feasible end from `start`, or `start` if it is the last index.
    pub(crate) fn farthest(&mut self, start: usize) -> usize {
        if start + 1 >= self.coords.len() {
            return start;
        }
        self.walk(start, self.coords.len() - 1, true);
        self.last_accepted(start)
    }

    /// The feasible end with the highest positive `score`, the first of them on a tie, among
    /// those up to `limit`, which must be past `start`.
    pub(crate) fn best_end(
        &mut self,
        start: usize,
        limit: usize,
        score: impl Fn(usize) -> usize,
    ) -> usize {
        self.walk(start, limit, false);
        let runs = std::mem::take(&mut self.runs);
        let mut best = (start + 1, 0);
        for &run in &runs {
            for end in run.first..=run.last {
                let score = score(end);
                if score > best.1 && self.accepts(start, end, run) {
                    best = (end, score);
                }
            }
        }
        self.runs = runs;
        best.0
    }
}

/// The farthest index whose segment from `coords[start]` keeps every point between them within
/// `tolerance` (see the module docs). Returns `start` if it is the last index.
pub fn farthest_feasible_index(coords: &[(f64, f64)], start: usize, tolerance: f64) -> usize {
    if start.saturating_add(1) >= coords.len() {
        return start;
    }
    // Only as many points are indexed as the walk turns out to need.
    let mut len = LEAF * FAN;
    loop {
        let stop = start.saturating_add(len).min(coords.len());
        let mut corridor = Corridor::new(&coords[start..stop], tolerance);
        let closed = corridor.walk(0, stop - start - 1, true);
        if closed || stop == coords.len() {
            return start + corridor.last_accepted(0);
        }
        len = len.saturating_mul(FAN);
    }
}

#[cfg(test)]
mod tests {
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    use super::*;

    /// A trajectory of one of several shapes that stress different shortcuts.
    fn trajectory(rng: &mut Xoshiro256PlusPlus, shape: usize, n: usize) -> Vec<(f64, f64)> {
        let places: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (1.02, 0.01), (0.7, 0.9)];
        (0..n)
            .map(|i| {
                let (dx, dy) = (rng.gen_range(-0.05..0.05), rng.gen_range(-0.05..0.05));
                let t = i as f64;
                match shape {
                    // An arc, whose points all stick out.
                    0 => (5.0 * (0.02 * t).cos() + dx, 5.0 * (0.02 * t).sin() + dy),
                    // Back and forth along a line.
                    1 => (rng.gen_range(-0.3..2.0), dy),
                    // A trip followed by a long stay.
                    2 => ((0.03 * t).min(2.0) + dx, dy),
                    // Places visited in turn, with exact repeats.
                    3 => places[rng.gen_range(0..places.len())],
                    // Collinear, closing in from both ends.
                    4 => (
                        0.01 * if i % 2 == 0 { i / 2 } else { n - i / 2 } as f64,
                        0.0,
                    ),
                    // Two small circles far apart.
                    _ => {
                        let angle = 2.4 * t;
                        let centre = if i < n / 2 { 0.0 } else { 100.0 };
                        (centre + 0.5 * angle.cos(), 0.5 * angle.sin())
                    }
                }
            })
            .collect()
    }

    /// The ends from `start` whose segment is within `tolerance` of every point it skips.
    fn brute_force(coords: &[(f64, f64)], start: usize, tolerance: f64) -> Vec<usize> {
        (start + 1..coords.len())
            .filter(|&end| {
                coords[start + 1..end].iter().all(|&p| {
                    point_to_segment_distance_km(p, coords[start], coords[end]) <= tolerance
                })
            })
            .collect()
    }

    fn accepted_ends(corridor: &mut Corridor<'_>, start: usize) -> Vec<usize> {
        corridor.walk(start, corridor.coords.len() - 1, false);
        let runs = corridor.runs.clone();
        let mut ends = Vec::new();
        for run in runs {
            for end in run.first..=run.last {
                if corridor.accepts(start, end, run) {
                    ends.push(end);
                }
            }
        }
        ends
    }

    #[test]
    fn finds_the_same_ends_as_checking_every_skipped_point() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        for trial in 0..900 {
            // Long enough, now and then, to step over blocks of several sizes.
            let n = rng.gen_range(2..if trial % 9 == 0 { 1500 } else { 120 });
            let shape = trial % 6;
            let coords = trajectory(&mut rng, shape, n);
            let tolerance = [0.003, 0.05, 0.3, 1.2][rng.gen_range(0..4)];
            let score: Vec<usize> = (0..n).map(|_| rng.gen_range(1..20)).collect();
            let mut corridor = Corridor::new(&coords, tolerance);
            for start in [0, n / 3, n - 2] {
                let expected = brute_force(&coords, start, tolerance);
                let context = format!("trial {trial}, {n} points, start {start}, {tolerance}");
                assert_eq!(accepted_ends(&mut corridor, start), expected, "{context}");

                let farthest = expected[expected.len() - 1];
                assert_eq!(corridor.farthest(start), farthest, "{context}");
                let public = farthest_feasible_index(&coords, start, tolerance);
                assert_eq!(public, farthest, "{context}");

                let limit = rng.gen_range(start + 1..=farthest);
                let best = expected
                    .iter()
                    .copied()
                    .filter(|&end| end <= limit)
                    .rev()
                    .max_by_key(|&end| score[end]);
                let actual = corridor.best_end(start, limit, |end| score[end]);
                assert_eq!(Some(actual), best, "{context}, limit {limit}");
            }
        }
    }

    #[test]
    fn a_point_behind_a_wedge_of_no_width_is_outside_it() {
        // The cones of the first and fourth points leave only due west, up to rounding.
        let coords = [
            (3.0, 3.0),
            (2.0, 4.0),
            (2.0, 3.0),
            (1.0, 3.0),
            (2.0, 2.0),
            (1e7, 3.0),
        ];
        assert_eq!(farthest_feasible_index(&coords, 0, 1.0), 3);
    }

    #[test]
    fn a_point_that_is_not_a_number_is_passed_over() {
        let mut coords: Vec<(f64, f64)> = (0..100).map(|i| (f64::from(i), 0.0)).collect();
        coords[40] = (f64::NAN, 0.0);
        assert_eq!(farthest_feasible_index(&coords, 0, 0.5), 99);
    }

    #[test]
    fn the_present_coordinate_of_a_half_missing_point_does_not_prune_ends() {
        let mut coords: Vec<(f64, f64)> = (0..200)
            .map(|i| (10.0 + 0.0001 * f64::from(i), 0.0))
            .collect();
        coords[0] = (0.0, 0.0);
        // Nearly a tolerance to each side, these leave a wedge so narrow that the block of the
        // half-missing point is stepped over. Its x would then be taken as the far side of the
        // block, ruling out every end after it.
        coords[1] = (10.0, 0.499);
        coords[2] = (10.0, -0.499);
        coords[100] = (500.0, f64::NAN);
        assert_eq!(farthest_feasible_index(&coords, 0, 0.5), 199);
        assert_eq!(Corridor::new(&coords, 0.5).farthest(0), 199);
    }

    #[test]
    fn a_path_followed_in_pieces_is_the_path_followed_alone() {
        let n = 3 * PIECE_LEN + 123;
        // Steps that depend on the point: paths from different starts meet, or never do.
        let meeting = |i: usize| (i + 1 + (i * 7 + 3) % 11).min(n - 1);
        let apart = |i: usize| (i + 5).min(n - 1);
        let nexts: [&(dyn Fn(usize) -> usize + Sync); 2] = [&meeting, &apart];
        for next in nexts {
            let mut alone = vec![0];
            while *alone.last().unwrap() < n - 1 {
                alone.push(next(*alone.last().unwrap()));
            }
            assert_eq!(follow_path(n, || (), |(), i| next(i)), alone);
        }
        assert_eq!(follow_path(1, || (), |(), i| i + 1), [0]);
    }

    #[test]
    fn the_next_point_is_reachable_whatever_the_tolerance() {
        let coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
        for tolerance in [-1.0, 0.0, f64::NAN] {
            assert!(farthest_feasible_index(&coords, 0, tolerance) >= 1);
        }
    }
}
