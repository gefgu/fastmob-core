//! Projection of points onto straight road segments, and an index of the segments near a point.
//!
//! A segment is `[from_lat, from_lng, to_lat, to_lng]` in degrees. Distances are measured in a flat
//! frame centred on the segment's start, so longitudes are not wrapped at the antimeridian.
//!
//! [`SegmentIndex`] is a packed R-tree over one box per segment, holding every point that
//! [`project_onto_segment`] can place within the search radius.

use std::f64::consts::PI;

const METRES_PER_DEGREE_LNG_AT_EQUATOR: f64 = 111_320.0;
const METRES_PER_DEGREE_LAT: f64 = 110_540.0;
/// Children per node of the tree.
const FANOUT: usize = 16;
/// Slack added to the radius and to the boxes, far above the rounding error of a projection.
const RELATIVE_SLACK: f64 = 1e-9;
const SLACK_M: f64 = 1e-6;
const SLACK_DEGREES: f64 = 1e-9;
/// Past this, rounding errors are no longer small, so the segment's box covers everything.
const LARGEST_DEGREES: f64 = 1000.0;

/// How much a degree of longitude shrinks at the mean latitude of a segment.
fn longitude_scale(segment: &[f64; 4]) -> f64 {
    ((segment[0] + segment[2]) * PI / 360.0).cos()
}

/// Project a point onto a segment.
///
/// Returns `(fraction, distance_m)`: the position of the nearest point of the segment (0 at its
/// start, 1 at its end) and the distance to it in metres. A NaN coordinate gives a NaN distance.
pub fn project_onto_segment(segment: &[f64; 4], lat: f64, lng: f64) -> (f64, f64) {
    let [from_lat, from_lng, to_lat, to_lng] = *segment;
    let scale = longitude_scale(segment);
    let x = (lng - from_lng) * METRES_PER_DEGREE_LNG_AT_EQUATOR * scale;
    let y = (lat - from_lat) * METRES_PER_DEGREE_LAT;
    let dx = (to_lng - from_lng) * METRES_PER_DEGREE_LNG_AT_EQUATOR * scale;
    let dy = (to_lat - from_lat) * METRES_PER_DEGREE_LAT;
    let squared_length = dx * dx + dy * dy;
    let mut fraction = 0.0;
    if squared_length != 0.0 {
        let along = (x * dx + y * dy) / squared_length;
        // Written as comparisons so that NaN gives 0.
        if along > 0.0 {
            fraction = if along < 1.0 { along } else { 1.0 };
        }
    }
    let across_x = x - fraction * dx;
    let across_y = y - fraction * dy;
    (fraction, (across_x * across_x + across_y * across_y).sqrt())
}

/// A latitude and longitude box, edges included.
#[derive(Clone, Copy)]
struct Bounds {
    min_lat: f64,
    max_lat: f64,
    min_lng: f64,
    max_lng: f64,
}

impl Bounds {
    const EVERYWHERE: Self = Self {
        min_lat: f64::NEG_INFINITY,
        max_lat: f64::INFINITY,
        min_lng: f64::NEG_INFINITY,
        max_lng: f64::INFINITY,
    };

    /// Every point within `radius_m` (finite) of `segment`, and a little more.
    fn around(segment: &[f64; 4], radius_m: f64) -> Self {
        let [from_lat, from_lng, to_lat, to_lng] = *segment;
        if segment.iter().any(|value| value.abs() > LARGEST_DEGREES) {
            return Self::EVERYWHERE;
        }
        let radius_m = radius_m.max(0.0) * (1.0 + RELATIVE_SLACK) + SLACK_M;
        let lat_reach = radius_m / METRES_PER_DEGREE_LAT + SLACK_DEGREES;
        let metres_per_degree_lng =
            METRES_PER_DEGREE_LNG_AT_EQUATOR * longitude_scale(segment).abs();
        let lng_reach = radius_m / metres_per_degree_lng + SLACK_DEGREES;
        Self {
            min_lat: from_lat.min(to_lat) - lat_reach,
            max_lat: from_lat.max(to_lat) + lat_reach,
            min_lng: from_lng.min(to_lng) - lng_reach,
            max_lng: from_lng.max(to_lng) + lng_reach,
        }
    }

    fn union(boxes: &[Self]) -> Self {
        // `min` and `max` skip NaN, so a box with a NaN side does not spoil its parent.
        let empty = Self {
            min_lat: f64::INFINITY,
            max_lat: f64::NEG_INFINITY,
            min_lng: f64::INFINITY,
            max_lng: f64::NEG_INFINITY,
        };
        boxes.iter().fold(empty, |all, other| Self {
            min_lat: all.min_lat.min(other.min_lat),
            max_lat: all.max_lat.max(other.max_lat),
            min_lng: all.min_lng.min(other.min_lng),
            max_lng: all.max_lng.max(other.max_lng),
        })
    }

    fn contains(&self, lat: f64, lng: f64) -> bool {
        lat >= self.min_lat && lat <= self.max_lat && lng >= self.min_lng && lng <= self.max_lng
    }
}

/// The segments of a network, arranged for finding those near a point.
pub struct SegmentIndex {
    /// Segment numbers, in the order of the leaf boxes.
    order: Vec<u32>,
    /// The boxes of the segments, then of every [`FANOUT`] of those, up to the root's children.
    levels: Vec<Vec<Bounds>>,
}

impl SegmentIndex {
    /// Index `segments` for searches of up to `radius_m` metres.
    ///
    /// Returns `None` when an index cannot narrow the search: the radius is not finite, or there
    /// are more segments than `u32` can number.
    pub fn new(segments: &[[f64; 4]], radius_m: f64) -> Option<Self> {
        if !radius_m.is_finite() || u32::try_from(segments.len()).is_err() {
            return None;
        }
        // Sort-tile-recursive packing: slices by longitude, each sorted by latitude, so that
        // consecutive segments are close together.
        let middle = |number: u32, first: usize| {
            let segment = &segments[number as usize];
            segment[first] / 2.0 + segment[first + 2] / 2.0
        };
        let mut order: Vec<u32> = (0..segments.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| middle(a, 1).total_cmp(&middle(b, 1)));
        let leaves = segments.len().div_ceil(FANOUT);
        let slice_len = FANOUT * leaves.div_ceil(leaves.isqrt().max(1)).max(1);
        for slice in order.chunks_mut(slice_len) {
            slice.sort_unstable_by(|&a, &b| middle(a, 0).total_cmp(&middle(b, 0)));
        }

        let mut levels = vec![
            order
                .iter()
                .map(|&number| Bounds::around(&segments[number as usize], radius_m))
                .collect::<Vec<_>>(),
        ];
        while let Some(below) = levels.last()
            && below.len() > FANOUT
        {
            let above = below.chunks(FANOUT).map(Bounds::union).collect();
            levels.push(above);
        }
        Some(Self { order, levels })
    }

    /// Fill `found` with the numbers of every segment within the radius of the point, and perhaps
    /// some a little farther, in increasing order.
    pub fn candidates(&self, lat: f64, lng: f64, found: &mut Vec<usize>) {
        found.clear();
        let top = self.levels.len() - 1;
        self.search(top, 0, self.levels[top].len(), (lat, lng), found);
        found.sort_unstable();
    }

    fn search(
        &self,
        level: usize,
        start: usize,
        end: usize,
        point: (f64, f64),
        found: &mut Vec<usize>,
    ) {
        for (position, bounds) in self.levels[level][start..end].iter().enumerate() {
            if !bounds.contains(point.0, point.1) {
                continue;
            }
            let position = start + position;
            if level == 0 {
                found.push(self.order[position] as usize);
            } else {
                let first = position * FANOUT;
                let last = (first + FANOUT).min(self.levels[level - 1].len());
                self.search(level - 1, first, last, point, found);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    /// The segments within `radius_m`, by measuring every one.
    fn exhaustive(segments: &[[f64; 4]], radius_m: f64, lat: f64, lng: f64) -> Vec<usize> {
        (0..segments.len())
            .filter(|&number| project_onto_segment(&segments[number], lat, lng).1 <= radius_m)
            .collect()
    }

    fn indexed(
        index: &SegmentIndex,
        segments: &[[f64; 4]],
        radius_m: f64,
        lat: f64,
        lng: f64,
    ) -> Vec<usize> {
        let mut found = Vec::new();
        index.candidates(lat, lng, &mut found);
        assert!(found.is_sorted());
        found.retain(|&number| project_onto_segment(&segments[number], lat, lng).1 <= radius_m);
        found
    }

    /// Short segments, with a few long ones, scattered around `centre`.
    fn scattered(
        rng: &mut Xoshiro256PlusPlus,
        centre: (f64, f64),
        spread: f64,
        count: usize,
    ) -> Vec<[f64; 4]> {
        (0..count)
            .map(|number| {
                let lat = (centre.0 + rng.gen_range(-spread..spread)).clamp(-90.0, 90.0);
                let lng = centre.1 + rng.gen_range(-spread..spread);
                let lng = if lng > 180.0 {
                    lng - 360.0
                } else if lng < -180.0 {
                    lng + 360.0
                } else {
                    lng
                };
                let length = match number % 97 {
                    0 => spread,
                    1 => 0.0,
                    _ => spread / 40.0,
                };
                [
                    lat,
                    lng,
                    (lat + rng.gen_range(-1.0..=1.0) * length).clamp(-90.0, 90.0),
                    lng + rng.gen_range(-1.0..=1.0) * length,
                ]
            })
            .collect()
    }

    #[test]
    fn index_finds_exactly_what_measuring_every_segment_finds() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let centres = [
            (39.9, 116.4),
            (0.0, 0.0),
            // The antimeridian: segments on both sides, and some crossing it.
            (-17.0, 179.999),
            // High latitudes, where a degree of longitude is short, up to the pole.
            (78.2, 15.6),
            (89.999, -45.0),
            (-89.9999, 100.0),
        ];
        let mut hits = 0;
        for centre in centres {
            for count in [1, 15, 16, 17, 300, 2000] {
                let segments = scattered(&mut rng, centre, 0.02, count);
                for radius_m in [0.0, 5.0, 75.0, 2000.0, 1e7] {
                    let index = SegmentIndex::new(&segments, radius_m).unwrap();
                    for number in 0..60 {
                        // Near a segment, on a segment's end, or far from all of them.
                        let segment = segments[number * 31 % segments.len()];
                        let (lat, lng) = match number % 4 {
                            0 => (segment[0], segment[1]),
                            1 => (
                                segment[2] + rng.gen_range(-1e-3..1e-3),
                                segment[3] + rng.gen_range(-1e-3..1e-3),
                            ),
                            2 => (
                                centre.0 + rng.gen_range(-0.05..0.05),
                                centre.1 + rng.gen_range(-0.05..0.05),
                            ),
                            _ => (-centre.0, -centre.1 / 2.0),
                        };
                        let expected = exhaustive(&segments, radius_m, lat, lng);
                        hits += expected.len();
                        assert_eq!(
                            indexed(&index, &segments, radius_m, lat, lng),
                            expected,
                            "centre {centre:?}, radius {radius_m}, point ({lat}, {lng})"
                        );
                    }
                }
            }
        }
        assert!(hits > 100_000);
    }

    #[test]
    fn points_at_the_edge_of_the_radius_are_found() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        for centre in [(39.9, 116.4), (89.0, 179.9), (-60.0, -180.0)] {
            let segments = scattered(&mut rng, centre, 0.01, 200);
            for number in 0..2000 {
                let segment = segments[number % segments.len()];
                let lat = segment[0] + rng.gen_range(-0.002..0.002);
                let lng = segment[1] + rng.gen_range(-0.002..0.002);
                // The radius is exactly the distance to one of the segments.
                let radius_m = project_onto_segment(&segment, lat, lng).1;
                let index = SegmentIndex::new(&segments, radius_m).unwrap();
                assert_eq!(
                    indexed(&index, &segments, radius_m, lat, lng),
                    exhaustive(&segments, radius_m, lat, lng)
                );
            }
        }
    }

    #[test]
    fn missing_and_impossible_coordinates_match_the_exhaustive_search() {
        let mut segments = scattered(
            &mut Xoshiro256PlusPlus::seed_from_u64(3),
            (10.0, 10.0),
            0.01,
            100,
        );
        segments[3] = [f64::NAN, 10.0, 10.0, 10.0];
        segments[4] = [10.0, f64::NAN, 10.0, 10.0];
        segments[5] = [10.0, 10.0, f64::NAN, 10.0];
        segments[6] = [10.0, 10.0, 10.0, f64::NAN];
        segments[7] = [f64::INFINITY, 10.0, 10.0, 10.0];
        segments[8] = [10.0, 10.0, 10.0, f64::NEG_INFINITY];
        segments[9] = [1e30, 10.0, 1e30, 10.001];
        segments[10] = [10.0, 10.0, 10.0, 1e30];
        let points = [
            (10.0, 10.0),
            (f64::NAN, 10.0),
            (10.0, f64::NAN),
            (f64::INFINITY, 10.0),
            (10.0, f64::NEG_INFINITY),
            (1e30, 10.0005),
            (10.0, 5e29),
        ];
        for radius_m in [-1.0, -0.0, 75.0, 1e300] {
            let index = SegmentIndex::new(&segments, radius_m).unwrap();
            for (lat, lng) in points {
                assert_eq!(
                    indexed(&index, &segments, radius_m, lat, lng),
                    exhaustive(&segments, radius_m, lat, lng),
                    "radius {radius_m}, point ({lat}, {lng})"
                );
            }
        }
    }

    #[test]
    fn no_index_without_a_finite_radius_and_an_empty_one_finds_nothing() {
        assert!(SegmentIndex::new(&[], f64::INFINITY).is_none());
        assert!(SegmentIndex::new(&[], f64::NAN).is_none());
        let index = SegmentIndex::new(&[], 75.0).unwrap();
        let mut found = vec![1];
        index.candidates(0.0, 0.0, &mut found);
        assert!(found.is_empty());
    }

    #[test]
    fn projection_clamps_to_the_ends() {
        let segment = [0.0, 0.0, 0.0, 0.001];
        assert_eq!(project_onto_segment(&segment, 0.0, -0.001).0, 0.0);
        assert_eq!(project_onto_segment(&segment, 0.0, 0.002).0, 1.0);
        let (fraction, distance_m) = project_onto_segment(&segment, 0.001, 0.0005);
        assert_eq!(fraction, 0.5);
        assert!((distance_m - 110.54).abs() < 1e-9);
    }
}
