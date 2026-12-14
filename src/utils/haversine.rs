pub use super::angle::{angular_difference, bearing_deg};

use geo::{Distance, Haversine, Point};
#[cfg(feature = "numkong")]
use numkong::Haversine as NumKongHaversine;
use rayon::prelude::*;

/// Mean earth radius in kilometres (the IUGG value, 6371.0088 km), matching `geo`'s Haversine
/// radius so every distance in the library (`haversine_km`, the gravity model, planar
/// projections, radius of gyration) agrees. Use this instead of writing the number again.
pub const EARTH_RADIUS_KM: f64 = 6_371.008_8;

const GEO_HAVERSINE_RADIUS_M: f64 = EARTH_RADIUS_KM * 1000.0;
#[cfg(feature = "numkong")]
const NUMKONG_HAVERSINE_RADIUS_M: f64 = 6_335_439.0;
#[cfg(feature = "numkong")]
const NUMKONG_TO_GEO_KM: f64 = GEO_HAVERSINE_RADIUS_M / NUMKONG_HAVERSINE_RADIUS_M / 1000.0;

/// Great-circle distance in kilometers between two coordinates in decimal degrees.
pub fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let p1 = Point::new(lon1, lat1);
    let p2 = Point::new(lon2, lat2);
    Haversine.distance(p1, p2) / 1000.0
}

/// Great-circle distance in meters between two coordinates in radians.
pub fn haversine_meters_rad(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let half_delta_lat = (lat2 - lat1) * 0.5;
    let half_delta_lon = (lon2 - lon1) * 0.5;

    let a = half_delta_lat.sin().powi(2) + lat1.cos() * lat2.cos() * half_delta_lon.sin().powi(2);

    2.0 * GEO_HAVERSINE_RADIUS_M * a.clamp(0.0, 1.0).sqrt().asin()
}

/// Writes the distance in meters for each consecutive pair of coordinates in decimal degrees.
///
/// The coordinate slices must have equal lengths, and `result` must have
/// `lats.len().saturating_sub(1)` entries.
pub fn sequential_haversine_meters(lats: &[f64], lngs: &[f64], result: &mut [f64]) {
    assert_eq!(lats.len(), lngs.len());
    assert_eq!(result.len(), lats.len().saturating_sub(1));
    if result.is_empty() {
        return;
    }

    let mut prev_lat = lats[0].to_radians();
    let mut prev_cos_lat = prev_lat.cos();
    for (i, distance) in result.iter_mut().enumerate() {
        let next_lat = lats[i + 1].to_radians();
        let next_cos_lat = next_lat.cos();
        let half_delta_lat = (next_lat - prev_lat) * 0.5;
        let half_delta_lon = (lngs[i + 1] - lngs[i]).to_radians() * 0.5;
        let a = half_delta_lat.sin().powi(2)
            + prev_cos_lat * next_cos_lat * half_delta_lon.sin().powi(2);

        *distance = 2.0 * GEO_HAVERSINE_RADIUS_M * a.clamp(0.0, 1.0).sqrt().asin();
        prev_lat = next_lat;
        prev_cos_lat = next_cos_lat;
    }
}

/// Elementwise Haversine distance (metres) between two same-length arrays of
/// points, computed in parallel via rayon -- the network sub-module's
/// unrelated-pair batch distance (nearest-candidate re-scoring, snap
/// fallback, road-vs-straight-line comparison), as opposed to
/// [`adjacent_haversine_distances_km`]'s consecutive-pair-within-one-trajectory
/// shape.
pub fn haversine_m_batch(
    lat1: &[f64],
    lng1: &[f64],
    lat2: &[f64],
    lng2: &[f64],
) -> Result<Vec<f64>, String> {
    if lat1.len() != lng1.len() || lat1.len() != lat2.len() || lat1.len() != lng2.len() {
        return Err("lat1, lng1, lat2, and lng2 must have the same length".to_string());
    }
    Ok((0..lat1.len())
        .into_par_iter()
        .map(|i| haversine_km(lat1[i], lng1[i], lat2[i], lng2[i]) * 1000.0)
        .collect())
}

pub fn adjacent_haversine_distances_km(
    latitudes: &[f64],
    longitudes: &[f64],
    start: usize,
    end: usize,
) -> Vec<f64> {
    if end - start < 2 {
        return Vec::new();
    }

    let mut distances = vec![0.0; end - start - 1];
    adjacent_haversine_distances_into_km(latitudes, longitudes, start, end, &mut distances);
    distances
}

pub fn adjacent_haversine_distances_into_km(
    latitudes: &[f64],
    longitudes: &[f64],
    start: usize,
    end: usize,
    distances: &mut [f64],
) {
    if end - start < 2 {
        return;
    }

    #[cfg(feature = "numkong")]
    {
        let latitudes_rad: Vec<f64> = latitudes[start..end]
            .iter()
            .map(|lat| lat.to_radians())
            .collect();
        let longitudes_rad: Vec<f64> = longitudes[start..end]
            .iter()
            .map(|lon| lon.to_radians())
            .collect();

        f64::haversine(
            &latitudes_rad[..latitudes_rad.len() - 1],
            &longitudes_rad[..longitudes_rad.len() - 1],
            &latitudes_rad[1..],
            &longitudes_rad[1..],
            distances,
        )
        .expect("adjacent coordinate slices have matching lengths");

        distances
            .iter_mut()
            .for_each(|distance| *distance *= NUMKONG_TO_GEO_KM);
    }

    // Pure-Rust fallback (no numkong): compute each adjacent distance with the
    // geo-backed single-pair haversine. Results are in the same geo radius as the
    // scaled SIMD path above.
    #[cfg(not(feature = "numkong"))]
    for (idx, distance) in distances.iter_mut().enumerate() {
        *distance = haversine_km(
            latitudes[start + idx],
            longitudes[start + idx],
            latitudes[start + idx + 1],
            longitudes[start + idx + 1],
        );
    }
}

pub fn adjacent_haversine_sum_km(
    latitudes: &[f64],
    longitudes: &[f64],
    start: usize,
    end: usize,
) -> f64 {
    adjacent_haversine_distances_km(latitudes, longitudes, start, end)
        .into_iter()
        .sum()
}

pub fn adjacent_haversine_max_km(
    latitudes: &[f64],
    longitudes: &[f64],
    start: usize,
    end: usize,
) -> f64 {
    adjacent_haversine_distances_km(latitudes, longitudes, start, end)
        .into_iter()
        .fold(0.0f64, f64::max)
}

/// Project a slice of lat/lng points to local equirectangular planar
/// kilometre coordinates around the slice's mean latitude.
///
/// Returns one `(x_km, y_km)` pair per input point, in input order. `x_km`
/// grows eastward and `y_km` grows northward. The projection is only locally
/// accurate (valid for a single user's trajectory extent, not global data),
/// which is why algorithms that need real 2D vector geometry (Douglas-Peucker,
/// MaxDistance, Chan-Chin, Imai-Iri) project per-user slices rather than a
/// whole dataframe at once.
pub fn project_local_planar_km(latitudes: &[f64], longitudes: &[f64]) -> Vec<(f64, f64)> {
    let n = latitudes.len();
    if n == 0 {
        return Vec::new();
    }
    let (mean_lat_rad, cos_mean_lat) = local_planar_km_params(latitudes);
    project_local_planar_km_with_params(latitudes, longitudes, mean_lat_rad, cos_mean_lat)
}

/// Reference-latitude parameters for [`project_local_planar_km_with_params`] /
/// [`unproject_local_planar_km`]: the mean latitude (radians) of a point slice
/// and its cosine, shared by a projection/unprojection round-trip so both
/// directions agree on the same local tangent plane.
pub fn local_planar_km_params(latitudes: &[f64]) -> (f64, f64) {
    let n = latitudes.len();
    if n == 0 {
        return (0.0, 1.0);
    }
    let mean_lat_rad = (latitudes.iter().sum::<f64>() / n as f64).to_radians();
    (mean_lat_rad, mean_lat_rad.cos())
}

/// Same projection as [`project_local_planar_km`], but with the reference
/// latitude supplied explicitly (rather than recomputed from `latitudes`) so
/// callers that need the inverse via [`unproject_local_planar_km`] can reuse
/// identical parameters on both legs of the round-trip.
pub fn project_local_planar_km_with_params(
    latitudes: &[f64],
    longitudes: &[f64],
    mean_lat_rad: f64,
    cos_mean_lat: f64,
) -> Vec<(f64, f64)> {
    debug_assert_eq!(latitudes.len(), longitudes.len());
    let _ = mean_lat_rad;
    latitudes
        .iter()
        .zip(longitudes.iter())
        .map(|(&lat, &lng)| {
            let x = EARTH_RADIUS_KM * lng.to_radians() * cos_mean_lat;
            let y = EARTH_RADIUS_KM * lat.to_radians();
            (x, y)
        })
        .collect()
}

/// Inverse of [`project_local_planar_km_with_params`]: maps local
/// equirectangular planar kilometre `(x_km, y_km)` points back to
/// `(latitude, longitude)` degrees, using the same `mean_lat_rad`/
/// `cos_mean_lat` reference parameters the forward projection used.
pub fn unproject_local_planar_km(
    points: &[(f64, f64)],
    mean_lat_rad: f64,
    cos_mean_lat: f64,
) -> (Vec<f64>, Vec<f64>) {
    let _ = mean_lat_rad;
    let mut lats = Vec::with_capacity(points.len());
    let mut lngs = Vec::with_capacity(points.len());
    for &(x, y) in points {
        lats.push((y / EARTH_RADIUS_KM).to_degrees());
        lngs.push((x / (EARTH_RADIUS_KM * cos_mean_lat)).to_degrees());
    }
    (lats, lngs)
}

/// Shortest planar Euclidean distance from `point` to the segment `a`-`b`.
///
/// All inputs are `(x_km, y_km)` pairs already produced by
/// [`project_local_planar_km`]; the result is in the same km units. When `a`
/// and `b` coincide, this is simply the distance from `point` to `a`.
pub fn point_to_segment_distance_km(point: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (px, py) = point;
    let (ax, ay) = a;
    let (bx, by) = b;

    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;

    let (proj_x, proj_y) = if len_sq == 0.0 {
        (ax, ay)
    } else {
        let t = ((px - ax) * dx + (py - ay) * dy) / len_sq;
        let t_clamped = t.clamp(0.0, 1.0);
        (ax + t_clamped * dx, ay + t_clamped * dy)
    };

    let ddx = px - proj_x;
    let ddy = py - proj_y;
    (ddx * ddx + ddy * ddy).sqrt()
}
