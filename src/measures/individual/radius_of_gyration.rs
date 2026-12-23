//! Radius of gyration: the root mean square distance of a user's points from their centre of
//! mass, in km (González et al., 2008).

use rayon::prelude::*;

use crate::utils::haversine::EARTH_RADIUS_KM;
use crate::utils::helpers::{assert_mask_len, is_valid_point, user_range};

/// Radius of gyration of the points at `rows`; 0 if there are none.
///
/// The centre of mass is the plain mean of latitudes and longitudes.
fn rog_of_rows(
    latitudes: &[f64],
    longitudes: &[f64],
    rows: impl ExactSizeIterator<Item = usize> + Clone,
) -> f64 {
    let n = rows.len();
    if n == 0 {
        return 0.0;
    }

    let (lat_sum, lng_sum) = rows.clone().fold((0.0f64, 0.0f64), |(ls, ns), idx| {
        (ls + latitudes[idx], ns + longitudes[idx])
    });
    let centre = Centre::from_sums(lat_sum, lng_sum, n);
    let sum_sq: f64 = rows
        .map(|idx| centre.squared_distance(latitudes[idx], longitudes[idx]))
        .sum();

    (sum_sq / n as f64).sqrt()
}

/// A centre of mass, with its terms of the Haversine computed once.
#[derive(Clone, Copy)]
pub(crate) struct Centre {
    lat_rad: f64,
    lng_rad: f64,
    cos_lat: f64,
}

impl Centre {
    /// The plain mean of `n` latitudes and longitudes in degrees, from their sums.
    pub(crate) fn from_sums(lat_sum: f64, lng_sum: f64, n: usize) -> Self {
        let lat_rad = (lat_sum / n as f64).to_radians();
        Self {
            lat_rad,
            lng_rad: (lng_sum / n as f64).to_radians(),
            cos_lat: lat_rad.cos(),
        }
    }

    /// The squared Haversine distance in km² from the centre to a point in degrees.
    #[inline]
    pub(crate) fn squared_distance(self, latitude: f64, longitude: f64) -> f64 {
        let lat_rad = latitude.to_radians();
        let dlat = lat_rad - self.lat_rad;
        let dlng = longitude.to_radians() - self.lng_rad;
        let a =
            (dlat / 2.0).sin().powi(2) + self.cos_lat * lat_rad.cos() * (dlng / 2.0).sin().powi(2);
        let d = 2.0 * a.sqrt().asin() * EARTH_RADIUS_KM;
        d * d
    }
}

/// Radius of gyration of rows `start..end`; 0 if empty.
pub fn rog_for_presorted_slices(
    latitudes: &[f64],
    longitudes: &[f64],
    start: usize,
    end: usize,
) -> f64 {
    rog_of_rows(latitudes, longitudes, start..end)
}

/// [`rog_for_presorted_slices`] for the rows `indices[start..end]`.
pub fn rog_for_indexed_slice(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    start: usize,
    end: usize,
) -> f64 {
    rog_of_rows(latitudes, longitudes, indices[start..end].iter().copied())
}

/// Radius of gyration per user, and whether the user has any row.
///
/// Coordinates must be finite (see [`crate::utils::helpers::all_finite`]).
///
/// # Panics
///
/// `ends` is not checked: it must be non-decreasing and within the coordinate columns.
pub fn radius_of_gyration_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> (Vec<f64>, Vec<bool>) {
    let results: Vec<f64> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = user_range(ends, i);
            rog_for_presorted_slices(latitudes, longitudes, rows.start, rows.end)
        })
        .collect();
    let validity = (0..ends.len())
        .map(|i| !user_range(ends, i).is_empty())
        .collect();

    (results, validity)
}

/// [`radius_of_gyration_presorted_impl`] through `indices`, skipping invalid points.
///
/// # Panics
///
/// If `valid_rows` does not have one entry per row. `indices` and `ends` are not checked up
/// front: they must be consistent with the columns.
pub fn radius_of_gyration_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
) -> (Vec<f64>, Vec<bool>) {
    assert_mask_len(valid_rows, latitudes.len());
    let mut valid_indices = Vec::new();
    let mut valid_ranges = Vec::with_capacity(ends.len());
    let mut validity = Vec::with_capacity(ends.len());
    for i in 0..ends.len() {
        let valid_start = valid_indices.len();
        // A plain push loop: `extend(valid_points(..))` made this function ~13% slower.
        for &idx in &indices[user_range(ends, i)] {
            if is_valid_point(latitudes, longitudes, valid_rows, idx) {
                valid_indices.push(idx);
            }
        }
        let valid_end = valid_indices.len();
        valid_ranges.push((valid_start, valid_end));
        validity.push(valid_end > valid_start);
    }

    let results: Vec<f64> = valid_ranges
        .par_iter()
        .map(|&(start, end)| {
            rog_for_indexed_slice(latitudes, longitudes, &valid_indices, start, end)
        })
        .collect();

    (results, validity)
}
