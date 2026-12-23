//! Radius of gyration: the root mean square distance of a user's points from their centre of
//! mass, in km (González et al., 2008).

use rayon::prelude::*;

use crate::utils::haversine::EARTH_RADIUS_KM;
use crate::utils::helpers::{assert_mask_len, is_valid_point, user_range, validate_mask};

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

/// Rows whose squared distances are computed before they are added up.
const SQUARES_BLOCK: usize = 1 << 20;
/// Rows of a block that one task computes.
const SQUARES_CHUNK: usize = 1 << 14;

/// [`radius_of_gyration_indexed_impl`] without an index: `codes[row]` is the user of `row`, below
/// `num_groups`, or `None` for a single user (`num_groups` is then 1). Returns one value per
/// code, in code order.
///
/// The rows are read in order, twice. Each user's sums are added in row order, so the results are
/// those of [`radius_of_gyration_indexed_impl`] with each user's indices in row order.
pub fn radius_of_gyration_grouped_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    codes: Option<&[u32]>,
    num_groups: usize,
    valid_rows: Option<&[bool]>,
) -> Result<(Vec<f64>, Vec<bool>), String> {
    let n = latitudes.len();
    if longitudes.len() != n || codes.is_some_and(|codes| codes.len() != n) {
        return Err("latitudes, longitudes and codes must have the same length".to_string());
    }
    validate_mask(valid_rows, n, "coordinates")?;
    let group = |row: usize| codes.map_or(0, |codes| codes[row] as usize);
    if (0..n).any(|row| group(row) >= num_groups) {
        return Err("uid code must be less than num_groups".to_string());
    }
    let valid = |row: usize| is_valid_point(latitudes, longitudes, valid_rows, row);

    // 1. The centre of mass of each user.
    let mut sums = vec![(0.0f64, 0.0f64, 0usize); num_groups];
    for row in (0..n).filter(|&row| valid(row)) {
        let (lat, lng, count) = &mut sums[group(row)];
        *lat += latitudes[row];
        *lng += longitudes[row];
        *count += 1;
    }
    let centres: Vec<Centre> = sums
        .iter()
        .map(|&(lat, lng, count)| Centre::from_sums(lat, lng, count))
        .collect();

    // 2. The squared distances to it: computed in parallel, added up in row order.
    let mut totals = vec![0.0f64; num_groups];
    let mut squares = vec![0.0f64; SQUARES_BLOCK.min(n)];
    for first in (0..n).step_by(SQUARES_BLOCK) {
        let block = &mut squares[..SQUARES_BLOCK.min(n - first)];
        block
            .par_chunks_mut(SQUARES_CHUNK)
            .enumerate()
            .for_each(|(chunk, out)| {
                let from = first + chunk * SQUARES_CHUNK;
                for (row, square) in (from..).zip(out) {
                    *square = if valid(row) {
                        centres[group(row)].squared_distance(latitudes[row], longitudes[row])
                    } else {
                        0.0
                    };
                }
            });
        for (row, &square) in (first..).zip(block.iter()) {
            totals[group(row)] += square;
        }
    }

    Ok(sums
        .iter()
        .zip(totals)
        .map(|(&(_, _, count), total)| {
            if count == 0 {
                (0.0, false)
            } else {
                ((total / count as f64).sqrt(), true)
            }
        })
        .unzip())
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

#[cfg(test)]
mod grouped_tests {
    use super::*;

    #[test]
    fn grouped_equals_indexed_bit_for_bit() {
        // Users interleaved over more than one block, with rows to skip and a user without any.
        let n = SQUARES_BLOCK + 3 * SQUARES_CHUNK + 7;
        let num_groups = 7;
        let codes: Vec<u32> = (0..n).map(|row| (row * row % 11 % 6) as u32).collect();
        let mut latitudes: Vec<f64> = (0..n).map(|row| 40.0 + (row as f64 * 0.11).sin()).collect();
        let longitudes: Vec<f64> = (0..n)
            .map(|row| 116.0 + (row as f64 * 0.07).cos())
            .collect();
        for row in (0..n).step_by(97) {
            latitudes[row] = f64::NAN;
        }
        for (row, latitude) in latitudes.iter_mut().enumerate() {
            if codes[row] == 4 {
                *latitude = f64::INFINITY;
            }
        }
        let mut valid = vec![true; n];
        valid[5] = false;

        let mut indices = Vec::new();
        let mut ends = Vec::new();
        for group in 0..num_groups {
            indices.extend((0..n).filter(|&row| codes[row] == group as u32));
            ends.push(indices.len());
        }
        for mask in [None, Some(valid.as_slice())] {
            let expected =
                radius_of_gyration_indexed_impl(&latitudes, &longitudes, &indices, &ends, mask);
            let actual = radius_of_gyration_grouped_impl(
                &latitudes,
                &longitudes,
                Some(&codes),
                num_groups,
                mask,
            )
            .unwrap();
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&actual.0), bits(&expected.0));
            assert_eq!(actual.1, expected.1);
        }

        // A single user, without codes.
        let single: Vec<usize> = (0..n).collect();
        let expected =
            radius_of_gyration_indexed_impl(&latitudes, &longitudes, &single, &[n], None);
        let actual =
            radius_of_gyration_grouped_impl(&latitudes, &longitudes, None, 1, None).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn grouped_checks_its_input() {
        let run = |lngs: &[f64], codes: &[u32], mask: Option<&[bool]>| {
            radius_of_gyration_grouped_impl(&[1.0], lngs, Some(codes), 1, mask)
        };
        assert!(run(&[1.0], &[0], None).is_ok());
        assert!(run(&[], &[0], None).is_err());
        assert!(run(&[1.0], &[], None).is_err());
        assert!(run(&[1.0], &[1], None).is_err());
        assert!(run(&[1.0], &[0], Some(&[])).is_err());
        assert_eq!(
            radius_of_gyration_grouped_impl(&[], &[], None, 0, None),
            Ok((vec![], vec![]))
        );
    }
}
