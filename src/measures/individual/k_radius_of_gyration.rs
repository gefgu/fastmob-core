//! k-radius of gyration: the radius of gyration over a user's `k` most visited locations only,
//! each weighted by its visits (Pappalardo et al., 2015).

use crate::utils::timestamp::Timestamp;
use std::cmp::Reverse;

use geo::{Distance, Haversine, Point};
use rayon::prelude::*;

use crate::utils::grouping;
use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_coord_ranges, validate_indexed_coord_ends};

/// A distinct coordinate pair visited by a user.
struct Location {
    lat: f64,
    lng: f64,
    visits: u64,
    /// Time and row of the first visit, which break ties between equally visited locations.
    first_time: f64,
    first_row: usize,
}

/// Radius in km of `((lat, lng), visits)` points around their weighted mean; 0 without visits.
fn weighted_radius_km(locations: &[((f64, f64), u64)]) -> f64 {
    let total_weight: f64 = locations.iter().map(|(_, w)| *w as f64).sum();
    if total_weight == 0.0 {
        return 0.0;
    }

    let (lat_sum, lng_sum) = locations
        .iter()
        .fold((0.0f64, 0.0f64), |(ls, ns), &((lat, lng), w)| {
            (ls + lat * w as f64, ns + lng * w as f64)
        });
    let centre = Point::new(lng_sum / total_weight, lat_sum / total_weight);

    let sum_sq: f64 = locations
        .iter()
        .map(|&((lat, lng), w)| {
            let d = Haversine.distance(Point::new(lng, lat), centre) / 1000.0;
            w as f64 * d * d
        })
        .sum();

    (sum_sq / total_weight).sqrt()
}

/// k-radius of gyration of one user's `rows`.
///
/// Rows with identical coordinates are one location. Locations are ranked by visits, ties going
/// to the one visited first.
fn k_radius_of_rows<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    rows: impl Iterator<Item = usize> + Clone,
    k: usize,
) -> f64 {
    // A visit's location, then its time and row: the smallest of these is the first visit.
    let row_count = rows.size_hint().1.unwrap_or(0);
    let pairs = rows.map(|idx| {
        let key = grouping::coordinate_key(latitudes[idx], longitudes[idx]);
        let time = grouping::total_order_bits(timestamps[idx].to_seconds().to_bits() as i64);
        (key, (time, idx))
    });
    let location = |visits: u64, first_row: usize| Location {
        lat: latitudes[first_row],
        lng: longitudes[first_row],
        visits,
        first_time: timestamps[first_row].to_seconds(),
        first_row,
    };

    let hashed =
        grouping::hashed_groups(pairs.clone(), |first, later| *first = (*first).min(later));
    let mut ranked: Vec<Location> = match hashed {
        Some(groups) => groups
            .into_values()
            .map(|(visits, (_, first_row))| location(visits, first_row))
            .collect(),
        None => {
            let mut visits = Vec::with_capacity(row_count);
            visits.extend(pairs);
            grouping::sort(&mut visits);
            visits
                .chunk_by(|a, b| a.0 == b.0)
                .map(|run| location(run.len() as u64, run[0].1.1))
                .collect()
        }
    };

    // Most visited first, then first visited. Only the top `k` need their order.
    let by_rank = |left: &Location, right: &Location| {
        right
            .visits
            .cmp(&left.visits)
            .then(left.first_time.total_cmp(&right.first_time))
            .then(left.first_row.cmp(&right.first_row))
    };
    if k < ranked.len() {
        ranked.select_nth_unstable_by(k - 1, by_rank);
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(by_rank);
    let top: Vec<_> = ranked
        .iter()
        .map(|location| ((location.lat, location.lng), location.visits))
        .collect();
    weighted_radius_km(&top)
}

fn validate_k(k: usize) -> Result<(), String> {
    if k == 0 {
        return Err("k must be at least 1".to_string());
    }
    Ok(())
}

/// Checks that there is one timestamp per coordinate row.
fn validate_timestamps<T: Timestamp>(timestamps: &[T], rows: usize) -> Result<(), String> {
    if timestamps.len() != rows {
        return Err("timestamps, latitudes, and longitudes must have the same length".to_string());
    }
    Ok(())
}

/// k-radius of gyration in km of one user, given their distinct locations as `(lat, lng)` and
/// the visit count of each. Ties between equal counts are broken arbitrarily.
pub fn k_radius_of_gyration_km(
    coords: Vec<(f64, f64)>,
    visit_counts: Vec<u64>,
    k: usize,
) -> Result<f64, String> {
    validate_k(k)?;
    if coords.len() != visit_counts.len() {
        return Err("coords and visit_counts must have the same length".to_string());
    }

    let mut pairs: Vec<((f64, f64), u64)> = coords.into_iter().zip(visit_counts).collect();
    pairs.sort_unstable_by_key(|pair| Reverse(pair.1));
    Ok(weighted_radius_km(&pairs[..k.min(pairs.len())]))
}

/// k-radius of gyration per user through `indices`. Rows that are null or have a non-finite
/// coordinate or timestamp are skipped.
pub fn k_radius_of_gyration_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    indices: &[usize],
    ends: &[usize],
    k: usize,
    valid_rows: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    validate_k(k)?;
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_timestamps(timestamps, latitudes.len())?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;

    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| {
            let rows = indices[user_range(ends, i)].iter().copied().filter(|&idx| {
                is_valid_point(latitudes, longitudes, valid_rows, idx)
                    && timestamps[idx].is_usable()
            });
            k_radius_of_rows(latitudes, longitudes, timestamps, rows, k)
        })
        .collect())
}

/// k-radius of gyration of each `(start, end)` range. Values must be finite.
pub fn k_radius_of_gyration_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ranges: &[(usize, usize)],
    k: usize,
) -> Result<Vec<f64>, String> {
    validate_k(k)?;
    validate_coord_ranges(latitudes, longitudes, ranges)?;
    validate_timestamps(timestamps, latitudes.len())?;

    Ok(ranges
        .par_iter()
        .map(|&(start, end)| k_radius_of_rows(latitudes, longitudes, timestamps, start..end, k))
        .collect())
}

/// [`k_radius_of_gyration_impl`] for cumulative `ends`.
pub fn k_radius_of_gyration_from_ends_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ends: &[usize],
    k: usize,
) -> Result<Vec<f64>, String> {
    validate_k(k)?;
    validate_coord_ends(latitudes, longitudes, ends)?;
    validate_timestamps(timestamps, latitudes.len())?;

    Ok((0..ends.len())
        .into_par_iter()
        .map(|i| k_radius_of_rows(latitudes, longitudes, timestamps, user_range(ends, i), k))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_of_zero_is_an_error_in_every_entry_point() {
        let x = [1.0, 2.0];
        assert!(k_radius_of_gyration_km(vec![(1.0, 1.0)], vec![1], 0).is_err());
        assert!(k_radius_of_gyration_impl(&x, &x, &x, &[(0, 2)], 0).is_err());
        assert!(k_radius_of_gyration_from_ends_impl(&x, &x, &x, &[2], 0).is_err());
        assert!(k_radius_of_gyration_indexed_impl(&x, &x, &x, &[0, 1], &[2], 0, None).is_err());
        assert!(k_radius_of_gyration_from_ends_impl(&x, &x, &x, &[2], 1).is_ok());
    }
}
