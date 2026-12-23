//! Home location: the coordinates each user visits most at night, or most overall for users
//! with no night visit (as in scikit-mobility).

use std::cmp::Reverse;

use rayon::prelude::*;

use crate::utils::grouping;
use crate::utils::helpers::{is_valid_point, user_range, validate_mask};
use crate::utils::{validate_coord_ends, validate_coord_ranges, validate_indexed_coord_ends};

/// `(home_lats, home_lngs)`, one entry per user; NaN for users with no usable row.
type HomeResults = (Vec<f64>, Vec<f64>);

struct HomeInputs<'a> {
    latitudes: &'a [f64],
    longitudes: &'a [f64],
    /// Hour of day of each row.
    hours: &'a [f64],
}

/// Hours from `start` up to, not including, `end`, through midnight if `start` is the larger.
struct NightWindow {
    start: f64,
    end: f64,
}

impl NightWindow {
    fn new(start: f64, end: f64) -> Result<Self, String> {
        if start == end {
            return Err(
                "start_night and end_night must differ, or the night window is empty".to_string(),
            );
        }
        Ok(Self { start, end })
    }

    fn contains(&self, hour: f64) -> bool {
        if self.start < self.end {
            hour >= self.start && hour < self.end
        } else {
            hour >= self.start || hour < self.end
        }
    }
}

/// The most visited coordinates among one user's `rows`, restricted to night rows if there are
/// any. Ties go to the smallest latitude, then longitude.
fn best_location(
    inputs: &HomeInputs<'_>,
    rows: impl Iterator<Item = usize> + Clone,
    night: &NightWindow,
) -> (f64, f64) {
    let has_night = rows.clone().any(|idx| night.contains(inputs.hours[idx]));
    let row_count = rows.size_hint().1.unwrap_or(0);
    let visits = rows
        .filter(|&idx| !has_night || night.contains(inputs.hours[idx]))
        .map(|idx| grouping::coordinate_key(inputs.latitudes[idx], inputs.longitudes[idx]));

    // The most visited location; among equals the lowest latitude, then longitude, which is the
    // lowest key.
    let hashed = grouping::hashed_groups(visits.clone().map(|key| (key, ())), |_, ()| {});
    let best = match hashed {
        Some(groups) => groups
            .into_iter()
            .max_by_key(|&(key, (count, ()))| (count, Reverse(key)))
            .map(|(key, _)| key),
        None => {
            let mut keys = Vec::with_capacity(row_count);
            keys.extend(visits);
            grouping::sort(&mut keys);
            keys.chunk_by(|a, b| a == b)
                .max_by_key(|run| (run.len(), Reverse(run[0])))
                .map(|run| run[0])
        }
    };
    best.map(grouping::key_coordinates)
        .unwrap_or((f64::NAN, f64::NAN))
}

pub fn home_location_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    hours: &[f64],
    ranges: &[(usize, usize)],
    start_night: f64,
    end_night: f64,
) -> Result<HomeResults, String> {
    validate_coord_ranges(latitudes, longitudes, ranges)?;
    if hours.len() != latitudes.len() {
        return Err("hours, latitudes, and longitudes must have the same length".to_string());
    }

    let inputs = HomeInputs {
        latitudes,
        longitudes,
        hours,
    };
    let night = NightWindow::new(start_night, end_night)?;
    let homes: Vec<(f64, f64)> = ranges
        .par_iter()
        .map(|&(start, end)| best_location(&inputs, start..end, &night))
        .collect();
    Ok(homes.into_iter().unzip())
}

/// [`home_location_impl`] for cumulative `ends`.
pub fn home_location_from_ends_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    hours: &[f64],
    ends: &[usize],
    start_night: f64,
    end_night: f64,
) -> Result<HomeResults, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    if hours.len() != latitudes.len() {
        return Err("hours, latitudes, and longitudes must have the same length".to_string());
    }

    let inputs = HomeInputs {
        latitudes,
        longitudes,
        hours,
    };
    let night = NightWindow::new(start_night, end_night)?;
    let homes: Vec<(f64, f64)> = (0..ends.len())
        .into_par_iter()
        .map(|i| best_location(&inputs, user_range(ends, i), &night))
        .collect();
    Ok(homes.into_iter().unzip())
}

/// [`home_location_from_ends_impl`] through `indices`, skipping null and non-finite rows.
pub fn home_location_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    hours: &[f64],
    indices: &[usize],
    ends: &[usize],
    start_night: f64,
    end_night: f64,
    valid_rows: Option<&[bool]>,
) -> Result<HomeResults, String> {
    validate_indexed_coord_ends(latitudes, longitudes, indices, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    if hours.len() != latitudes.len() {
        return Err("hours, latitudes, and longitudes must have the same length".to_string());
    }

    let inputs = HomeInputs {
        latitudes,
        longitudes,
        hours,
    };
    let night = NightWindow::new(start_night, end_night)?;
    let homes: Vec<(f64, f64)> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let valid: Vec<usize> = indices[user_range(ends, i)]
                .iter()
                .copied()
                .filter(|&idx| {
                    is_valid_point(latitudes, longitudes, valid_rows, idx) && hours[idx].is_finite()
                })
                .collect();
            best_location(&inputs, valid.iter().copied(), &night)
        })
        .collect();
    Ok(homes.into_iter().unzip())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The home of a user seen three times at noon at latitude 1 and once at 02:00 at latitude 2,
    /// from each of the three entry points.
    fn homes(start_night: f64, end_night: f64) -> [Result<f64, String>; 3] {
        let lats = [1.0, 1.0, 1.0, 2.0];
        let hours = [12.0, 12.0, 12.0, 2.0];
        let first_lat = |result: Result<HomeResults, String>| result.map(|homes| homes.0[0]);
        [
            first_lat(home_location_impl(
                &lats,
                &lats,
                &hours,
                &[(0, 4)],
                start_night,
                end_night,
            )),
            first_lat(home_location_from_ends_impl(
                &lats,
                &lats,
                &hours,
                &[4],
                start_night,
                end_night,
            )),
            first_lat(home_location_indexed_impl(
                &lats,
                &lats,
                &hours,
                &[0, 1, 2, 3],
                &[4],
                start_night,
                end_night,
                None,
            )),
        ]
    }

    #[test]
    fn a_night_window_wraps_past_midnight_only_if_it_starts_after_it_ends() {
        assert_eq!(homes(22.0, 7.0), [Ok(2.0), Ok(2.0), Ok(2.0)]);
        assert_eq!(homes(1.0, 5.0), [Ok(2.0), Ok(2.0), Ok(2.0)]);
        assert_eq!(homes(12.0, 13.0), [Ok(1.0), Ok(1.0), Ok(1.0)]);
    }

    #[test]
    fn an_empty_night_window_is_an_error() {
        assert!(homes(5.0, 5.0).iter().all(Result::is_err));
    }
}
