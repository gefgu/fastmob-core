//! Home location: the coordinates each user visits most at night, or most overall for users
//! with no night visit (as in scikit-mobility).

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::helpers::{is_valid_point, user_range};
use crate::utils::{validate_coord_ends, validate_coord_ranges, validate_indexed_coord_ends};

/// `(home_lats, home_lngs)`, one entry per user; NaN for users with no usable row.
type HomeResults = (Vec<f64>, Vec<f64>);

struct HomeInputs<'a> {
    latitudes: &'a [f64],
    longitudes: &'a [f64],
    /// Hour of day of each row.
    hours: &'a [f64],
}

/// Hours from `start` through midnight up to, not including, `end`.
struct NightWindow {
    start: f64,
    end: f64,
}

impl NightWindow {
    fn contains(&self, hour: f64) -> bool {
        hour >= self.start || hour < self.end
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
    let mut counts: FxHashMap<(u64, u64), (f64, f64, u64)> = FxHashMap::default();

    for idx in rows {
        if has_night && !night.contains(inputs.hours[idx]) {
            continue;
        }
        let (lat, lng) = (inputs.latitudes[idx], inputs.longitudes[idx]);
        let entry = counts
            .entry((lat.to_bits(), lng.to_bits()))
            .or_insert((lat, lng, 0));
        entry.2 += 1;
    }

    counts
        .into_values()
        .max_by(|left, right| {
            left.2
                .cmp(&right.2)
                .then_with(|| right.0.total_cmp(&left.0))
                .then_with(|| right.1.total_cmp(&left.1))
        })
        .map(|(lat, lng, _)| (lat, lng))
        .unwrap_or((f64::NAN, f64::NAN))
}

/// Home of each `(start, end)` range. Coordinates must be finite.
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
    let night = NightWindow {
        start: start_night,
        end: end_night,
    };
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
    let night = NightWindow {
        start: start_night,
        end: end_night,
    };
    let homes: Vec<(f64, f64)> = (0..ends.len())
        .into_par_iter()
        .map(|i| best_location(&inputs, user_range(ends, i), &night))
        .collect();
    Ok(homes.into_iter().unzip())
}

/// [`home_location_from_ends_impl`] through `indices`, skipping null and non-finite rows.
///
/// # Panics
///
/// `valid_rows`, when given, must cover every coordinate row; its length is not checked.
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
    if hours.len() != latitudes.len() {
        return Err("hours, latitudes, and longitudes must have the same length".to_string());
    }

    let inputs = HomeInputs {
        latitudes,
        longitudes,
        hours,
    };
    let night = NightWindow {
        start: start_night,
        end: end_night,
    };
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
