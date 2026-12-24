//! Speed filter with optional loop removal, as in scikit-mobility.

use super::keep_mask::{keep_mask_for_indexed, keep_mask_for_ranges};
use crate::constants::SECONDS_PER_HOUR;
use crate::utils::haversine::haversine_km;
use crate::utils::timestamp::Timestamp;

/// Parameters of the filter.
#[derive(Clone, Copy)]
pub struct FilterConfig {
    /// Speed above which a point is dropped.
    pub max_speed_kmh: f64,
    /// Also run loop removal.
    pub include_loops: bool,
    /// Speed above which an excursion counts as a loop.
    pub speed_kmh: f64,
    /// How many points ahead a loop may span.
    pub max_loop: usize,
    /// A point counts as "back" when closer than this fraction of the farthest distance.
    pub ratio_max: f64,
}

impl FilterConfig {
    pub fn new(
        max_speed_kmh: f64,
        include_loops: bool,
        speed_kmh: f64,
        max_loop: usize,
        ratio_max: f64,
    ) -> Self {
        FilterConfig {
            max_speed_kmh,
            include_loops,
            speed_kmh,
            max_loop,
            ratio_max,
        }
    }
}

/// Flags one user's points into `keep`.
///
/// 1. Speed filter: drop a point reached from the last kept point faster than `max_speed_kmh`,
///    or with the same timestamp.
/// 2. If `include_loops`, loop removal: when a trajectory jumps out and comes back within
///    `max_loop` points (to less than `ratio_max` of the farthest distance) faster than
///    `speed_kmh`, drop the farthest point.
fn filter_user_slice_into<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    config: &FilterConfig,
    keep: &mut [bool],
) {
    let n = lats.len();
    debug_assert_eq!(lngs.len(), n);
    debug_assert_eq!(times.len(), n);
    debug_assert_eq!(keep.len(), n);

    // 1. Compare each point with the last one kept.
    keep.fill(true);
    if n == 0 {
        return;
    }

    let mut i = 0usize;
    loop {
        let mut j = i + 1;
        while j < n && !keep[j] {
            j += 1;
        }
        if j >= n {
            break;
        }

        let dt = times[j].to_seconds() - times[i].to_seconds();
        let dist = haversine_km(lats[i], lngs[i], lats[j], lngs[j]);

        let should_remove = if dt == 0.0 {
            true
        } else {
            dist / dt * SECONDS_PER_HOUR > config.max_speed_kmh
        };

        if should_remove {
            keep[j] = false;
        } else {
            i = j;
        }
    }

    if !config.include_loops {
        return;
    }

    // 2. Loop removal, over the points that survived.
    let kept_idx: Vec<usize> = (0..n).filter(|&k| keep[k]).collect();
    let m = kept_idx.len();

    let mut dr_dt: Vec<(f64, f64)> = Vec::with_capacity(config.max_loop);
    let mut drop_original_idx = vec![false; n];

    let mut ci = 0usize;
    while ci + 1 < m {
        let ahead = (config.max_loop).min(m - ci - 1);
        if ahead == 0 {
            ci += 1;
            continue;
        }

        let orig_i = kept_idx[ci];

        dr_dt.clear();
        dr_dt.extend((1..=ahead).map(|j| {
            let orig_j = kept_idx[ci + j];
            let dist = haversine_km(lats[orig_i], lngs[orig_i], lats[orig_j], lngs[orig_j]);
            let dt = times[orig_j].to_seconds() - times[orig_i].to_seconds();
            (dist, dt)
        }));

        // The farthest of the next points...
        let imax = dr_dt
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
            .map(|(idx, _)| idx)
            .unwrap_or(0);

        let max_dist = dr_dt[imax].0;
        let threshold = max_dist * config.ratio_max;

        // ...and the first point after it that has come back.
        let imin = match (imax..dr_dt.len()).find(|&k| dr_dt[k].0 < threshold) {
            Some(k) => k,
            None => {
                ci += 1;
                continue;
            }
        };

        let (total_dr, total_dt) = dr_dt[..imin]
            .iter()
            .fold((0.0, 0.0), |acc, &(d, t)| (acc.0 + d, acc.1 + t));

        if total_dt > 0.0 && total_dr / total_dt * SECONDS_PER_HOUR > config.speed_kmh {
            let to_drop = kept_idx[ci + 1 + imax];
            drop_original_idx[to_drop] = true;
        } else {
            ci += 1;
        }
        ci += 1;
    }

    for (idx, &should_drop) in drop_original_idx.iter().enumerate() {
        if should_drop {
            keep[idx] = false;
        }
    }
}

/// Keep flag of every row, for users given as `(start, end)` row ranges.
///
/// # Panics
///
/// If two ranges overlap, or a range is reversed or lies outside the rows.
pub fn filter_trajectory_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ranges: &[(usize, usize)],
    config: &FilterConfig,
) -> Vec<bool> {
    keep_mask_for_ranges(
        latitudes,
        longitudes,
        timestamps,
        ranges,
        |lats, lngs, times, keep| filter_user_slice_into(lats, lngs, times, config, keep),
    )
}

/// [`filter_trajectory_impl`] for indexed input. Null and non-finite rows are dropped.
///
/// `sorted_indices` should list each row at most once. A row listed for two users gets the flag
/// of whichever thread writes last, so its value is unspecified; debug builds panic instead.
///
/// # Panics
///
/// If an index is not a row of `latitudes`, or `valid_rows` does not have one entry per row.
pub fn filter_trajectory_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    config: &FilterConfig,
) -> Vec<bool> {
    keep_mask_for_indexed(
        latitudes,
        longitudes,
        timestamps,
        sorted_indices,
        ends,
        valid_rows,
        |lats, lngs, times, keep| filter_user_slice_into(lats, lngs, times, config, keep),
    )
}
