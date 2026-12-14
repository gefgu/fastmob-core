//! Named trajectory segmentation algorithms.
//!
//! `fastmob.preprocessing.segment` exposes a `method=` string that resolves
//! to a [`SegmentMethod`] variant carried by [`SegmentConfig`]. Unlike
//! `simplify`/`filter` (which both produce a boolean keep-mask, i.e. a row
//! *subset*), segmentation partitions rows without dropping any of them: the
//! output is a per-row `segment_id` (`u32`) column aligned 1:1 with the
//! input, restarting at `0` per user. This module's dispatch functions mirror
//! `simplify/mod.rs`/`outliers/mod.rs`'s batched contiguous-range / indexed
//! entry-point shape, but return `Vec<u32>` segment ids instead of
//! `Vec<bool>` keep-masks.
//!
//! Six named algorithms ship, all ported from MovingPandas'
//! `trajectory_splitter.py`: `AngleChange`, `ObservationGap`, `Speed`,
//! `Stop`, `ValueChange`, and `Temporal` (the last is not a distinct Rust
//! method — `fastmob/preprocessing/_segment.py::_prepare_temporal` builds an
//! integer bucket-id array from a truncated datetime column and delegates to
//! this module's `ValueChange` method with that array in place of an
//! arbitrary column's values).
//!
//! MoveTK's Monotone/Model-based/Brownian-bridge segmentation strategies are
//! intentionally out of scope: Monotone is a generic criterion-family
//! rather than one algorithm, Model-based needs a
//! real change-point/model-selection framework, and Brownian-bridge is a
//! full probabilistic movement model — each a separate research-grade
//! feature, while MovingPandas' 6 splitters already fully satisfy "a menu of
//! segmentation criteria".

pub mod angle_change;
pub mod observation_gap;
pub mod speed;
pub mod stop;
pub mod value_change;

use std::str::FromStr;

use rayon::prelude::*;

use crate::utils::helpers::{debug_assert_disjoint_ranges, debug_assert_unique_indices};

/// The five shipped named segmentation algorithms (`Temporal` routes through
/// `ValueChange`; see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentMethod {
    AngleChange,
    ObservationGap,
    Speed,
    Stop,
    ValueChange,
}

impl SegmentMethod {
    /// Whether the kernel reads latitude/longitude. The indexed path only copies the columns a
    /// method reads; the match is exhaustive so a new method has to make this choice explicitly.
    fn reads_coordinates(self) -> bool {
        match self {
            SegmentMethod::AngleChange | SegmentMethod::Speed | SegmentMethod::Stop => true,
            SegmentMethod::ObservationGap | SegmentMethod::ValueChange => false,
        }
    }
}

impl FromStr for SegmentMethod {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "angle_change" => Ok(SegmentMethod::AngleChange),
            "observation_gap" => Ok(SegmentMethod::ObservationGap),
            "speed" => Ok(SegmentMethod::Speed),
            "stop" => Ok(SegmentMethod::Stop),
            "value_change" => Ok(SegmentMethod::ValueChange),
            other => Err(format!("unknown segment method: {other:?}")),
        }
    }
}

/// Parameters for every shipped segmentation method. Only the field(s)
/// relevant to `method` are used per call, mirroring `SimplifyConfig`'s /
/// `OutlierConfig`'s flat carry-every-parameter shape.
#[derive(Clone, Copy)]
pub struct SegmentConfig {
    pub method: SegmentMethod,
    /// Minimum bearing change in degrees, used by `AngleChange`.
    pub min_angle_deg: f64,
    /// Minimum incoming speed (km/h) at which a point is considered for
    /// angle-change evaluation, used by `AngleChange`.
    pub angle_min_speed_kmh: f64,
    /// Time-gap threshold in seconds, used by `ObservationGap`.
    pub gap_s: f64,
    /// Minimum "moving" speed in km/h, used by `Speed`.
    pub speed_min_kmh: f64,
    /// Maximum "moving" speed in km/h, used by `Speed`.
    pub speed_max_kmh: f64,
    /// Minimum non-moving run duration in seconds required to bracket a new
    /// segment, used by `Speed`.
    pub duration_s: f64,
    /// Stop radius in km, used by `Stop` (forwarded to
    /// `detect_stops_for_user`).
    pub stop_radius_km: f64,
    /// Minimum stop duration in minutes, used by `Stop`.
    pub stop_minutes_for_a_stop: f64,
    /// Gap threshold in minutes above which data is treated as missing,
    /// used by `Stop`.
    pub stop_no_data_for_minutes: f64,
    /// Minimum speed (km/h) used to trim trailing high-speed points from a
    /// detected stop's end, used by `Stop`. `f64::INFINITY` disables
    /// trimming.
    pub stop_min_speed_kmh: f64,
}

impl SegmentConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        method: SegmentMethod,
        min_angle_deg: f64,
        angle_min_speed_kmh: f64,
        gap_s: f64,
        speed_min_kmh: f64,
        speed_max_kmh: f64,
        duration_s: f64,
        stop_radius_km: f64,
        stop_minutes_for_a_stop: f64,
        stop_no_data_for_minutes: f64,
        stop_min_speed_kmh: f64,
    ) -> Self {
        SegmentConfig {
            method,
            min_angle_deg,
            angle_min_speed_kmh,
            gap_s,
            speed_min_kmh,
            speed_max_kmh,
            duration_s,
            stop_radius_km,
            stop_minutes_for_a_stop,
            stop_no_data_for_minutes,
            stop_min_speed_kmh,
        }
    }
}

/// Run the configured algorithm over a single user's slice and return a
/// `segment_id` array the same length as the slice, restarting at `0`.
///
/// `bucket_ids`, when present, is only consulted by `ValueChange` (and, by
/// extension, `Temporal`, which is handled entirely in Python by building a
/// bucket-id array and dispatching through `ValueChange`); if `ValueChange`
/// is selected without a `bucket_ids` array, every point is assigned to
/// segment `0` rather than panicking.
fn segment_user_slice(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    bucket_ids: Option<&[i64]>,
    config: &SegmentConfig,
) -> Vec<u32> {
    match config.method {
        SegmentMethod::AngleChange => angle_change::angle_change_segment_ids(
            lats,
            lngs,
            times,
            config.min_angle_deg,
            config.angle_min_speed_kmh,
        ),
        SegmentMethod::ObservationGap => {
            observation_gap::observation_gap_segment_ids(times, config.gap_s)
        }
        SegmentMethod::Speed => speed::speed_segment_ids(
            lats,
            lngs,
            times,
            config.speed_min_kmh,
            config.speed_max_kmh,
            config.duration_s,
        ),
        SegmentMethod::Stop => stop::stop_segment_ids(
            lats,
            lngs,
            times,
            config.stop_radius_km,
            config.stop_minutes_for_a_stop,
            config.stop_no_data_for_minutes,
            config.stop_min_speed_kmh,
        ),
        SegmentMethod::ValueChange => match bucket_ids {
            Some(ids) => value_change::value_change_segment_ids(ids),
            None => vec![0u32; times.len()],
        },
    }
}

fn is_valid_segment_row(
    lats: &[f64],
    lngs: &[f64],
    times: &[f64],
    valid_rows: Option<&[bool]>,
    idx: usize,
) -> bool {
    valid_rows.is_none_or(|valid| valid[idx])
        && lats[idx].is_finite()
        && lngs[idx].is_finite()
        && times[idx].is_finite()
}

/// Batched, presorted-contiguous-ranges entry point (one call covers every
/// user). Returns a `segment_id` array the same length as `latitudes`.
pub fn segment_trajectory_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    ranges: &[(usize, usize)],
    bucket_ids: Option<&[i64]>,
    config: &SegmentConfig,
) -> Vec<u32> {
    let n = latitudes.len();
    debug_assert_disjoint_ranges(n, ranges);
    let mut out = vec![0u32; n];

    let out_addr = out.as_mut_ptr() as usize;
    ranges.par_iter().for_each(|&(start, end)| {
        let user_len = end - start;
        // SAFETY: `ranges` are the per-user row ranges, which do not overlap and lie within `n`
        // (see `debug_assert_disjoint_ranges`), so each thread gets a distinct sub-slice.
        let user_out =
            unsafe { std::slice::from_raw_parts_mut((out_addr as *mut u32).add(start), user_len) };
        let user_bucket_ids = bucket_ids.map(|ids| &ids[start..end]);
        user_out.copy_from_slice(&segment_user_slice(
            &latitudes[start..end],
            &longitudes[start..end],
            &timestamps_s[start..end],
            user_bucket_ids,
            config,
        ));
    });

    out
}

/// Batched, indexed entry point (one call covers every user, rows addressed
/// through `sorted_indices`/`ends` rather than contiguous ranges). Handles
/// nulls natively: rows failing `is_valid_segment_row` are excluded from
/// the per-user algorithm input, but — unlike `simplify`/`outliers`'
/// keep-mask outputs — every row still receives a `segment_id` in the
/// output, since segmentation can never drop rows. An invalid row is
/// assigned the most recently computed segment id for its user (carrying
/// forward across the gap), defaulting to `0` if no valid row precedes it.
#[allow(clippy::too_many_arguments)]
pub fn segment_trajectory_indexed_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps_s: &[f64],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    bucket_ids: Option<&[i64]>,
    config: &SegmentConfig,
) -> Vec<u32> {
    let n = latitudes.len();
    debug_assert_unique_indices(n, sorted_indices);
    debug_assert_eq!(longitudes.len(), n);
    debug_assert_eq!(timestamps_s.len(), n);
    debug_assert!(valid_rows.is_none_or(|valid| valid.len() == n));
    debug_assert!(bucket_ids.is_none_or(|ids| ids.len() == n));

    let mut global_out = vec![0u32; n];

    let out_addr = global_out.as_mut_ptr() as usize;
    // Only the columns the method reads are copied into the per-user buffers. Validity still looks at
    // every coordinate column, so null/non-finite rows are excluded the same way for every method.
    let gather_coordinates = config.method.reads_coordinates();
    (0..ends.len()).into_par_iter().for_each_init(
        || {
            (
                Vec::<bool>::new(),
                Vec::<f64>::new(),
                Vec::<f64>::new(),
                Vec::<f64>::new(),
                Vec::<i64>::new(),
            )
        },
        |(valid_flags_buf, lat_buf, lng_buf, time_buf, bucket_buf), i| {
            let start = if i == 0 { 0 } else { ends[i - 1] };
            let end = ends[i];
            if start >= end {
                return;
            }

            let user_indices = &sorted_indices[start..end];
            valid_flags_buf.clear();
            lat_buf.clear();
            lng_buf.clear();
            time_buf.clear();
            bucket_buf.clear();
            // Size the buffers once per user: growing them by doubling inside the push loop costs more
            // than the gather itself on large users.
            let user_len = user_indices.len();
            valid_flags_buf.reserve(user_len);
            time_buf.reserve(user_len);
            if gather_coordinates {
                lat_buf.reserve(user_len);
                lng_buf.reserve(user_len);
            }
            if bucket_ids.is_some() {
                bucket_buf.reserve(user_len);
            }
            let out_ptr = out_addr as *mut u32;

            for &idx in user_indices {
                let is_valid =
                    is_valid_segment_row(latitudes, longitudes, timestamps_s, valid_rows, idx);
                valid_flags_buf.push(is_valid);
                if is_valid {
                    if gather_coordinates {
                        lat_buf.push(latitudes[idx]);
                        lng_buf.push(longitudes[idx]);
                    }
                    time_buf.push(timestamps_s[idx]);
                    if let Some(ids) = bucket_ids {
                        bucket_buf.push(ids[idx]);
                    }
                }
            }

            let bucket_slice = bucket_ids.map(|_| bucket_buf.as_slice());
            let valid_ids = segment_user_slice(lat_buf, lng_buf, time_buf, bucket_slice, config);

            let mut valid_pos = 0usize;
            let mut last_id = 0u32;
            for (&idx, &is_valid) in user_indices.iter().zip(valid_flags_buf.iter()) {
                if is_valid {
                    last_id = valid_ids[valid_pos];
                    valid_pos += 1;
                }
                // SAFETY: the row index comes from `sorted_indices`, which lists each row once (see
                // `debug_assert_unique_indices`) and was bounds-checked when the row was read, so no two threads
                // write to the same slot.
                unsafe {
                    *out_ptr.add(idx) = last_id;
                }
            }
        },
    );

    global_out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The indexed entry point as it was before the gather only copied the columns a method reads:
    /// every column gathered, buffers grown by `push`. Kept as the oracle for the optimised one.
    #[allow(clippy::too_many_arguments)]
    fn indexed_reference(
        lats: &[f64],
        lngs: &[f64],
        times: &[f64],
        sorted_indices: &[usize],
        ends: &[usize],
        valid_rows: Option<&[bool]>,
        bucket_ids: Option<&[i64]>,
        config: &SegmentConfig,
    ) -> Vec<u32> {
        let mut out = vec![0u32; lats.len()];
        let mut start = 0;
        for &end in ends {
            let user = &sorted_indices[start..end];
            start = end;
            let valid: Vec<bool> = user
                .iter()
                .map(|&i| is_valid_segment_row(lats, lngs, times, valid_rows, i))
                .collect();
            let pick = |col: &[f64]| -> Vec<f64> {
                user.iter()
                    .zip(&valid)
                    .filter(|(_, v)| **v)
                    .map(|(&i, _)| col[i])
                    .collect()
            };
            let buckets: Option<Vec<i64>> = bucket_ids.map(|ids| {
                user.iter()
                    .zip(&valid)
                    .filter(|(_, v)| **v)
                    .map(|(&i, _)| ids[i])
                    .collect()
            });
            let ids = segment_user_slice(
                &pick(lats),
                &pick(lngs),
                &pick(times),
                buckets.as_deref(),
                config,
            );
            let (mut pos, mut last) = (0, 0u32);
            for (&i, &v) in user.iter().zip(&valid) {
                if v {
                    last = ids[pos];
                    pos += 1;
                }
                out[i] = last;
            }
        }
        out
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn config(method: SegmentMethod) -> SegmentConfig {
        SegmentConfig::new(
            method, 45.0, 0.0, 1800.0, 5.0, 60.0, 120.0, 0.1, 5.0, 60.0, 0.0,
        )
    }

    /// Random walks for several users (some empty, some a single point), shuffled inside each user,
    /// with NaN coordinates and NaN timestamps sprinkled in, for every method.
    #[test]
    fn indexed_gather_matches_the_reference_for_every_method() {
        for seed in 1..=6u64 {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let sizes = [0usize, 1, 2, 3, 17, 64, 301, 1500, 0, 5];
            let n: usize = sizes.iter().sum();
            let (mut lats, mut lngs, mut times) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let mut buckets = vec![0i64; n];
            let mut sorted: Vec<usize> = Vec::with_capacity(n);
            let mut ends = Vec::new();
            let mut at = 0;
            for &len in &sizes {
                let (mut la, mut lo, mut t) =
                    (rng.unit() * 120.0 - 60.0, rng.unit() * 300.0 - 150.0, 0.0);
                let mut b = 0i64;
                let mut rows: Vec<usize> = (at..at + len).collect();
                for &r in &rows {
                    la += (rng.unit() - 0.5) * 0.01;
                    lo += (rng.unit() - 0.5) * 0.01;
                    t += if rng.next().is_multiple_of(20) {
                        4000.0
                    } else {
                        10.0 + rng.unit() * 50.0
                    };
                    if rng.next().is_multiple_of(9) {
                        b += 1;
                    }
                    (lats[r], lngs[r], times[r], buckets[r]) = (la, lo, t, b);
                    match rng.next() % 40 {
                        0 => lats[r] = f64::NAN,
                        1 => lngs[r] = f64::INFINITY,
                        2 => times[r] = f64::NAN,
                        _ => {}
                    }
                }
                // the indices list a user's rows in time order but not in memory order
                for i in (1..rows.len()).rev() {
                    let j = (rng.next() as usize) % (i + 1);
                    rows.swap(i, j);
                }
                sorted.extend(rows);
                at += len;
                ends.push(at);
            }
            let valid: Vec<bool> = (0..n).map(|i| i % 11 != 3).collect();

            for method in [
                SegmentMethod::AngleChange,
                SegmentMethod::ObservationGap,
                SegmentMethod::Speed,
                SegmentMethod::Stop,
                SegmentMethod::ValueChange,
            ] {
                let cfg = config(method);
                for (valid_rows, bucket_ids) in [
                    (None, None),
                    (Some(valid.as_slice()), None),
                    (None, Some(buckets.as_slice())),
                    (Some(valid.as_slice()), Some(buckets.as_slice())),
                ] {
                    let got = segment_trajectory_indexed_impl(
                        &lats, &lngs, &times, &sorted, &ends, valid_rows, bucket_ids, &cfg,
                    );
                    let want = indexed_reference(
                        &lats, &lngs, &times, &sorted, &ends, valid_rows, bucket_ids, &cfg,
                    );
                    // guard against a vacuous comparison: every method has to split something
                    // (ValueChange needs bucket ids to do so)
                    if method != SegmentMethod::ValueChange || bucket_ids.is_some() {
                        assert!(
                            want.iter().any(|&id| id > 0),
                            "{method:?} produced a single segment"
                        );
                    }
                    assert_eq!(
                        got,
                        want,
                        "{method:?} seed {seed} valid={} buckets={}",
                        valid_rows.is_some(),
                        bucket_ids.is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn value_change_without_bucket_ids_keeps_every_row_in_segment_zero() {
        let (lats, lngs, times) = (vec![0.0; 4], vec![0.0; 4], vec![0.0, 1.0, 2.0, 3.0]);
        let out = segment_trajectory_indexed_impl(
            &lats,
            &lngs,
            &times,
            &[0, 1, 2, 3],
            &[4],
            None,
            None,
            &config(SegmentMethod::ValueChange),
        );
        assert_eq!(out, vec![0, 0, 0, 0]);
    }
}
