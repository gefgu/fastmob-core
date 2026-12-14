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

/// A timestamp column a segmentation kernel can read: seconds as `f64` (the original representation), or
/// milliseconds as `i64`, which is what the Arrow adapters hold. The `i64` implementation lets the kernels
/// read the column as it is, instead of materialising a seconds copy of every row first.
pub trait Timestamp: Copy + Send + Sync {
    /// `self - earlier`, in seconds.
    fn seconds_since(self, earlier: Self) -> f64;
    /// The timestamp in seconds since the epoch.
    fn to_seconds(self) -> f64;
    /// `false` for a null timestamp: NaN/infinite seconds, or the millisecond null sentinel.
    fn is_usable(self) -> bool;
}

impl Timestamp for f64 {
    fn seconds_since(self, earlier: Self) -> f64 {
        self - earlier
    }
    fn to_seconds(self) -> f64 {
        self
    }
    fn is_usable(self) -> bool {
        self.is_finite()
    }
}

/// Reserved `i64` millisecond value that marks a null timestamp (what the Python layer fills nulls with).
pub const NULL_TIMESTAMP_MS: i64 = i64::MIN;

impl Timestamp for i64 {
    fn seconds_since(self, earlier: Self) -> f64 {
        // The null sentinel behaves like the NaN the seconds path used: every comparison on it is false.
        // `saturating_sub` only matters for absurd inputs; valid millisecond epochs never get near it.
        if self == NULL_TIMESTAMP_MS || earlier == NULL_TIMESTAMP_MS {
            return f64::NAN;
        }
        self.saturating_sub(earlier) as f64 / 1000.0
    }
    fn to_seconds(self) -> f64 {
        if self == NULL_TIMESTAMP_MS {
            return f64::NAN;
        }
        self as f64 / 1000.0
    }
    fn is_usable(self) -> bool {
        self != NULL_TIMESTAMP_MS
    }
}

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
    /// Whether the kernel reads the timestamps (`ValueChange` works from bucket ids alone).
    fn reads_times(self) -> bool {
        match self {
            SegmentMethod::AngleChange
            | SegmentMethod::ObservationGap
            | SegmentMethod::Speed
            | SegmentMethod::Stop => true,
            SegmentMethod::ValueChange => false,
        }
    }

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
/// `len` is the number of rows in the slice. Only `ValueChange` needs it (it reads no columns of its own when
/// there are no bucket ids); for the other methods it must equal `times.len()`.
fn segment_user_slice<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    bucket_ids: Option<&[i64]>,
    len: usize,
    config: &SegmentConfig,
) -> Vec<u32> {
    debug_assert!(!config.method.reads_times() || times.len() == len);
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
            None => vec![0u32; len],
        },
    }
}

fn is_valid_segment_row<T: Timestamp>(
    lats: &[f64],
    lngs: &[f64],
    times: &[T],
    valid_rows: Option<&[bool]>,
    idx: usize,
) -> bool {
    valid_rows.is_none_or(|valid| valid[idx])
        && lats[idx].is_finite()
        && lngs[idx].is_finite()
        && times[idx].is_usable()
}

/// Batched, presorted-contiguous-ranges entry point (one call covers every
/// user). Returns a `segment_id` array the same length as `latitudes`.
pub fn segment_trajectory_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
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
            &timestamps[start..end],
            user_bucket_ids,
            user_len,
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
pub fn segment_trajectory_indexed_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    sorted_indices: &[usize],
    ends: &[usize],
    valid_rows: Option<&[bool]>,
    bucket_ids: Option<&[i64]>,
    config: &SegmentConfig,
) -> Vec<u32> {
    let n = latitudes.len();
    debug_assert_unique_indices(n, sorted_indices);
    debug_assert_eq!(longitudes.len(), n);
    debug_assert_eq!(timestamps.len(), n);
    debug_assert!(valid_rows.is_none_or(|valid| valid.len() == n));
    debug_assert!(bucket_ids.is_none_or(|ids| ids.len() == n));

    let mut global_out = vec![0u32; n];

    let out_addr = global_out.as_mut_ptr() as usize;
    // Only the columns the method reads are copied into the per-user buffers. Validity still looks at
    // every coordinate column, so null/non-finite rows are excluded the same way for every method.
    let gather_coordinates = config.method.reads_coordinates();
    let gather_times = config.method.reads_times();
    (0..ends.len()).into_par_iter().for_each_init(
        || {
            (
                Vec::<bool>::new(),
                Vec::<f64>::new(),
                Vec::<f64>::new(),
                Vec::<T>::new(),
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
            if gather_times {
                time_buf.reserve(user_len);
            }
            if gather_coordinates {
                lat_buf.reserve(user_len);
                lng_buf.reserve(user_len);
            }
            if bucket_ids.is_some() {
                bucket_buf.reserve(user_len);
            }
            let out_ptr = out_addr as *mut u32;

            let mut valid_count = 0usize;
            for &idx in user_indices {
                let is_valid =
                    is_valid_segment_row(latitudes, longitudes, timestamps, valid_rows, idx);
                valid_flags_buf.push(is_valid);
                if is_valid {
                    valid_count += 1;
                    if gather_coordinates {
                        lat_buf.push(latitudes[idx]);
                        lng_buf.push(longitudes[idx]);
                    }
                    if gather_times {
                        time_buf.push(timestamps[idx]);
                    }
                    if let Some(ids) = bucket_ids {
                        bucket_buf.push(ids[idx]);
                    }
                }
            }

            let bucket_slice = bucket_ids.map(|_| bucket_buf.as_slice());
            let valid_ids = segment_user_slice(
                lat_buf,
                lng_buf,
                time_buf,
                bucket_slice,
                valid_count,
                config,
            );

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
    fn indexed_reference<T: Timestamp>(
        lats: &[f64],
        lngs: &[f64],
        times: &[T],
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
            let picked_times: Vec<T> = user
                .iter()
                .zip(&valid)
                .filter(|(_, v)| **v)
                .map(|(&i, _)| times[i])
                .collect();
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
                &picked_times,
                buckets.as_deref(),
                picked_times.len(),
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
            method, 45.0, 0.0, 1800.5, 5.0, 60.0, 120.0, 0.1, 5.0, 60.0, 0.0,
        )
    }

    const METHODS: [SegmentMethod; 5] = [
        SegmentMethod::AngleChange,
        SegmentMethod::ObservationGap,
        SegmentMethod::Speed,
        SegmentMethod::Stop,
        SegmentMethod::ValueChange,
    ];

    struct Data {
        lats: Vec<f64>,
        lngs: Vec<f64>,
        times_ms: Vec<i64>,
        buckets: Vec<i64>,
        sorted: Vec<usize>,
        ends: Vec<usize>,
    }

    impl Data {
        /// The timestamps as the `f64` seconds the kernels used to be given (null sentinel -> NaN).
        fn times_s(&self) -> Vec<f64> {
            self.times_ms
                .iter()
                .map(|&t| {
                    if t == NULL_TIMESTAMP_MS {
                        f64::NAN
                    } else {
                        t as f64 / 1000.0
                    }
                })
                .collect()
        }
    }

    /// Random walks for several users (some empty, some a single point), shuffled inside each user when
    /// `shuffle`, with NaN coordinates and null timestamps sprinkled in when `dirty`.
    /// `whole_seconds` keeps every timestamp a multiple of 1000 ms.
    fn random_data(seed: u64, shuffle: bool, dirty: bool, whole_seconds: bool) -> Data {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let sizes = [0usize, 1, 2, 3, 17, 64, 301, 1500, 0, 5];
        let n: usize = sizes.iter().sum();
        let mut d = Data {
            lats: vec![0.0; n],
            lngs: vec![0.0; n],
            times_ms: vec![0; n],
            buckets: vec![0; n],
            sorted: Vec::with_capacity(n),
            ends: Vec::new(),
        };
        let mut at = 0;
        for &len in &sizes {
            let (mut la, mut lo) = (rng.unit() * 120.0 - 60.0, rng.unit() * 300.0 - 150.0);
            let mut t = 1_700_000_000_000i64;
            let mut b = 0i64;
            let mut rows: Vec<usize> = (at..at + len).collect();
            for &r in &rows {
                la += (rng.unit() - 0.5) * 0.01;
                lo += (rng.unit() - 0.5) * 0.01;
                let step_ms = if rng.next().is_multiple_of(20) {
                    4_000_000
                } else {
                    10_000 + (rng.unit() * 50_000.0) as i64
                };
                t += if whole_seconds {
                    step_ms / 1000 * 1000
                } else {
                    step_ms
                };
                if rng.next().is_multiple_of(9) {
                    b += 1;
                }
                (d.lats[r], d.lngs[r], d.times_ms[r], d.buckets[r]) = (la, lo, t, b);
                if dirty {
                    match rng.next() % 40 {
                        0 => d.lats[r] = f64::NAN,
                        1 => d.lngs[r] = f64::INFINITY,
                        2 => d.times_ms[r] = NULL_TIMESTAMP_MS,
                        _ => {}
                    }
                }
            }
            if shuffle {
                // the indices list a user's rows in time order but not in memory order
                for i in (1..rows.len()).rev() {
                    let j = (rng.next() as usize) % (i + 1);
                    rows.swap(i, j);
                }
            }
            d.sorted.extend(rows);
            at += len;
            d.ends.push(at);
        }
        d
    }

    fn run_indexed<T: Timestamp>(
        d: &Data,
        times: &[T],
        valid: Option<&[bool]>,
        buckets: Option<&[i64]>,
        cfg: &SegmentConfig,
    ) -> Vec<u32> {
        segment_trajectory_indexed_impl(
            &d.lats, &d.lngs, times, &d.sorted, &d.ends, valid, buckets, cfg,
        )
    }

    fn assert_splits(method: SegmentMethod, ids: &[u32], has_buckets: bool) {
        // guard against a vacuous comparison: every method has to split something
        // (ValueChange needs bucket ids to do so)
        if method != SegmentMethod::ValueChange || has_buckets {
            assert!(
                ids.iter().any(|&id| id > 0),
                "{method:?} produced a single segment"
            );
        }
    }

    /// The gather only copies the columns (and valid rows) a method reads; the result must not change.
    #[test]
    fn indexed_gather_matches_the_reference_for_every_method() {
        for seed in 1..=6u64 {
            let d = random_data(seed, true, true, false);
            let times_s = d.times_s();
            let valid: Vec<bool> = (0..d.lats.len()).map(|i| i % 11 != 3).collect();
            for method in METHODS {
                let cfg = config(method);
                for (valid_rows, bucket_ids) in [
                    (None, None),
                    (Some(valid.as_slice()), None),
                    (None, Some(d.buckets.as_slice())),
                    (Some(valid.as_slice()), Some(d.buckets.as_slice())),
                ] {
                    let args = (valid_rows, bucket_ids, &cfg);
                    let want_ms = indexed_reference(
                        &d.lats,
                        &d.lngs,
                        &d.times_ms,
                        &d.sorted,
                        &d.ends,
                        args.0,
                        args.1,
                        args.2,
                    );
                    let got_ms = run_indexed(&d, &d.times_ms, args.0, args.1, args.2);
                    assert_splits(method, &want_ms, bucket_ids.is_some());
                    assert_eq!(got_ms, want_ms, "{method:?} ms seed {seed}");
                    let want_s = indexed_reference(
                        &d.lats, &d.lngs, &times_s, &d.sorted, &d.ends, args.0, args.1, args.2,
                    );
                    let got_s = run_indexed(&d, &times_s, args.0, args.1, args.2);
                    assert_eq!(got_s, want_s, "{method:?} seconds seed {seed}");
                }
            }
        }
    }

    /// Reading the millisecond column directly must give the same ids as converting it to seconds first.
    /// With whole-second timestamps both sides do exact arithmetic, so equality is guaranteed; with
    /// millisecond timestamps the thresholds used here are not ties, so it holds as well.
    #[test]
    fn millisecond_kernels_match_the_seconds_kernels() {
        for (seed, whole_seconds) in [(1u64, true), (2, true), (3, false), (4, false), (5, false)] {
            let d = random_data(seed, true, true, whole_seconds);
            let times_s = d.times_s();
            for method in METHODS {
                let cfg = config(method);
                let buckets = Some(d.buckets.as_slice());
                let ms = run_indexed(&d, &d.times_ms, None, buckets, &cfg);
                let secs = run_indexed(&d, &times_s, None, buckets, &cfg);
                assert_splits(method, &ms, true);
                assert_eq!(
                    ms, secs,
                    "{method:?} seed {seed} whole_seconds={whole_seconds}"
                );
            }
        }
    }

    /// The contiguous entry point and the indexed one agree on clean, grouped input (millisecond column).
    #[test]
    fn contiguous_and_indexed_entry_points_agree() {
        for seed in 1..=4u64 {
            let d = random_data(seed, false, false, false);
            let ranges: Vec<(usize, usize)> = d
                .ends
                .iter()
                .scan(0, |start, &end| {
                    let r = (*start, end);
                    *start = end;
                    Some(r)
                })
                .collect();
            for method in METHODS {
                let cfg = config(method);
                for buckets in [None, Some(d.buckets.as_slice())] {
                    let contiguous = segment_trajectory_impl(
                        &d.lats,
                        &d.lngs,
                        &d.times_ms,
                        &ranges,
                        buckets,
                        &cfg,
                    );
                    let indexed = run_indexed(&d, &d.times_ms, None, buckets, &cfg);
                    assert_eq!(contiguous, indexed, "{method:?} seed {seed}");
                }
            }
        }
    }

    #[test]
    fn observation_gap_ties_are_exact_in_milliseconds() {
        // a gap of exactly 1.234 s does not split; one millisecond more does
        let cfg = SegmentConfig::new(
            SegmentMethod::ObservationGap,
            45.0,
            0.0,
            1.234,
            0.0,
            f64::INFINITY,
            300.0,
            0.2,
            20.0,
            1e12,
            f64::INFINITY,
        );
        // epoch-scale values, where two f64 seconds values cannot always represent a millisecond exactly
        let base = 1_700_000_000_123i64;
        let times = [
            base,
            base + 1234,
            base + 2468,
            base + 3703,
            base + 3703 + 1234,
        ];
        let zeros = [0.0; 5];
        let out = segment_trajectory_impl(&zeros, &zeros, &times, &[(0, 5)], None, &cfg);
        assert_eq!(out, vec![0, 0, 0, 1, 1]);
    }

    #[test]
    fn the_null_sentinel_never_splits_even_on_the_contiguous_path() {
        // like the NaN of the seconds path: comparisons involving it are false, so no spurious split
        let cfg = config(SegmentMethod::ObservationGap);
        let times = [0i64, 1_000, NULL_TIMESTAMP_MS, 2_000, 3_000];
        let zeros = [0.0; 5];
        let out = segment_trajectory_impl(&zeros, &zeros, &times, &[(0, 5)], None, &cfg);
        assert_eq!(out, vec![0; 5]);
    }

    #[test]
    fn rows_with_the_null_timestamp_sentinel_are_skipped_and_carry_the_previous_id() {
        let cfg = config(SegmentMethod::ObservationGap);
        let times = [0i64, 1_000, NULL_TIMESTAMP_MS, 5_000_000, 5_001_000];
        let zeros = [0.0; 5];
        let out = segment_trajectory_indexed_impl(
            &zeros,
            &zeros,
            &times,
            &[0, 1, 2, 3, 4],
            &[5],
            None,
            None,
            &cfg,
        );
        assert_eq!(out, vec![0, 0, 0, 1, 1]);
    }

    #[test]
    fn value_change_output_length_does_not_depend_on_gathered_times() {
        // ValueChange gathers no timestamps; with no bucket ids its output must still have one id per valid row
        let (lats, lngs) = (vec![0.0; 4], vec![0.0; 4]);
        let times = vec![0i64, 1, 2, 3];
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
        let out = segment_trajectory_indexed_impl(
            &lats,
            &lngs,
            &times,
            &[0, 1, 2, 3],
            &[4],
            None,
            Some(&[1, 1, 2, 2]),
            &config(SegmentMethod::ValueChange),
        );
        assert_eq!(out, vec![0, 0, 1, 1]);
    }
}
