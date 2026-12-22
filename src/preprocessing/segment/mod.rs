//! Trajectory segmentation: give every row a segment id, restarting at 0 for each user.
//!
//! No row is dropped. The criteria follow MovingPandas' `trajectory_splitter`. A "temporal"
//! split needs no kernel of its own: pass each row's time bucket to `ValueChange`.

pub mod angle_change;
pub mod observation_gap;
pub mod speed;
pub mod stop;
pub mod value_change;

use std::str::FromStr;
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::constants::NULL_SENTINEL;
use crate::utils::helpers::{
    assert_mask_len, debug_assert_unique_indices, is_valid_point, par_for_each_range_mut,
    user_range,
};

/// A timestamp column a kernel can read without converting it first: `f64` seconds or `i64`
/// milliseconds.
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

/// The `i64` value that marks a null timestamp.
pub const NULL_TIMESTAMP_MS: i64 = NULL_SENTINEL;

impl Timestamp for i64 {
    fn seconds_since(self, earlier: Self) -> f64 {
        // A null gives NaN, like a null in the seconds representation: no comparison holds.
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

/// The segmentation criterion; see the module of each for details.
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

    /// Whether the kernel reads latitude and longitude.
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

/// The method and its parameters. Only those the method uses matter.
#[derive(Clone, Copy)]
pub struct SegmentConfig {
    pub method: SegmentMethod,
    /// Minimum bearing change in degrees, used by `AngleChange`.
    pub min_angle_deg: f64,
    /// Slower points are ignored by `AngleChange`.
    pub angle_min_speed_kmh: f64,
    /// Time-gap threshold in seconds, used by `ObservationGap`.
    pub gap_s: f64,
    /// Minimum "moving" speed in km/h, used by `Speed`.
    pub speed_min_kmh: f64,
    /// Maximum "moving" speed in km/h, used by `Speed`.
    pub speed_max_kmh: f64,
    /// Shortest non-moving run that becomes its own segment, used by `Speed`.
    pub duration_s: f64,
    /// Stop radius in km, used by `Stop`.
    pub stop_radius_km: f64,
    /// Minimum stop duration in minutes, used by `Stop`.
    pub stop_minutes_for_a_stop: f64,
    /// Gap in minutes above which data is treated as missing, used by `Stop`.
    pub stop_no_data_for_minutes: f64,
    /// Faster points are trimmed from the end of a stop, used by `Stop`. `f64::INFINITY`
    /// disables this.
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

/// Segment ids of one user's `len` rows.
///
/// A method that reads no column gets an empty slice for it. `ValueChange` without
/// `bucket_ids` puts every row in segment 0.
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
    is_valid_point(lats, lngs, valid_rows, idx) && times[idx].is_usable()
}

/// Segment id of every row, for users given as `(start, end)` row ranges.
///
/// # Panics
///
/// If two ranges overlap, or a range is reversed or lies outside the rows.
pub fn segment_trajectory_impl<T: Timestamp>(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[T],
    ranges: &[(usize, usize)],
    bucket_ids: Option<&[i64]>,
    config: &SegmentConfig,
) -> Vec<u32> {
    let mut out = vec![0u32; latitudes.len()];
    par_for_each_range_mut(&mut out, ranges, |start, end, user_out| {
        user_out.copy_from_slice(&segment_user_slice(
            &latitudes[start..end],
            &longitudes[start..end],
            &timestamps[start..end],
            bucket_ids.map(|ids| &ids[start..end]),
            end - start,
            config,
        ));
    });
    out
}

/// [`segment_trajectory_impl`] for indexed input.
///
/// Null and non-finite rows are hidden from the criterion but still labelled, with the id of the
/// user's previous usable row (0 if there is none).
///
/// `sorted_indices` should list each row at most once. A row listed for two users gets the id of
/// whichever thread writes last, so its value is unspecified; debug builds panic instead.
///
/// # Panics
///
/// If an index is not a row of `latitudes`, or `valid_rows` does not have one entry per row.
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
    assert_mask_len(valid_rows, n);
    debug_assert!(bucket_ids.is_none_or(|ids| ids.len() == n));

    // Atomics let threads write to scattered rows without `unsafe`, even if the caller repeats
    // an index. A relaxed store costs the same as a plain one.
    let global_out: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();

    // Only the columns the method reads are copied; validity still checks all of them.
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
            let range = user_range(ends, i);
            if range.is_empty() {
                return;
            }

            let user_indices = &sorted_indices[range];
            valid_flags_buf.clear();
            lat_buf.clear();
            lng_buf.clear();
            time_buf.clear();
            bucket_buf.clear();
            // Growing the buffers inside the loop costs more than the copying itself.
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
                global_out[idx].store(last_id, Ordering::Relaxed);
            }
        },
    );

    global_out.into_iter().map(AtomicU32::into_inner).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A straightforward version of the indexed entry point, copying every column, to compare
    /// against.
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

    fn segment_indices(rows: &[usize], ends: &[usize], valid: Option<&[bool]>) -> Vec<u32> {
        segment_trajectory_indexed_impl(
            &[0.0; 4],
            &[0.0; 4],
            &[0.0, 1.0, 9000.0, 9001.0],
            rows,
            ends,
            valid,
            None,
            &config(SegmentMethod::ObservationGap),
        )
    }

    /// A row hidden by `valid_rows` is still labelled, so the write needs its own bounds check.
    #[test]
    #[should_panic(expected = "out of bounds")]
    fn an_index_past_the_end_is_not_written() {
        segment_indices(&[1 << 20], &[1], None);
    }

    #[test]
    #[should_panic(expected = "valid_rows and coordinates must have the same length")]
    fn a_mask_longer_than_the_rows_is_rejected() {
        segment_indices(&[0], &[1], Some(&[true; 5]));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "appears more than once")]
    fn debug_builds_reject_a_repeated_index() {
        segment_indices(&[0, 0], &[1, 2], None);
    }

    /// Release builds do not check, so two users write the same row: allowed, and harmless.
    #[test]
    #[cfg(not(debug_assertions))]
    fn a_repeated_index_is_not_undefined_behaviour() {
        let rows: Vec<usize> = (0..4000).map(|i| i % 4).collect();
        let ends: Vec<usize> = (1..=1000).map(|u| u * 4).collect();
        // Every user writes the same ids, split at the long gap.
        assert_eq!(segment_indices(&rows, &ends, None), [0, 0, 1, 1]);
    }

    #[test]
    #[should_panic(expected = "overlaps a previous range")]
    fn overlapping_ranges_are_rejected() {
        segment_trajectory_impl(
            &[0.0; 4],
            &[0.0; 4],
            &[0.0; 4],
            &[(0, 3), (2, 4)],
            None,
            &config(SegmentMethod::ObservationGap),
        );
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
        /// The timestamps as `f64` seconds, null becoming NaN.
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
