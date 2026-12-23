//! Orders rows by `(user, timestamp)` and detects data that is already ordered.
//!
//! Sorting (`time_ordered_indices_for_u32_codes`):
//!
//! 1. Pack each row's timestamp and row number into one `u64`, when they fit.
//! 2. Scatter the keys into one contiguous group per user, in parallel.
//! 3. Sort each group and strip the timestamps, leaving row numbers.
//!
//! Ties keep row order. Null timestamps (`i64::MIN`) come first.

use std::sync::atomic::{AtomicU64, Ordering};

use fearless_simd::{Level, Simd, dispatch, prelude::*};
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::sync::OnceLock;

use crate::constants::NULL_SENTINEL;

/// `(start, end)` of each user's group.
pub type IndexRanges = Vec<(u64, u64)>;

/// Row numbers in `(user, time)` order, and each user's range within them.
pub type OrderedIndexRanges = (Vec<u64>, IndexRanges);

/// Groups this long are sorted with a parallel sort, so one dominant user does not leave the
/// other threads idle.
const PARALLEL_GROUP_LEN: usize = 1 << 16;

/// Groups this short, the common case, use insertion sort.
const INSERTION_SORT_LEN: usize = 24;

/// Up to this many groups they are sorted longest first, to even out thread load. Beyond it,
/// ordering the groups costs more than it saves.
const MAX_GROUPS_TO_ORDER_BY_LENGTH: usize = 1 << 13;

/// Memory cap in bytes for the scatter's `chunks * num_groups` counters.
const SCATTER_HISTOGRAM_BUDGET: usize = 64 << 20;

/// Smallest scatter chunk worth a thread.
const MIN_SCATTER_CHUNK: usize = 1 << 14;

/// Unit conversions between second, milli, micro and nanosecond timestamps, coarsest first.
/// See [`TimeKeyPlan`].
const CANDIDATE_DIVISORS: [i64; 4] = [1_000_000_000, 1_000_000, 1_000, 1];

/// Converts to the `(indices, ends)` form.
pub fn split_ordered_index_ranges((indices, ranges): OrderedIndexRanges) -> (Vec<u64>, Vec<u64>) {
    (indices, ranges.into_iter().map(|(_, end)| end).collect())
}

/// `(starts, ends)` of each maximal run of equal values, e.g. each user in a grouped column.
pub fn run_boundaries<T: PartialEq + Sync>(values: &[T]) -> (Vec<u64>, Vec<u64>) {
    let n = values.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let boundaries: Vec<u64> = values
        .par_windows(2)
        .enumerate()
        .filter_map(|(idx, window)| (window[0] != window[1]).then_some((idx + 1) as u64))
        .collect();

    let mut starts = Vec::with_capacity(boundaries.len() + 1);
    starts.push(0);
    starts.extend_from_slice(&boundaries);

    let mut ends = boundaries;
    ends.push(n as u64);
    (starts, ends)
}

/// Detected once because probing the CPU is slow.
pub(crate) static SIMD_LEVEL: OnceLock<Level> = OnceLock::new();

/// Rows per rayon task in [`run_boundaries_i64`].
const SIMD_SCAN_CHUNK: usize = 1 << 16;

/// Pushes every `j` in `lo..hi` (`lo >= 1`) where `values[j - 1] != values[j]`.
///
/// Changes are rare, so whole SIMD blocks are tested and only blocks with one are scanned.
#[inline(always)]
fn chunk_boundaries<S: Simd>(simd: S, values: &[i64], lo: usize, hi: usize, out: &mut Vec<u64>) {
    let lanes = S::i64s::LEN;
    let mut j = lo;
    while j + lanes <= hi {
        let previous = S::i64s::from_slice(simd, &values[j - 1..j - 1 + lanes]);
        let current = S::i64s::from_slice(simd, &values[j..j + lanes]);
        if previous.simd_ne(current).any_true() {
            for k in j..j + lanes {
                if values[k - 1] != values[k] {
                    out.push(k as u64);
                }
            }
        }
        j += lanes;
    }
    for k in j..hi {
        if values[k - 1] != values[k] {
            out.push(k as u64);
        }
    }
}

/// SIMD variant of `run_boundaries` for `i64` columns; same output.
pub fn run_boundaries_i64(values: &[i64]) -> (Vec<u64>, Vec<u64>) {
    let n = values.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let level = *SIMD_LEVEL.get_or_init(Level::new);
    let chunks: Vec<Vec<u64>> = (0..n.div_ceil(SIMD_SCAN_CHUNK))
        .into_par_iter()
        .map(|chunk| {
            // Position 0 is never a boundary: it has no predecessor.
            let lo = (chunk * SIMD_SCAN_CHUNK).max(1);
            let hi = ((chunk + 1) * SIMD_SCAN_CHUNK).min(n);
            let mut boundaries = Vec::new();
            if lo < hi {
                dispatch!(level, simd => chunk_boundaries(simd, values, lo, hi, &mut boundaries));
            }
            boundaries
        })
        .collect();

    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut starts = Vec::with_capacity(total + 1);
    starts.push(0);
    for chunk in &chunks {
        starts.extend_from_slice(chunk);
    }
    let mut ends = starts[1..].to_vec();
    ends.push(n as u64);
    (starts, ends)
}

/// Rows compared at once by [`string_boundaries`].
const STRING_BLOCK: usize = 64;

/// Row `row` of a string column given as `offsets` and `data`.
fn string_at<'a, O: Copy + Into<i64>>(offsets: &[O], data: &'a [u8], row: usize) -> &'a [u8] {
    &data[offsets[row].into() as usize..offsets[row + 1].into() as usize]
}

/// Pushes every row `j` in `lo..hi` (`lo >= 1`) that differs from row `j - 1`.
///
/// Changes are rare, so a block of equally long strings is first compared to itself one row
/// earlier in a single `memcmp`, which the C library vectorizes.
fn string_boundaries<O: Copy + Into<i64>>(
    offsets: &[O],
    data: &[u8],
    lo: usize,
    hi: usize,
    out: &mut Vec<u64>,
) {
    let offset = |row: usize| offsets[row].into() as usize;
    for first in (lo..hi).step_by(STRING_BLOCK) {
        let end = hi.min(first + STRING_BLOCK);
        let width = offset(first) - offset(first - 1);
        let equally_long = (first..end).fold(true, |ok, row| {
            ok & (offset(row + 1) - offset(row) == width)
        });
        if equally_long
            && data[offset(first - 1)..offset(end) - width] == data[offset(first)..offset(end)]
        {
            continue;
        }
        for row in first..end {
            if string_at(offsets, data, row - 1) != string_at(offsets, data, row) {
                out.push(row as u64);
            }
        }
    }
}

/// The rows in `from..to` that start a run, found in parallel.
fn string_run_starts_within<O: Copy + Into<i64> + Sync>(
    offsets: &[O],
    data: &[u8],
    from: usize,
    to: usize,
) -> Vec<u64> {
    let chunks: Vec<Vec<u64>> = (from..to)
        .into_par_iter()
        .step_by(SIMD_SCAN_CHUNK)
        .map(|chunk| {
            let mut starts = Vec::new();
            // Row 0 starts the first run and has no predecessor.
            if chunk == 0 {
                starts.push(0);
            }
            let end = to.min(chunk + SIMD_SCAN_CHUNK);
            string_boundaries(offsets, data, chunk.max(1), end, &mut starts);
            starts
        })
        .collect();
    chunks.concat()
}

fn ends_of_runs(starts: &[u64], n: usize) -> Vec<u64> {
    let mut ends = starts.get(1..).unwrap_or_default().to_vec();
    if n > 0 {
        ends.push(n as u64);
    }
    ends
}

/// [`run_boundaries`] of a string or binary column: row `i` is `data[offsets[i]..offsets[i + 1]]`,
/// so there is one more offset than rows.
///
/// # Panics
///
/// If an offset is past the end of `data` or smaller than the one before it.
pub fn string_run_boundaries<O: Copy + Into<i64> + Sync>(
    offsets: &[O],
    data: &[u8],
) -> (Vec<u64>, Vec<u64>) {
    let n = offsets.len().saturating_sub(1);
    let starts = string_run_starts_within(offsets, data, 0, n);
    let ends = ends_of_runs(&starts, n);
    (starts, ends)
}

/// [`string_run_boundaries`] of a grouped column: `None` if a value starts two runs. Returns at
/// the first repeat, so an ungrouped column costs little.
///
/// # Panics
///
/// As [`string_run_boundaries`].
pub fn grouped_string_run_boundaries<O: Copy + Into<i64> + Sync>(
    offsets: &[O],
    data: &[u8],
) -> Option<(Vec<u64>, Vec<u64>)> {
    let n = offsets.len().saturating_sub(1);
    let mut seen = FxHashSet::default();
    let mut starts: Vec<u64> = Vec::new();
    let (mut from, mut batch) = (0usize, 256usize);
    while from < n {
        let to = n.min(from + batch);
        for start in string_run_starts_within(offsets, data, from, to) {
            if !seen.insert(string_at(offsets, data, start as usize)) {
                return None;
            }
            starts.push(start);
        }
        from = to;
        // Probe a short prefix first, then use larger parallel scans for long runs.
        batch = (batch * 8).min(1 << 22);
    }
    let ends = ends_of_runs(&starts, n);
    Some((starts, ends))
}

/// `true` if the column is grouped: no value starts two runs. `starts` come from
/// [`run_boundaries`].
pub fn runs_are_grouped<T: std::hash::Hash + Eq>(values: &[T], starts: &[u64]) -> bool {
    // Capped because an ungrouped column returns at its first repeat.
    let mut seen =
        FxHashSet::with_capacity_and_hasher(starts.len().min(1 << 16), Default::default());
    starts
        .iter()
        .all(|&start| seen.insert(&values[start as usize]))
}

/// [`run_boundaries`] of a grouped column of user codes.
pub fn presorted_ranges_for_u32_codes(codes: &[u32]) -> (Vec<u64>, Vec<u64>) {
    run_boundaries(codes)
}

/// Below this many rows, timestamp validation stays on one thread.
const VALIDATE_SEQUENTIAL_BELOW: usize = 1 << 15;

/// Smallest validation chunk.
const VALIDATE_MIN_CHUNK: usize = 1 << 13;

/// Validation chunks per thread.
const VALIDATE_CHUNKS_PER_THREAD: usize = 16;

/// Rows of chunk `index`, starting at 1 at the earliest because row 0 has no predecessor.
#[inline]
fn validate_chunk_bounds(n: usize, chunk: usize, index: usize) -> (usize, usize) {
    ((index * chunk).max(1), ((index + 1) * chunk).min(n))
}

/// `true` if the timestamps never decrease, for data with a single user.
pub fn validate_non_decreasing_timestamps(timestamps: &[i64]) -> bool {
    let n = timestamps.len();
    if n < 2 {
        return true;
    }
    if n < VALIDATE_SEQUENTIAL_BELOW {
        return non_decreasing(timestamps, 1, n);
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk = (n / (threads * VALIDATE_CHUNKS_PER_THREAD).max(1)).max(VALIDATE_MIN_CHUNK);
    (0..n.div_ceil(chunk)).into_par_iter().all(|index| {
        let (from, to) = validate_chunk_bounds(n, chunk, index);
        non_decreasing(timestamps, from, to)
    })
}

/// `true` if the timestamps never decrease within a run; `ends` come from [`run_boundaries`]
/// over the user column. Also `false` if `ends` exceeds the column.
pub fn validate_non_decreasing_within_ends(timestamps: &[i64], ends: &[u64]) -> bool {
    let n = timestamps.len();
    if ends.last().is_some_and(|&last| last as usize > n) {
        return false;
    }
    ends.par_iter().enumerate().all(|(position, &end)| {
        let start = if position == 0 {
            0
        } else {
            ends[position - 1] as usize
        };
        let end = end as usize;
        start >= end || non_decreasing(timestamps, start + 1, end)
    })
}

/// Is `timestamps[from - 1..to]` sorted? Branch-free so that it vectorizes.
#[inline]
pub(crate) fn non_decreasing(timestamps: &[i64], from: usize, to: usize) -> bool {
    if from >= to {
        return true;
    }
    let (previous, next) = (&timestamps[from - 1..to - 1], &timestamps[from..to]);
    let mut bad = 0u8;
    for (&a, &b) in previous.iter().zip(next) {
        bad |= (b < a) as u8;
    }
    bad == 0
}

// ---------------------------------------------------------------------------
// Timestamp key planning
// ---------------------------------------------------------------------------

/// Smallest/largest non-null timestamp, and whether any null is present.
#[derive(Clone, Copy, Debug)]
struct TimeRange {
    min: i64,
    max: i64,
    has_null: bool,
}

impl TimeRange {
    fn empty() -> Self {
        Self {
            min: i64::MAX,
            max: i64::MIN,
            has_null: false,
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            has_null: self.has_null || other.has_null,
        }
    }

    fn is_empty(&self) -> bool {
        self.min > self.max
    }
}

/// Range of the non-null timestamps.
///
/// Divisibility is checked separately because integer division would stop this loop from
/// vectorizing.
fn scan_time_range(timestamps: &[i64]) -> TimeRange {
    timestamps
        .par_chunks(1 << 14)
        .map(|chunk| {
            let mut range = TimeRange::empty();
            for &value in chunk {
                let is_null = value == NULL_SENTINEL;
                range.has_null |= is_null;
                // A null is `i64::MIN`: it never wins `max`, and is kept out of `min`.
                let for_min = if is_null { i64::MAX } else { value };
                range.min = range.min.min(for_min);
                range.max = range.max.max(value);
            }
            range
        })
        .reduce(TimeRange::empty, TimeRange::merge)
}

/// Is every non-null timestamp an exact multiple of `divisor`?
fn all_divisible_by(timestamps: &[i64], divisor: i64) -> bool {
    timestamps.par_chunks(1 << 14).all(|chunk| {
        chunk
            .iter()
            .all(|&value| value == NULL_SENTINEL || value % divisor == 0)
    })
}

/// How to pack a timestamp and its row number into one sortable `u64`:
/// `(scaled_offset << idx_bits) | row`.
///
/// Sorting these avoids a random read into the timestamp column on every comparison, and the low
/// bits break ties by row number.
///
/// The offset is divided by the coarsest divisor that is exact for every timestamp, which keeps
/// the order. Columns are often declared in microseconds but hold whole seconds, and only then
/// does a multi-year span fit.
#[derive(Clone, Copy, Debug)]
struct TimeKeyPlan {
    base: i64,
    idx_bits: u32,
    /// 1 if there are nulls, so that offset 0 is theirs and they sort first.
    null_offset: u64,
}

impl TimeKeyPlan {
    #[inline(always)]
    fn pack<const DIVISOR: u64>(&self, timestamp: i64, row: usize) -> u64 {
        let offset = if timestamp == NULL_SENTINEL {
            0
        } else {
            // `base` is the minimum, so the wrapped difference is the true offset.
            timestamp.wrapping_sub(self.base) as u64 / DIVISOR + self.null_offset
        };
        (offset << self.idx_bits) | row as u64
    }
}

/// Bits needed to hold every row index in `0..n`.
fn index_bits(n: usize) -> u32 {
    u64::BITS - (n as u64).saturating_sub(1).leading_zeros()
}

/// The packing plan and divisor, or `None` if the column does not fit in `u64` keys.
fn plan_time_keys(timestamps: &[i64], n: usize) -> Option<(TimeKeyPlan, u64)> {
    let idx_bits = index_bits(n);
    if idx_bits >= u64::BITS {
        return None;
    }
    // A single row needs no index bits, and shifting by 64 would overflow.
    let offset_limit = 1u64.checked_shl(u64::BITS - idx_bits).unwrap_or(u64::MAX);

    let range = scan_time_range(timestamps);
    if range.is_empty() {
        // Every row is null: offsets all collapse to 0, only the index matters.
        return Some((
            TimeKeyPlan {
                base: 0,
                idx_bits,
                null_offset: 0,
            },
            1,
        ));
    }
    let null_offset = u64::from(range.has_null);
    let span = (range.max as i128 - range.min as i128) as u64;

    for &divisor in &CANDIDATE_DIVISORS {
        if (span / divisor as u64) + null_offset >= offset_limit {
            continue;
        }
        if divisor == 1 || all_divisible_by(timestamps, divisor) {
            return Some((
                TimeKeyPlan {
                    base: range.min,
                    idx_bits,
                    null_offset,
                },
                divisor as u64,
            ));
        }
    }
    None
}

/// Dispatch on the divisor so the division inside the packing loop is by a
/// compile-time constant (a multiply-high), not a runtime `idiv`.
macro_rules! with_divisor {
    ($divisor:expr, |$name:ident| $body:expr) => {
        match $divisor {
            1_000_000_000 => {
                const $name: u64 = 1_000_000_000;
                $body
            }
            1_000_000 => {
                const $name: u64 = 1_000_000;
                $body
            }
            1_000 => {
                const $name: u64 = 1_000;
                $body
            }
            _ => {
                const $name: u64 = 1;
                $body
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Grouping and the parallel scatter
// ---------------------------------------------------------------------------

/// Whether a `u64` buffer can be reused as an `AtomicU64` one. Not on 32-bit x86, where `u64`
/// is 4-byte aligned and `AtomicU64` 8-byte aligned.
const SAME_U64_LAYOUT: bool = align_of::<u64>() == align_of::<AtomicU64>();

/// A zeroed buffer that threads can write to at data-dependent positions without raw pointers.
/// Each slot is written once, so `Relaxed` stores (plain stores) are enough.
fn zeroed_atomic_u64(len: usize) -> Vec<AtomicU64> {
    if !SAME_U64_LAYOUT {
        return (0..len).map(|_| AtomicU64::new(0)).collect();
    }
    let zeros = vec![0u64; len];
    let (pointer, length, capacity) = {
        let mut zeros = std::mem::ManuallyDrop::new(zeros);
        (zeros.as_mut_ptr(), zeros.len(), zeros.capacity())
    };
    // SAFETY: `AtomicU64` has the same size as `u64` and, checked above, the same alignment, so
    // the allocation is valid to use and free with the new element type.
    unsafe { Vec::from_raw_parts(pointer.cast::<AtomicU64>(), length, capacity) }
}

/// Turns the atomics back into plain integers.
fn atomics_into_u64(values: Vec<AtomicU64>) -> Vec<u64> {
    if !SAME_U64_LAYOUT {
        return values.into_iter().map(AtomicU64::into_inner).collect();
    }
    let (pointer, length, capacity) = {
        let mut values = std::mem::ManuallyDrop::new(values);
        (values.as_mut_ptr(), values.len(), values.capacity())
    };
    // SAFETY: the inverse of `zeroed_atomic_u64`, and the writing threads have been joined.
    unsafe { Vec::from_raw_parts(pointer.cast::<u64>(), length, capacity) }
}

/// Rows per scatter chunk: at most one chunk per thread, fewer with many groups, because the
/// counters cost `chunks * num_groups`.
fn scatter_chunk_len(n: usize, num_groups: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let by_budget = (SCATTER_HISTOGRAM_BUDGET / (num_groups.max(1) * size_of::<u32>())).max(1);
    let by_bookkeeping = (n / num_groups.max(1)).max(1);
    let chunks = threads.min(by_budget).min(by_bookkeeping).max(1);
    n.div_ceil(chunks).max(MIN_SCATTER_CHUNK)
}

/// Writes `value_at(row)` for every row into its group's block, keeping row order in a group.
///
/// 1. Count each chunk's rows per group.
/// 2. Prefix-sum the counts, giving every `(chunk, group)` pair its own range of slots.
/// 3. Write the chunks in parallel; no two write the same slot.
///
/// Returns the values and the ranges of the non-empty groups.
fn scatter_by_group<F>(
    codes: &[u32],
    num_groups: usize,
    value_at: F,
) -> Result<(Vec<u64>, IndexRanges), String>
where
    F: Fn(usize) -> u64 + Sync,
{
    let n = codes.len();

    // Checked up front so that a bad code is an error, not a panic in a worker thread.
    if let Some(&highest) = codes.par_iter().max()
        && highest as usize >= num_groups
    {
        return Err("uid code must be less than num_groups".to_string());
    }

    let chunk_len = scatter_chunk_len(n, num_groups);
    let mut histograms: Vec<Vec<u32>> = codes
        .par_chunks(chunk_len)
        .map(|chunk| {
            let mut counts = vec![0u32; num_groups];
            for &code in chunk {
                counts[code as usize] += 1;
            }
            counts
        })
        .collect();

    // Each chunk's offset within its group. Chunk-outer order keeps memory access sequential.
    let mut running = vec![0u32; num_groups];
    for counts in histograms.iter_mut() {
        for (group, count) in counts.iter_mut().enumerate() {
            let offset = running[group];
            running[group] = offset + *count;
            *count = offset;
        }
    }

    let mut ranges = Vec::with_capacity(num_groups);
    let mut starts = vec![0u32; num_groups];
    let mut current = 0u32;
    for (group, &total) in running.iter().enumerate() {
        starts[group] = current;
        if total != 0 {
            ranges.push((current as u64, (current + total) as u64));
            current += total;
        }
    }
    for counts in histograms.iter_mut() {
        for (group, cursor) in counts.iter_mut().enumerate() {
            *cursor += starts[group];
        }
    }

    let slots = zeroed_atomic_u64(n);
    codes
        .par_chunks(chunk_len)
        .zip(histograms.par_iter_mut())
        .enumerate()
        .for_each(|(chunk_index, (chunk, cursors))| {
            let base = chunk_index * chunk_len;
            for (offset, &code) in chunk.iter().enumerate() {
                let row = base + offset;
                let cursor = &mut cursors[code as usize];
                slots[*cursor as usize].store(value_at(row), Ordering::Relaxed);
                *cursor += 1;
            }
        });

    Ok((atomics_into_u64(slots), ranges))
}

// ---------------------------------------------------------------------------
// Per-group sorting
// ---------------------------------------------------------------------------

/// Splits `buf` into one mutable slice per range; `ranges` must be ascending and disjoint.
fn split_groups<'a>(buf: &'a mut [u64], ranges: &[(u64, u64)]) -> Vec<&'a mut [u64]> {
    let mut groups = Vec::with_capacity(ranges.len());
    let mut rest = buf;
    let mut consumed = 0u64;
    for &(start, end) in ranges {
        let tail = std::mem::take(&mut rest);
        let (_, tail) = tail.split_at_mut((start - consumed) as usize);
        let (group, tail) = tail.split_at_mut((end - start) as usize);
        groups.push(group);
        rest = tail;
        consumed = end;
    }
    groups
}

/// Sorts one group of packed keys. `_solo` matches [`sort_group_indirect`]'s signature.
fn sort_group_packed(group: &mut [u64], _solo: bool) {
    // Trajectory data often arrives in time order already.
    if group.len() <= 1 || group.is_sorted() {
        return;
    }
    if group.len() <= INSERTION_SORT_LEN {
        for position in 1..group.len() {
            let value = group[position];
            let mut hole = position;
            while hole > 0 && group[hole - 1] > value {
                group[hole] = group[hole - 1];
                hole -= 1;
            }
            group[hole] = value;
        }
    } else if group.len() >= PARALLEL_GROUP_LEN {
        group.par_sort_unstable();
    } else {
        group.sort_unstable();
    }
}

/// Sorts one group of row numbers by looking up their timestamps, for columns that cannot be
/// packed.
///
/// `solo` means this group is the whole column. A large group then uses the stable parallel
/// sort, which measured faster for random lookups; with several large groups its scratch buffers
/// cost too much and the unstable one wins.
fn sort_group_indirect(group: &mut [u64], timestamps: &[i64], solo: bool) {
    let compare = |&left: &u64, &right: &u64| {
        timestamps[left as usize]
            .cmp(&timestamps[right as usize])
            .then(left.cmp(&right))
    };
    if group.len() <= 1 {
        return;
    }
    if group.len() < PARALLEL_GROUP_LEN {
        group.sort_unstable_by(compare);
    } else if solo {
        group.par_sort_by(compare);
    } else {
        group.par_sort_unstable_by(compare);
    }
}

/// Sorts every group in parallel with `sort_one(group, solo)`.
fn sort_all_groups<F>(buf: &mut [u64], ranges: &[(u64, u64)], sort_one: F)
where
    F: Fn(&mut [u64], bool) + Sync + Send,
{
    let mut groups = split_groups(buf, ranges);
    let solo = groups.len() == 1;
    if groups.len() <= MAX_GROUPS_TO_ORDER_BY_LENGTH {
        groups.sort_unstable_by_key(|group| std::cmp::Reverse(group.len()));
    }
    groups
        .par_iter_mut()
        .for_each(|group| sort_one(group, solo));
}

/// Strips the timestamps from packed keys, in place.
fn unpack_rows(keys: &mut [u64], idx_bits: u32) {
    if idx_bits >= u64::BITS {
        return;
    }
    let mask = (1u64 << idx_bits) - 1;
    keys.par_iter_mut().for_each(|key| *key &= mask);
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Row numbers in time order, for data with a single user.
pub fn time_ordered_indices_single_user(timestamps: &[i64]) -> OrderedIndexRanges {
    let n = timestamps.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let ranges = vec![(0u64, n as u64)];

    if let Some((plan, divisor)) = plan_time_keys(timestamps, n) {
        let mut keys: Vec<u64> = with_divisor!(divisor, |DIVISOR| timestamps
            .par_iter()
            .enumerate()
            .map(|(row, &timestamp)| plan.pack::<DIVISOR>(timestamp, row))
            .collect());
        sort_all_groups(&mut keys, &ranges, sort_group_packed);
        unpack_rows(&mut keys, plan.idx_bits);
        return (keys, ranges);
    }

    let mut indices: Vec<u64> = (0..n as u64).collect();
    sort_all_groups(&mut indices, &ranges, |group, solo| {
        sort_group_indirect(group, timestamps, solo)
    });
    (indices, ranges)
}

/// Row numbers ordered by user code, then time, with each user's range. `codes` must be below
/// `num_groups`.
pub fn time_ordered_indices_for_u32_codes(
    codes: &[u32],
    timestamps: &[i64],
    num_groups: usize,
) -> Result<OrderedIndexRanges, String> {
    let n = codes.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if timestamps.len() != n {
        return Err(format!(
            "uid codes and timestamps must have the same length (got {n} and {})",
            timestamps.len()
        ));
    }
    if num_groups == 0 {
        return Err(
            "num_groups must be greater than zero when uid codes are not empty".to_string(),
        );
    }

    match plan_time_keys(timestamps, n) {
        Some((plan, divisor)) => {
            let (mut keys, ranges) = with_divisor!(divisor, |DIVISOR| scatter_by_group(
                codes,
                num_groups,
                |row| plan.pack::<DIVISOR>(timestamps[row], row)
            ))?;
            sort_all_groups(&mut keys, &ranges, sort_group_packed);
            unpack_rows(&mut keys, plan.idx_bits);
            Ok((keys, ranges))
        }
        None => {
            let (mut indices, ranges) = scatter_by_group(codes, num_groups, |row| row as u64)?;
            sort_all_groups(&mut indices, &ranges, |group, solo| {
                sort_group_indirect(group, timestamps, solo)
            });
            Ok((indices, ranges))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zeroed_atomic_buffer_round_trips_to_plain_integers() {
        let atomics = zeroed_atomic_u64(3);
        atomics[1].store(u64::MAX, Ordering::Relaxed);
        assert_eq!(atomics_into_u64(atomics), [0, u64::MAX, 0]);
    }

    fn string_column(values: &[String]) -> (Vec<i64>, Vec<u8>) {
        let mut offsets = vec![0];
        let mut data = Vec::new();
        for value in values {
            data.extend_from_slice(value.as_bytes());
            offsets.push(data.len() as i64);
        }
        (offsets, data)
    }

    #[test]
    fn string_runs_are_those_of_the_values() {
        // Runs of equally long values, of values of different lengths that share prefixes, and
        // empty ones, long enough to cross blocks and chunks.
        let mut values = Vec::new();
        for (user, length) in [1, 63, 64, 65, 200_000, 3, 1, 128, 70_000]
            .into_iter()
            .enumerate()
        {
            values.extend(std::iter::repeat_n(format!("user_{user:02}"), length));
        }
        values.extend(["", "", "a", "ab", "ab", "a", "b", "ba", "", ""].map(String::from));
        values.extend((0..300).map(|i| format!("{}", i / 7)));
        for n in [0, 1, 2, 70, values.len()] {
            let values = &values[..n];
            let (offsets, data) = string_column(values);
            assert_eq!(
                string_run_boundaries(&offsets, &data),
                run_boundaries(values),
                "{n}"
            );
        }
        // A slice of a column keeps offsets into the whole buffer.
        let (offsets, data) = string_column(&values);
        assert_eq!(
            string_run_boundaries(&offsets[100..5000], &data),
            run_boundaries(&values[100..4999])
        );
    }

    #[test]
    fn grouped_string_runs_reject_a_value_that_comes_back() {
        let user = |i: usize| format!("u{}", i / 1000);
        let grouped: Vec<String> = (0..50_000).map(user).collect();
        let (offsets, data) = string_column(&grouped);
        assert_eq!(
            grouped_string_run_boundaries(&offsets, &data),
            Some(run_boundaries(&grouped))
        );
        // Back again within the first batch, and many batches later.
        for row in [2000, 49_999] {
            let mut ungrouped = grouped.clone();
            ungrouped[row] = user(0);
            let (offsets, data) = string_column(&ungrouped);
            assert_eq!(
                grouped_string_run_boundaries(&offsets, &data),
                None,
                "{row}"
            );
        }
        assert_eq!(
            grouped_string_run_boundaries::<i32>(&[0], &[]),
            Some((vec![], vec![]))
        );
    }

    #[test]
    fn finds_the_boundaries_of_every_equal_run() {
        assert_eq!(run_boundaries::<u32>(&[]), (vec![], vec![]));
        assert_eq!(run_boundaries(&[7u32]), (vec![0], vec![1]));
        assert_eq!(
            run_boundaries(&[5u32, 5, 9, 9, 9, 1]),
            (vec![0, 2, 5], vec![2, 5, 6])
        );
        // A repeated value in a later run is still its own run: detecting that
        // it is *not* contiguous is the caller's job, not this function's.
        assert_eq!(
            run_boundaries(&[1u32, 2, 1]),
            (vec![0, 1, 2], vec![1, 2, 3])
        );
        // Every element distinct, and all equal -- the two extremes.
        assert_eq!(
            run_boundaries(&[1u32, 2, 3]),
            (vec![0, 1, 2], vec![1, 2, 3])
        );
        assert_eq!(run_boundaries(&[4u32, 4, 4]), (vec![0], vec![3]));
    }

    #[test]
    fn run_boundaries_partition_the_input_exactly() {
        // Long enough to span several rayon chunks, with uneven run lengths.
        let values: Vec<u32> = (0..300_000u32).map(|row| row / (row % 7 + 1)).collect();
        let (starts, ends) = run_boundaries(&values);
        assert_eq!(starts.len(), ends.len());
        assert_eq!(starts[0], 0);
        assert_eq!(*ends.last().unwrap(), values.len() as u64);
        for (position, (&start, &end)) in starts.iter().zip(&ends).enumerate() {
            assert!(start < end);
            if position > 0 {
                assert_eq!(start, ends[position - 1]);
                assert_ne!(values[start as usize], values[start as usize - 1]);
            }
            let run = &values[start as usize..end as usize];
            assert!(run.iter().all(|value| *value == run[0]));
        }
    }

    #[test]
    fn simd_run_boundaries_match_the_scalar_scan_across_chunk_edges() {
        for n in [
            1,
            2,
            7,
            8,
            9,
            SIMD_SCAN_CHUNK - 1,
            SIMD_SCAN_CHUNK,
            SIMD_SCAN_CHUNK + 1,
            3 * SIMD_SCAN_CHUNK + 5,
        ] {
            // Uneven runs, plus a change landing exactly on the chunk edge.
            let mut values: Vec<i64> = (0..n as i64).map(|row| row / (row % 7 + 1)).collect();
            if n > SIMD_SCAN_CHUNK {
                values[SIMD_SCAN_CHUNK] = -1;
            }
            assert_eq!(
                run_boundaries_i64(&values),
                run_boundaries(&values),
                "n = {n}"
            );
        }
        assert_eq!(run_boundaries_i64(&[]), (Vec::new(), Vec::new()));
        assert_eq!(run_boundaries_i64(&[4; 100]), (vec![0], vec![100]));
    }

    #[test]
    fn runs_are_grouped_rejects_a_value_that_leads_two_runs() {
        let grouped = [1i64, 1, 2, 2, 3];
        let (starts, _) = run_boundaries(&grouped);
        assert!(runs_are_grouped(&grouped, &starts));

        let ungrouped = [1i64, 1, 2, 1];
        let (starts, _) = run_boundaries(&ungrouped);
        assert!(!runs_are_grouped(&ungrouped, &starts));

        assert!(runs_are_grouped::<i64>(&[], &[]));
    }

    #[test]
    fn validates_timestamps_against_supplied_run_ends() {
        // Two runs: [0,2) and [2,4). The drop at index 2 is a run boundary.
        assert!(validate_non_decreasing_within_ends(&[1, 2, 0, 5], &[2, 4]));
        // The same drop inside a single run is a violation.
        assert!(!validate_non_decreasing_within_ends(&[1, 2, 0, 5], &[4]));
        assert!(validate_non_decreasing_within_ends(&[], &[]));
        // Ends running past the timestamps are rejected rather than panicking.
        assert!(!validate_non_decreasing_within_ends(&[1, 2], &[5]));
    }

    #[test]
    fn validates_single_group_timestamps() {
        assert!(validate_non_decreasing_timestamps(&[]));
        assert!(validate_non_decreasing_timestamps(&[3]));
        assert!(validate_non_decreasing_timestamps(&[1, 1, 2, 9]));
        assert!(!validate_non_decreasing_timestamps(&[1, 0]));
        // Long enough to cross into the parallel path and its chunk seams.
        let mut rising: Vec<i64> = (0..(VALIDATE_SEQUENTIAL_BELOW as i64 * 4)).collect();
        assert!(validate_non_decreasing_timestamps(&rising));
        for at in [1usize, VALIDATE_MIN_CHUNK, rising.len() - 1] {
            let saved = rising[at];
            rising[at] = -1;
            assert!(
                !validate_non_decreasing_timestamps(&rising),
                "break at {at}"
            );
            rising[at] = saved;
        }
    }
}
