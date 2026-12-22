//! Daily mobility motifs (Schneider et al., 2013): the shape of each user's daily trip graph.
//!
//! A node is a distinct `(location, purpose)`. For each user:
//!
//! 1. Pick the primary home.
//! 2. Split the rows, which must be in time order, into UTC days by start time.
//! 3. Build each day's node sequence. It starts at the primary home, or with
//!    [`DailyMotifOptions::carry_over_previous_night`] where the previous night was spent.
//!    Repeats are dropped. If it does not end at a home, it is closed with the next day's first
//!    visit (a home started before 03:00) or with the primary home.
//! 4. Turn consecutive nodes into edges and canonicalise the graph, so days with the same shape
//!    get the same id.
//!
//! The id is `(node_count << 36) | adjacency_bits`, or -1 for more than 6 nodes. Results are
//! `(user_indices, date_ids, motif_ids)`, `date_id` being days since the Unix epoch. Set
//! `FASTMOB_PROFILE_MOTIFS` to print timing.

use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::utils::{ranges_from_ends, validate_indexed_ends};

type DailyMotifsResult = Result<(Vec<usize>, Vec<i32>, Vec<i64>), String>;

const MICROS_PER_HOUR: i64 = 3_600_000_000;
const MICROS_PER_DAY: i64 = 86_400_000_000;

#[derive(Debug)]
struct DailyMotifResult {
    user_idx: usize,
    date_id: i32,
    motif_id: i64,
}

/// Choices of the daily-motif kernels, taken by their `*_with_options` forms. The default is
/// what the other forms do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DailyMotifOptions {
    /// Start a day where the previous night was spent, instead of at the primary home. That is
    /// the place of the previous visit, if it lasted until 23:00 of the day before or later.
    pub carry_over_previous_night: bool,
}

impl DailyMotifOptions {
    /// Sets [`Self::carry_over_previous_night`].
    #[must_use]
    pub fn carry_over_previous_night(mut self, carry_over: bool) -> Self {
        self.carry_over_previous_night = carry_over;
        self
    }
}

/// A node of the daily graph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
struct NodeCode {
    location: u32,
    purpose: u16,
}

/// Buffers reused across the users handled by one thread.
#[derive(Default)]
struct Scratch {
    cleaned: Vec<NodeCode>,
    motif_cache: FxHashMap<(u8, u64), i64>,
}

/// Where a row's purpose code comes from: a column, or a `(user_idx, location_code)` table with
/// a code for locations missing from it.
enum PurposeSource<'a> {
    Flat(&'a [u16]),
    Lookup {
        table: &'a FxHashMap<(u32, u32), u16>,
        unmatched_code: u16,
    },
}

/// The input columns, one value per visit.
struct MotifColumns<'a> {
    location_codes: &'a [u32],
    purpose_source: PurposeSource<'a>,
    start_timestamps_us: &'a [i64],
    end_timestamps_us: &'a [i64],
    durations: Option<&'a [f64]>,
    home_purpose_code: u16,
}

impl MotifColumns<'_> {
    #[inline]
    fn purpose_at(&self, user_idx: usize, row: usize) -> u16 {
        match &self.purpose_source {
            PurposeSource::Flat(codes) => codes[row],
            PurposeSource::Lookup {
                table,
                unmatched_code,
            } => table
                .get(&(user_idx as u32, self.location_codes[row]))
                .copied()
                .unwrap_or(*unmatched_code),
        }
    }

    #[inline]
    fn node(&self, user_idx: usize, row: usize) -> NodeCode {
        NodeCode {
            location: self.location_codes[row],
            purpose: self.purpose_at(user_idx, row),
        }
    }

    #[inline]
    fn start_hour(&self, row: usize) -> u8 {
        hour_from_timestamp(self.start_timestamps_us[row])
    }

    #[inline]
    fn date_id(&self, row: usize) -> i32 {
        self.start_timestamps_us[row].div_euclid(MICROS_PER_DAY) as i32
    }

    #[inline]
    fn duration(&self, row: usize) -> f64 {
        self.durations.map_or(0.0, |values| values[row])
    }

    #[inline]
    fn is_home(&self, user_idx: usize, row: usize) -> bool {
        self.purpose_at(user_idx, row) == self.home_purpose_code
    }
}

#[inline]
fn hour_from_timestamp(timestamp_us: i64) -> u8 {
    (timestamp_us.rem_euclid(MICROS_PER_DAY) / MICROS_PER_HOUR) as u8
}

/// The row at `position`, through `indices` if there are any.
#[inline]
fn ordered_row(indices: Option<&[usize]>, position: usize) -> usize {
    indices.map_or(position, |values| values[position])
}

/// Advances `v` to the next permutation in lexicographic order; `false` after the last one.
fn next_permutation(v: &mut [usize]) -> bool {
    let n = v.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    loop {
        if i == 0 {
            return false;
        }
        i -= 1;
        if v[i] < v[i + 1] {
            break;
        }
    }
    let mut j = n - 1;
    while v[j] <= v[i] {
        j -= 1;
    }
    v.swap(i, j);
    v[i + 1..].reverse();
    true
}

/// The bit of cell `(i, j)` in an `n x n` adjacency matrix packed row-major into a `u64`.
#[inline]
fn cell_bit(n: usize, i: usize, j: usize) -> u64 {
    1u64 << (n * n - 1 - (i * n + j))
}

fn edges_to_mask(n: usize, edges: &[(u32, u32)]) -> u64 {
    let mut adj = 0u64;
    for &(u, v) in edges {
        adj |= cell_bit(n, u as usize, v as usize);
    }
    adj
}

/// Canonical id of a graph of at most 6 nodes: the largest matrix over all relabellings that keep
/// node 0 (home) in place, plus the node count.
fn canonical_adjacency_mask(n: usize, adj: u64) -> i64 {
    if n == 0 {
        return 0;
    }
    let mut perm = [0usize; 6];
    for (k, slot) in perm.iter_mut().enumerate().take(n) {
        *slot = k;
    }
    let mut best = 0u64;
    loop {
        let mut val = 0u64;
        let mut rest = adj;
        while rest != 0 {
            let bit = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let cell = n * n - 1 - bit;
            val |= cell_bit(n, perm[cell / n], perm[cell % n]);
        }
        best = best.max(val);
        if !next_permutation(&mut perm[1..n]) {
            break;
        }
    }
    ((n as i64) << 36) | best as i64
}

/// Canonical id of a directed graph whose node 0 is home; errors above 6 nodes.
///
/// # Panics
///
/// May panic if an edge names a node outside `0..n_nodes`.
pub fn canonical_adjacency_form_internal(
    n_nodes: usize,
    edges: &[(u32, u32)],
) -> Result<i64, String> {
    if n_nodes > 6 {
        return Err("This optimized function supports at most 6 nodes".to_string());
    }
    Ok(canonical_adjacency_mask(
        n_nodes,
        edges_to_mask(n_nodes, edges),
    ))
}

/// [`canonical_adjacency_form_internal`] taking owned edges.
pub fn canonical_adjacency_form(n_nodes: u32, edges: Vec<(u32, u32)>) -> Result<i64, String> {
    canonical_adjacency_form_internal(n_nodes as usize, &edges)
}

/// The home-purpose node with the most time in visits starting between 22:00 and 06:00, or the
/// most visited home-purpose node if there are no such visits. `None` without home visits.
fn compute_primary_home(
    user_idx: usize,
    columns: &MotifColumns<'_>,
    indices: Option<&[usize]>,
    start: usize,
    end: usize,
) -> Option<NodeCode> {
    let mut night_duration: FxHashMap<NodeCode, f64> = FxHashMap::default();
    for position in start..end {
        let row = ordered_row(indices, position);
        if columns.is_home(user_idx, row)
            && (columns.start_hour(row) >= 22 || columns.start_hour(row) < 6)
        {
            *night_duration
                .entry(columns.node(user_idx, row))
                .or_insert(0.0) += columns.duration(row);
        }
    }
    if !night_duration.is_empty() {
        return night_duration
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(code, _)| code);
    }

    let mut home_counts: FxHashMap<NodeCode, usize> = FxHashMap::default();
    for position in start..end {
        let row = ordered_row(indices, position);
        if columns.is_home(user_idx, row) {
            *home_counts.entry(columns.node(user_idx, row)).or_insert(0) += 1;
        }
    }
    home_counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map(|(code, _)| code)
}

/// Did the visit at `row` last into the night before the day `date_id`, that is until 23:00 of
/// the day before or later?
#[inline]
fn lasts_into_the_night_before(columns: &MotifColumns<'_>, row: usize, date_id: i32) -> bool {
    columns.end_timestamps_us[row] >= i64::from(date_id) * MICROS_PER_DAY - MICROS_PER_HOUR
}

/// Steps 3 and 4 of the module docs for the rows of one day.
#[allow(clippy::too_many_arguments)]
fn compute_day(
    user_idx: usize,
    columns: &MotifColumns<'_>,
    indices: Option<&[usize]>,
    day_start: usize,
    day_end: usize,
    primary_home: NodeCode,
    last_night_node: Option<NodeCode>,
    next_day_first_node: Option<NodeCode>,
    scratch: &mut Scratch,
) -> DailyMotifResult {
    let first_row = ordered_row(indices, day_start);
    let date_id = columns.date_id(first_row);
    scratch.cleaned.clear();
    scratch
        .cleaned
        .push(last_night_node.unwrap_or(primary_home));
    for position in day_start..day_end {
        let code = columns.node(user_idx, ordered_row(indices, position));
        if scratch.cleaned.last().copied() != Some(code) {
            scratch.cleaned.push(code);
        }
    }

    let last_code = *scratch.cleaned.last().expect("sequence is never empty");
    if last_code.purpose != columns.home_purpose_code {
        let closure = next_day_first_node.unwrap_or(primary_home);
        if scratch.cleaned.last().copied() != Some(closure) {
            scratch.cleaned.push(closure);
        }
    }

    // Node 0 stays fixed when relabelling: the primary home, or the day's first place if the day
    // never goes there, which only carry-over allows.
    let mut nodes = [NodeCode::default(); 6];
    let mut n_nodes = 1usize;
    nodes[0] = if scratch.cleaned.contains(&primary_home) {
        primary_home
    } else {
        scratch.cleaned[0]
    };
    for &code in &scratch.cleaned {
        if !nodes[..n_nodes].contains(&code) {
            if n_nodes == 6 {
                return DailyMotifResult {
                    user_idx,
                    date_id,
                    motif_id: -1,
                };
            }
            nodes[n_nodes] = code;
            n_nodes += 1;
        }
    }

    let mut adj = 0u64;
    for window in scratch.cleaned.windows(2) {
        let i = nodes[..n_nodes]
            .iter()
            .position(|&node| node == window[0])
            .expect("cleaned node must be registered");
        let j = nodes[..n_nodes]
            .iter()
            .position(|&node| node == window[1])
            .expect("cleaned node must be registered");
        adj |= cell_bit(n_nodes, i, j);
    }

    let key = (n_nodes as u8, adj);
    let motif_id = *scratch
        .motif_cache
        .entry(key)
        .or_insert_with(|| canonical_adjacency_mask(n_nodes, adj));
    DailyMotifResult {
        user_idx,
        date_id,
        motif_id,
    }
}

/// The motif of every day of one user; empty if the user has no home.
fn process_user(
    user_idx: usize,
    columns: &MotifColumns<'_>,
    indices: Option<&[usize]>,
    start: usize,
    end: usize,
    options: DailyMotifOptions,
    scratch: &mut Scratch,
) -> Vec<DailyMotifResult> {
    let Some(primary_home) = compute_primary_home(user_idx, columns, indices, start, end) else {
        return Vec::new();
    };

    let mut results = Vec::new();
    let mut day_start = start;
    while day_start < end {
        let date_id = columns.date_id(ordered_row(indices, day_start));
        let mut day_end = day_start + 1;
        while day_end < end && columns.date_id(ordered_row(indices, day_end)) == date_id {
            day_end += 1;
        }

        let last_night_node = (options.carry_over_previous_night && day_start > start)
            .then(|| ordered_row(indices, day_start - 1))
            .filter(|&row| lasts_into_the_night_before(columns, row, date_id))
            .map(|row| columns.node(user_idx, row));
        let next_day_first_node = if day_end < end {
            let row = ordered_row(indices, day_end);
            (columns.start_hour(row) < 3 && columns.is_home(user_idx, row))
                .then(|| columns.node(user_idx, row))
        } else {
            None
        };
        results.push(compute_day(
            user_idx,
            columns,
            indices,
            day_start,
            day_end,
            primary_home,
            last_night_node,
            next_day_first_node,
            scratch,
        ));
        day_start = day_end;
    }
    results
}

/// Checks that all per-row columns have the same length.
fn validate_columns(columns: &MotifColumns<'_>) -> Result<(), String> {
    let n = columns.location_codes.len();
    let purpose_len_ok = match &columns.purpose_source {
        PurposeSource::Flat(codes) => codes.len() == n,
        PurposeSource::Lookup { .. } => true,
    };
    if !purpose_len_ok
        || columns.start_timestamps_us.len() != n
        || columns.end_timestamps_us.len() != n
        || columns.durations.is_some_and(|values| values.len() != n)
    {
        return Err("All input column vectors must have the same length".to_string());
    }
    Ok(())
}

fn compute_daily_motifs_impl(
    columns: MotifColumns<'_>,
    indices: Option<&[usize]>,
    ends: &[usize],
    options: DailyMotifOptions,
) -> DailyMotifsResult {
    validate_columns(&columns)?;
    let n = columns.location_codes.len();
    if let Some(indices) = indices {
        validate_indexed_ends(n, indices, ends)?;
    }
    let ranges = ranges_from_ends(ends)?;
    if indices.is_none() && ranges.last().is_some_and(|&(_, end)| end > n) {
        return Err("range end must be within input array bounds".to_string());
    }
    let started = Instant::now();
    let grouped: Vec<Vec<DailyMotifResult>> = ranges
        .par_iter()
        .enumerate()
        .map_init(Scratch::default, |scratch, (user_idx, &(start, end))| {
            process_user(user_idx, &columns, indices, start, end, options, scratch)
        })
        .collect();

    let total_len = grouped.iter().map(Vec::len).sum();
    let mut out_users = Vec::with_capacity(total_len);
    let mut out_dates = Vec::with_capacity(total_len);
    let mut out_motifs = Vec::with_capacity(total_len);
    for group in grouped {
        for result in group {
            out_users.push(result.user_idx);
            out_dates.push(result.date_id);
            out_motifs.push(result.motif_id);
        }
    }
    if std::env::var_os("FASTMOB_PROFILE_MOTIFS").is_some() {
        eprintln!(
            "fastmob motif rust: users={} outputs={} process_and_output={:.6}s",
            ends.len(),
            total_len,
            started.elapsed().as_secs_f64()
        );
    }
    Ok((out_users, out_dates, out_motifs))
}

/// Daily motifs of users whose rows are `indices[ends[u - 1]..ends[u]]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_indexed(
    location_codes: &[u32],
    purpose_codes: &[u16],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    indices: &[usize],
    ends: &[usize],
    home_purpose_code: u16,
) -> DailyMotifsResult {
    compute_daily_motifs_indexed_with_options(
        location_codes,
        purpose_codes,
        start_timestamps_us,
        end_timestamps_us,
        durations,
        indices,
        ends,
        home_purpose_code,
        DailyMotifOptions::default(),
    )
}

/// [`compute_daily_motifs_indexed`] with [`DailyMotifOptions`].
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_indexed_with_options(
    location_codes: &[u32],
    purpose_codes: &[u16],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    indices: &[usize],
    ends: &[usize],
    home_purpose_code: u16,
    options: DailyMotifOptions,
) -> DailyMotifsResult {
    compute_daily_motifs_impl(
        MotifColumns {
            location_codes,
            purpose_source: PurposeSource::Flat(purpose_codes),
            start_timestamps_us,
            end_timestamps_us,
            durations,
            home_purpose_code,
        },
        Some(indices),
        ends,
        options,
    )
}

/// [`compute_daily_motifs_indexed`] for presorted rows.
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_presorted(
    location_codes: &[u32],
    purpose_codes: &[u16],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    ends: &[usize],
    home_purpose_code: u16,
) -> DailyMotifsResult {
    compute_daily_motifs_presorted_with_options(
        location_codes,
        purpose_codes,
        start_timestamps_us,
        end_timestamps_us,
        durations,
        ends,
        home_purpose_code,
        DailyMotifOptions::default(),
    )
}

/// [`compute_daily_motifs_presorted`] with [`DailyMotifOptions`].
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_presorted_with_options(
    location_codes: &[u32],
    purpose_codes: &[u16],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    ends: &[usize],
    home_purpose_code: u16,
    options: DailyMotifOptions,
) -> DailyMotifsResult {
    compute_daily_motifs_impl(
        MotifColumns {
            location_codes,
            purpose_source: PurposeSource::Flat(purpose_codes),
            start_timestamps_us,
            end_timestamps_us,
            durations,
            home_purpose_code,
        },
        None,
        ends,
        options,
    )
}

/// [`compute_daily_motifs_indexed`] with purposes looked up in a `(user_idx, location_code)`
/// table; rows missing from it get `unmatched_purpose_code`.
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_indexed_joined(
    location_codes: &[u32],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    indices: &[usize],
    ends: &[usize],
    home_purpose_code: u16,
    lookup: &FxHashMap<(u32, u32), u16>,
    unmatched_purpose_code: u16,
) -> DailyMotifsResult {
    compute_daily_motifs_indexed_joined_with_options(
        location_codes,
        start_timestamps_us,
        end_timestamps_us,
        durations,
        indices,
        ends,
        home_purpose_code,
        lookup,
        unmatched_purpose_code,
        DailyMotifOptions::default(),
    )
}

/// [`compute_daily_motifs_indexed_joined`] with [`DailyMotifOptions`].
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_indexed_joined_with_options(
    location_codes: &[u32],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    indices: &[usize],
    ends: &[usize],
    home_purpose_code: u16,
    lookup: &FxHashMap<(u32, u32), u16>,
    unmatched_purpose_code: u16,
    options: DailyMotifOptions,
) -> DailyMotifsResult {
    compute_daily_motifs_impl(
        MotifColumns {
            location_codes,
            purpose_source: PurposeSource::Lookup {
                table: lookup,
                unmatched_code: unmatched_purpose_code,
            },
            start_timestamps_us,
            end_timestamps_us,
            durations,
            home_purpose_code,
        },
        Some(indices),
        ends,
        options,
    )
}

/// [`compute_daily_motifs_indexed_joined`] for presorted rows.
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_presorted_joined(
    location_codes: &[u32],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    ends: &[usize],
    home_purpose_code: u16,
    lookup: &FxHashMap<(u32, u32), u16>,
    unmatched_purpose_code: u16,
) -> DailyMotifsResult {
    compute_daily_motifs_presorted_joined_with_options(
        location_codes,
        start_timestamps_us,
        end_timestamps_us,
        durations,
        ends,
        home_purpose_code,
        lookup,
        unmatched_purpose_code,
        DailyMotifOptions::default(),
    )
}

/// [`compute_daily_motifs_presorted_joined`] with [`DailyMotifOptions`].
#[allow(clippy::too_many_arguments)]
pub fn compute_daily_motifs_presorted_joined_with_options(
    location_codes: &[u32],
    start_timestamps_us: &[i64],
    end_timestamps_us: &[i64],
    durations: Option<&[f64]>,
    ends: &[usize],
    home_purpose_code: u16,
    lookup: &FxHashMap<(u32, u32), u16>,
    unmatched_purpose_code: u16,
    options: DailyMotifOptions,
) -> DailyMotifsResult {
    compute_daily_motifs_impl(
        MotifColumns {
            location_codes,
            purpose_source: PurposeSource::Lookup {
                table: lookup,
                unmatched_code: unmatched_purpose_code,
            },
            start_timestamps_us,
            end_timestamps_us,
            durations,
            home_purpose_code,
        },
        None,
        ends,
        options,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalization_keeps_node_zero_anchored() {
        let left = canonical_adjacency_form_internal(3, &[(0, 1), (1, 2)]).unwrap();
        let right = canonical_adjacency_form_internal(3, &[(1, 0), (0, 2)]).unwrap();
        assert_ne!(left, right);
    }

    #[test]
    fn flat_and_lookup_purpose_sources_produce_identical_results() {
        // 2 users, 4 rows each: home overnight, work daytime, repeated for 2 days.
        let location_codes: Vec<u32> = vec![
            10, 11, 10, 11, // user 0: home, work, home, work
            20, 21, 20, 21, // user 1: home, work, home, work
        ];
        let purpose_codes: Vec<u16> = vec![0, 1, 0, 1, 0, 1, 0, 1]; // 0 = HOME, 1 = WORK
        let day0 = 0i64;
        let day1 = MICROS_PER_DAY;
        let start_timestamps_us: Vec<i64> = vec![
            day0,
            day0 + 9 * MICROS_PER_HOUR,
            day0 + 18 * MICROS_PER_HOUR,
            day1 + 9 * MICROS_PER_HOUR,
            day0,
            day0 + 9 * MICROS_PER_HOUR,
            day0 + 18 * MICROS_PER_HOUR,
            day1 + 9 * MICROS_PER_HOUR,
        ];
        let end_timestamps_us: Vec<i64> = start_timestamps_us
            .iter()
            .map(|&t| t + 4 * MICROS_PER_HOUR)
            .collect();
        let indices: Vec<usize> = (0..8).collect();
        let ends: Vec<usize> = vec![4, 8];
        let home_purpose_code = 0u16;

        let flat_result = compute_daily_motifs_indexed(
            &location_codes,
            &purpose_codes,
            &start_timestamps_us,
            &end_timestamps_us,
            None,
            &indices,
            &ends,
            home_purpose_code,
        )
        .unwrap();

        let mut lookup: FxHashMap<(u32, u32), u16> = FxHashMap::default();
        lookup.insert((0, 10), 0);
        lookup.insert((0, 11), 1);
        lookup.insert((1, 20), 0);
        lookup.insert((1, 21), 1);
        let unmatched_purpose_code = 2u16;

        let lookup_result = compute_daily_motifs_indexed_joined(
            &location_codes,
            &start_timestamps_us,
            &end_timestamps_us,
            None,
            &indices,
            &ends,
            home_purpose_code,
            &lookup,
            unmatched_purpose_code,
        )
        .unwrap();

        assert_eq!(flat_result, lookup_result);
    }

    const HOME: u16 = 0;
    const WORK: u16 = 1;
    const OTHER: u16 = 2;

    /// `(location, purpose, start, end)`, times as `(day, hour)`.
    type Stay = (u32, u16, (i64, i64), (i64, i64));

    /// The motif of every day of one user.
    fn motifs_of(stays: &[Stay], carry_over: bool) -> Vec<i64> {
        let us = |(day, hour): (i64, i64)| day * MICROS_PER_DAY + hour * MICROS_PER_HOUR;
        let locations: Vec<u32> = stays.iter().map(|s| s.0).collect();
        let purposes: Vec<u16> = stays.iter().map(|s| s.1).collect();
        let starts: Vec<i64> = stays.iter().map(|s| us(s.2)).collect();
        let ends_us: Vec<i64> = stays.iter().map(|s| us(s.3)).collect();
        let durations: Vec<f64> = starts
            .iter()
            .zip(&ends_us)
            .map(|(&start, &end)| (end - start) as f64)
            .collect();
        compute_daily_motifs_presorted_with_options(
            &locations,
            &purposes,
            &starts,
            &ends_us,
            Some(&durations),
            &[stays.len()],
            HOME,
            DailyMotifOptions::default().carry_over_previous_night(carry_over),
        )
        .unwrap()
        .2
    }

    fn motif(n_nodes: usize, edges: &[(u32, u32)]) -> i64 {
        canonical_adjacency_form_internal(n_nodes, edges).unwrap()
    }

    /// Home, work, home, then a night at a friend's (location 3) until `friend_until`; the next
    /// day is work, then home.
    fn night_away(friend_until: (i64, i64), next_day: i64) -> [Stay; 6] {
        [
            (1, HOME, (0, 0), (0, 8)),
            (2, WORK, (0, 9), (0, 17)),
            (1, HOME, (0, 18), (0, 19)),
            (3, OTHER, (0, 20), friend_until),
            (2, WORK, (next_day, 9), (next_day, 17)),
            (1, HOME, (next_day, 18), (next_day, 23)),
        ]
    }

    #[test]
    fn a_night_away_moves_the_start_of_the_day_only_with_carry_over() {
        let home_work_home = motif(2, &[(0, 1), (1, 0)]);
        // Nodes: 0 home, 1 friend, 2 work.
        let friend_work_home = motif(3, &[(1, 2), (2, 0)]);
        for friend_until in [(0, 23), (1, 0), (1, 2), (1, 7)] {
            let stays = night_away(friend_until, 1);
            assert_eq!(motifs_of(&stays, false)[1], home_work_home);
            assert_eq!(
                motifs_of(&stays, true)[1],
                friend_work_home,
                "until {friend_until:?}"
            );
        }
    }

    #[test]
    fn carry_over_needs_the_stay_to_reach_the_night_before_the_day() {
        let home_work_home = motif(2, &[(0, 1), (1, 0)]);
        // The stay ends in the evening, or the next day with visits is not the next day.
        assert_eq!(motifs_of(&night_away((0, 22), 1), true)[1], home_work_home);
        assert_eq!(motifs_of(&night_away((1, 7), 3), true)[1], home_work_home);
    }

    #[test]
    fn a_day_without_the_primary_home_has_no_node_for_it() {
        let stays = [
            (1, HOME, (0, 0), (0, 12)),
            (4, HOME, (0, 20), (1, 8)),
            (4, HOME, (1, 9), (1, 20)),
        ];
        assert_eq!(motifs_of(&stays, false)[1], motif(2, &[(0, 1)]));
        assert_eq!(motifs_of(&stays, true)[1], motif(1, &[]));
    }
}
