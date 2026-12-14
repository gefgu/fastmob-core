use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::simd::exclusive_prefix_sum_columns_u32;

pub type IndexRanges = Vec<(u64, u64)>;
pub type OrderedIndexRanges = (Vec<u64>, IndexRanges);

pub fn split_ordered_index_ranges((indices, ranges): OrderedIndexRanges) -> (Vec<u64>, Vec<u64>) {
    (indices, ranges.into_iter().map(|(_, end)| end).collect())
}

/// Start/end offsets of each maximal run of equal values.
///
/// Generic over the element type so a caller can find the run structure of a
/// uid column directly, without dense-coding it first: `pyarrow`'s
/// `run_end_encode` answers the same question but measured ~15ms per 4M rows
/// against well under 1ms here.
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

pub fn presorted_ranges_for_u32_codes(codes: &[u32]) -> (Vec<u64>, Vec<u64>) {
    run_boundaries(codes)
}

/// Rough cap on the per-chunk histogram tables used by the parallel scatter.
/// They are `chunks * num_groups * 4` bytes, so a column with very many groups
/// gets fewer chunks rather than an unbounded allocation.
const SCATTER_HISTOGRAM_BUDGET: usize = 64 << 20;

/// Minimum rows per scatter chunk; below this the histogram bookkeeping costs
/// more than the parallelism returns.
const MIN_SCATTER_CHUNK: usize = 1 << 14;

// ---------------------------------------------------------------------------
// Grouping and the parallel scatter
// ---------------------------------------------------------------------------

/// Reinterpret a zeroed `Vec<u64>` as atomics so the scatter below can write
/// disjoint, data-dependent slots from many threads without raw pointers.
/// Every slot is written exactly once, so `Relaxed` stores suffice and compile
/// to plain stores.
fn zeroed_atomic_u64(len: usize) -> Vec<AtomicU64> {
    let zeros = vec![0u64; len];
    let (pointer, length, capacity) = {
        let mut zeros = std::mem::ManuallyDrop::new(zeros);
        (zeros.as_mut_ptr(), zeros.len(), zeros.capacity())
    };
    // SAFETY: `AtomicU64` has the same size and alignment as `u64` -- the
    // guarantee `AtomicU64::from_mut_slice` rests on -- so the allocation stays
    // valid to use and to free through the new element type.
    unsafe { Vec::from_raw_parts(pointer.cast::<AtomicU64>(), length, capacity) }
}

fn atomics_into_u64(values: Vec<AtomicU64>) -> Vec<u64> {
    let (pointer, length, capacity) = {
        let mut values = std::mem::ManuallyDrop::new(values);
        (values.as_mut_ptr(), values.len(), values.capacity())
    };
    // SAFETY: inverse of `zeroed_atomic_u64` -- same size, alignment and
    // allocation, and every thread that wrote to it has been joined.
    unsafe { Vec::from_raw_parts(pointer.cast::<u64>(), length, capacity) }
}

fn scatter_chunk_len(n: usize, num_groups: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let by_budget = (SCATTER_HISTOGRAM_BUDGET / (num_groups.max(1) * size_of::<u32>())).max(1);
    // The histogram bookkeeping is `chunks * num_groups` work regardless of how
    // few rows each group holds, so a column with very many tiny groups must
    // use fewer chunks or the prefix-sum passes cost more than the parallel
    // scatter saves. Capping at `n / num_groups` keeps that bookkeeping at or
    // below one pass over the rows.
    let by_bookkeeping = (n / num_groups.max(1)).max(1);
    let chunks = threads.min(by_budget).min(by_bookkeeping).max(1);
    n.div_ceil(chunks).max(MIN_SCATTER_CHUNK)
}

/// Group `0..n` by `codes`, placing `value_at(row)` in each row's slot so that
/// every group's values end up contiguous and in ascending row order.
///
/// The scatter used to be one sequential loop, and it measured as the dominant
/// cost of the whole kernel (29.8ms of a 45ms Brightkite call) -- unsurprising,
/// since it is `n` random writes across a buffer far larger than cache with
/// nothing to overlap them against.
///
/// Parallelizing it needs each thread to own disjoint destination slots, which
/// is what the per-chunk histogram buys: counting each chunk's rows per group
/// first gives every (chunk, group) pair its own reserved sub-range, so no two
/// threads ever target the same slot and the writes need no synchronization.
/// The histogram also replaces the sequential counting pass the previous
/// version already needed to build `ranges`, so this adds no pass over `codes`.
pub(super) fn scatter_by_group<F>(
    codes: &[u32],
    num_groups: usize,
    value_at: F,
) -> Result<(Vec<u64>, IndexRanges), String>
where
    F: Fn(usize) -> u64 + Sync,
{
    let n = codes.len();
    if n > u32::MAX as usize {
        return Err("too many rows for u32 scatter offsets".to_string());
    }

    // Validate once, up front, so the hot loops below can index unchecked-ish
    // and so an out-of-range code cannot panic inside a rayon worker.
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

    // Turn per-chunk counts into per-chunk write cursors: for each group, an
    // exclusive prefix sum across chunks. Looping chunk-outer/group-inner keeps
    // both `counts` and `running` sequential in memory.
    let mut running = vec![0u32; num_groups];
    exclusive_prefix_sum_columns_u32(&mut running, &mut histograms);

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
