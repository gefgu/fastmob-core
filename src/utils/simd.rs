use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Scans each column independently across rows, using wrapping `u32` addition.
/// Each entry is replaced by the total before that row, and `running` holds
/// the final totals. Initialize `running` to zero for an exclusive scan, or
/// pass totals from an earlier batch to continue it.
pub(crate) fn exclusive_prefix_sum_columns_u32(
    running: &mut [u32],
    rows: &mut [impl AsMut<[u32]>],
) {
    dispatch!(Level::new(), simd => scan_columns_u32(simd, running, rows));
}

#[simd]
fn scan_columns_u32<S: Simd>(simd: S, running: &mut [u32], rows: &mut [impl AsMut<[u32]>]) {
    let width = S::u32s::LEN;
    for row in rows {
        let row = row.as_mut();
        assert_eq!(running.len(), row.len());

        let mut totals = running.chunks_exact_mut(width);
        let mut values = row.chunks_exact_mut(width);

        for (totals, values) in totals.by_ref().zip(values.by_ref()) {
            let before = S::u32s::from_slice(simd, totals);
            let value = S::u32s::from_slice(simd, values);

            (before + value).store_slice(totals);
            before.store_slice(values);
        }

        for (total, value) in totals
            .into_remainder()
            .iter_mut()
            .zip(values.into_remainder())
        {
            let before = *total;
            *total = before.wrapping_add(*value);
            *value = before;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_each_column_and_carries_totals_between_batches() {
        let mut running = [u32::MAX; 19];
        let mut first = [[2; 19], std::array::from_fn(|column| column as u32)];
        exclusive_prefix_sum_columns_u32(&mut running, &mut first);
        assert_eq!(first, [[u32::MAX; 19], [1; 19]]);

        let mut second = [[10; 19]];
        exclusive_prefix_sum_columns_u32(&mut running, &mut second);
        assert_eq!(second[0], std::array::from_fn(|column| 1 + column as u32));
        assert_eq!(running, std::array::from_fn(|column| 11 + column as u32));
    }
}
