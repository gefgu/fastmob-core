//! Distance and displacement measures for rows that are expected to be grouped by user and in time order.
//!
//! Each kernel checks that while it computes, so qualifying input is read from memory once, and
//! returns `Ok(None)` as soon as a coordinate is not finite or time goes backwards within a user.
//! The caller then takes the `indexed` kernel, which handles both.
//!
//! Long users are cut into pieces that run in parallel, and each piece is checked and measured a
//! block at a time, while the block is still in cache.

use rayon::prelude::*;

use super::radius_of_gyration::Centre;
use super::time_ordering::non_decreasing;
use crate::constants::NULL_SENTINEL;
use crate::utils::haversine::{adjacent_haversine_distances_into_km, haversine_km};
use crate::utils::helpers::{
    finite, is_valid_point, user_range, validate_coord_ends, validate_mask,
};

/// Jumps checked and measured at a time.
const BLOCK: usize = 1 << 10;

/// Rows one task handles. A multiple of [`BLOCK`], so a user's jumps fall into the same SIMD
/// lanes however many pieces the user is cut into.
const PIECE: usize = 1 << 16;

/// Rows of one user that one task handles: the jumps that end at rows `from..to`.
#[derive(Clone, Copy)]
struct Piece {
    user: usize,
    from: usize,
    to: usize,
}

/// Every user's jumps, in pieces. A user with a single point has one empty piece, so that the
/// point is still checked.
fn jump_pieces(ends: &[usize]) -> Vec<Piece> {
    let mut pieces = Vec::with_capacity(ends.len());
    for user in 0..ends.len() {
        let rows = user_range(ends, user);
        if rows.is_empty() {
            continue;
        }
        let mut from = rows.start + 1;
        loop {
            let to = rows.end.min(from + PIECE);
            pieces.push(Piece { user, from, to });
            if to == rows.end {
                break;
            }
            from = to;
        }
    }
    pieces
}

/// `true` if every value is finite. Branch-free so that it vectorizes.
/// Calls `f` with the jumps of `piece` a block at a time, each with the position of its first one
/// within the piece. `None` if a point is not finite or time goes backwards.
fn for_each_block(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    piece: Piece,
    mut f: impl FnMut(usize, &[f64]),
) -> Option<()> {
    let mut distances = [0.0; BLOCK];
    let mut from = piece.from;
    loop {
        let to = piece.to.min(from + BLOCK);
        let rows = from - 1..to;
        if !(finite(&latitudes[rows.clone()])
            && finite(&longitudes[rows.clone()])
            && non_decreasing(timestamps, from, to))
        {
            return None;
        }
        let jumps = &mut distances[..to - from];
        adjacent_haversine_distances_into_km(latitudes, longitudes, from - 1, to, jumps);
        f(from - piece.from, jumps);
        if to == piece.to {
            return Some(());
        }
        from = to;
    }
}

fn validate(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    ends: &[usize],
) -> Result<(), String> {
    validate_coord_ends(latitudes, longitudes, ends)?;
    if timestamps.len() != latitudes.len() {
        return Err("timestamps and coordinates must have the same length".to_string());
    }
    Ok(())
}

/// `(value_starts, value_ends, values)`: user `u`'s jumps are `values[value_starts[u]..value_ends[u]]`.
pub type JumpLengths = (Vec<usize>, Vec<usize>, Vec<f64>);

/// Jump lengths of every user given cumulative `ends`, or `None` if the rows do not qualify (see
/// the module docs).
pub fn jump_lengths_try_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    ends: &[usize],
) -> Result<Option<JumpLengths>, String> {
    validate(latitudes, longitudes, timestamps, ends)?;
    let mut value_starts = Vec::with_capacity(ends.len());
    let mut value_ends = Vec::with_capacity(ends.len());
    let mut total = 0usize;
    for user in 0..ends.len() {
        value_starts.push(total);
        total += user_range(ends, user).len().saturating_sub(1);
        value_ends.push(total);
    }

    let pieces = jump_pieces(ends);
    let mut values = vec![0.0; total];
    let mut rest = values.as_mut_slice();
    let mut work = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let (out, next) = rest.split_at_mut(piece.to - piece.from);
        work.push((piece, out));
        rest = next;
    }
    let qualifies = work.into_par_iter().all(|(piece, out)| {
        for_each_block(latitudes, longitudes, timestamps, piece, |at, jumps| {
            out[at..at + jumps.len()].copy_from_slice(jumps);
        })
        .is_some()
    });
    Ok(qualifies.then_some((value_starts, value_ends, values)))
}

/// One value per piece of jumps, `None` if the rows do not qualify.
fn fold_jumps(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    pieces: &[Piece],
    fold: impl Fn(f64, f64) -> f64 + Sync,
) -> Option<Vec<f64>> {
    pieces
        .par_iter()
        .map(|&piece| {
            let mut value = 0.0;
            for_each_block(latitudes, longitudes, timestamps, piece, |_, jumps| {
                value = jumps.iter().copied().fold(value, &fold);
            })?;
            Some(value)
        })
        .collect()
}

/// Total distance of each user given cumulative `ends`, or `None` if the rows do not qualify (see
/// the module docs).
pub fn total_distance_try_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    ends: &[usize],
) -> Result<Option<Vec<f64>>, String> {
    validate(latitudes, longitudes, timestamps, ends)?;
    let pieces = jump_pieces(ends);
    let Some(sums) = fold_jumps(latitudes, longitudes, timestamps, &pieces, |a, b| a + b) else {
        return Ok(None);
    };
    let mut totals = vec![0.0; ends.len()];
    for (piece, sum) in pieces.iter().zip(sums) {
        totals[piece.user] += sum;
    }
    Ok(Some(totals))
}

/// Longest jump of each user given cumulative `ends`, or `None` if the rows do not qualify (see
/// the module docs).
pub fn maximum_distance_try_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    ends: &[usize],
) -> Result<Option<Vec<f64>>, String> {
    validate(latitudes, longitudes, timestamps, ends)?;
    let pieces = jump_pieces(ends);
    let Some(maxima) = fold_jumps(latitudes, longitudes, timestamps, &pieces, f64::max) else {
        return Ok(None);
    };
    let mut longest: Vec<f64> = (0..ends.len())
        .map(|user| {
            if user_range(ends, user).len() < 2 {
                f64::NAN
            } else {
                0.0
            }
        })
        .collect();
    for (piece, max) in pieces.iter().zip(maxima) {
        if piece.to > piece.from {
            longest[piece.user] = longest[piece.user].max(max);
        }
    }
    Ok(Some(longest))
}

/// `(radius_km, is_valid)`, one value per user.
pub type Radii = (Vec<f64>, Vec<bool>);

/// The sum of `values`, added in order; `None` if one is not finite.
fn finite_sum(values: &[f64]) -> Option<f64> {
    let (ok, sum) = values
        .iter()
        .fold((true, 0.0), |(ok, sum), &v| (ok & v.is_finite(), sum + v));
    ok.then_some(sum)
}

/// Radius of gyration of each user given cumulative `ends`, and whether the user has any row, or
/// `None` if a coordinate is not finite. Time order does not matter.
///
/// Each user's centre of mass is summed in row order, as in the kernels that take checked rows:
/// for a user who barely moves, the radius is no larger than the rounding of that sum, so adding
/// it up in pieces would change the result. Only the squared distances are added piece by piece.
pub fn radius_of_gyration_try_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    ends: &[usize],
) -> Result<Option<Radii>, String> {
    validate_coord_ends(latitudes, longitudes, ends)?;

    // 1. The centre of mass of each user. A long user's two columns are summed side by side.
    let centres: Option<Vec<Centre>> = (0..ends.len())
        .into_par_iter()
        .map(|user| {
            let rows = user_range(ends, user);
            let n = rows.len();
            let (lats, lngs) = (&latitudes[rows.clone()], &longitudes[rows]);
            let (lat, lng) = if n > PIECE {
                rayon::join(|| finite_sum(lats), || finite_sum(lngs))
            } else {
                (finite_sum(lats), finite_sum(lngs))
            };
            Some(Centre::from_sums(lat?, lng?, n))
        })
        .collect();
    let Some(centres) = centres else {
        return Ok(None);
    };
    let pieces: Vec<(usize, usize, usize)> = (0..ends.len())
        .flat_map(|user| {
            let rows = user_range(ends, user);
            rows.clone()
                .step_by(PIECE)
                .map(move |from| (user, from, rows.end.min(from + PIECE)))
        })
        .collect();

    // 2. The squared distances to it.
    let squares: Vec<f64> = pieces
        .par_iter()
        .map(|&(user, from, to)| {
            centres[user].sum_squared_distances(&latitudes[from..to], &longitudes[from..to])
        })
        .collect();
    let mut total_squares = vec![0.0; ends.len()];
    for (&(user, _, _), square) in pieces.iter().zip(squares) {
        total_squares[user] += square;
    }

    Ok(Some(
        total_squares
            .iter()
            .enumerate()
            .map(|(user, &square)| {
                let n = user_range(ends, user).len();
                if n == 0 {
                    (0.0, false)
                } else {
                    ((square / n as f64).sqrt(), true)
                }
            })
            .unzip(),
    ))
}

/// [`mean_square_displacement_indexed_impl`] for rows grouped by user, with `ends` marking where
/// each user stops: `None` if time goes backwards within a user or a timestamp is null.
///
/// `timestamps` are read as `ticks_per_second` (1, 10³, 10⁶ or 10⁹) Unix ticks and compared to
/// the whole millisecond, rounded down. Rows with a null or non-finite coordinate are skipped.
/// Besides the order check, each user costs a binary search, not a pass over their rows.
///
/// [`mean_square_displacement_indexed_impl`]:
///     crate::measures::collective::square_displacement::mean_square_displacement_indexed_impl
pub fn mean_square_displacement_try_presorted_impl(
    latitudes: &[f64],
    longitudes: &[f64],
    timestamps: &[i64],
    ticks_per_second: i64,
    ends: &[usize],
    delta_s: f64,
    valid_rows: Option<&[bool]>,
) -> Result<Option<f64>, String> {
    validate(latitudes, longitudes, timestamps, ends)?;
    validate_mask(valid_rows, latitudes.len(), "coordinates")?;
    if ![1, 1_000, 1_000_000, 1_000_000_000].contains(&ticks_per_second) {
        return Err("ticks_per_second must be 1, 1e3, 1e6 or 1e9".to_string());
    }

    // Nulls sort first, so one that is in order is at the start of a user.
    let ordered = jump_pieces(ends)
        .par_iter()
        .all(|piece| non_decreasing(timestamps, piece.from, piece.to));
    let has_null = (0..ends.len()).any(|user| {
        let rows = user_range(ends, user);
        !rows.is_empty() && timestamps[rows.start] == NULL_SENTINEL
    });
    if !ordered || has_null {
        return Ok(None);
    }

    let seconds = |ticks: i64| {
        let milliseconds = if ticks_per_second == 1 {
            ticks.saturating_mul(1000)
        } else {
            ticks.div_euclid(ticks_per_second / 1000)
        };
        milliseconds as f64 / 1000.0
    };
    let valid = |&row: &usize| is_valid_point(latitudes, longitudes, valid_rows, row);
    let squares: Vec<Option<f64>> = (0..ends.len())
        .into_par_iter()
        .map(|user| {
            let rows = user_range(ends, user);
            let first = rows.clone().find(valid)?;
            let limit = seconds(timestamps[first]) + delta_s;
            let after =
                first + timestamps[first..rows.end].partition_point(|&t| seconds(t) <= limit);
            let last = (first..after).rev().find(valid).unwrap_or(first);
            let distance = haversine_km(
                latitudes[first],
                longitudes[first],
                latitudes[last],
                longitudes[last],
            );
            Some(distance * distance)
        })
        .collect();

    // Added in user order, so the result does not depend on the threads.
    let (mut total, mut count) = (0.0f64, 0usize);
    for square in squares.into_iter().flatten() {
        total += square;
        count += 1;
    }
    Ok(Some(if count == 0 {
        0.0
    } else {
        total / count as f64
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measures::collective::square_displacement::mean_square_displacement_indexed_impl;
    use crate::measures::individual::jump_lengths::jump_lengths_indexed_impl;
    use crate::measures::individual::maximum_distance::maximum_distance_indexed_impl;
    use crate::measures::individual::radius_of_gyration::radius_of_gyration_grouped_impl;
    use crate::measures::individual::total_distance::total_distance_indexed_impl;

    /// Latitudes, longitudes, timestamps and ends for users of the given lengths. Time restarts
    /// with each user.
    fn rows(lengths: &[usize]) -> (Vec<f64>, Vec<f64>, Vec<i64>, Vec<usize>) {
        let (mut lats, mut lngs, mut times, mut ends) =
            (Vec::new(), Vec::new(), Vec::new(), vec![]);
        for &length in lengths {
            for i in 0..length {
                let row = lats.len() as f64;
                lats.push(40.0 + (row * 0.013).sin());
                lngs.push(116.0 + (row * 0.007).cos());
                times.push(i as i64 / 3);
            }
            ends.push(lats.len());
        }
        (lats, lngs, times, ends)
    }

    /// Lengths around the block and piece boundaries, with empty and single-point users.
    const LENGTHS: [usize; 12] = [
        0,
        1,
        2,
        3,
        BLOCK,
        BLOCK + 1,
        BLOCK + 2,
        PIECE,
        PIECE + 1,
        PIECE + 2,
        0,
        2 * PIECE + 77,
    ];

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= 1e-9 * e.abs() || (a.is_nan() && e.is_nan()),
                "{a} != {e}"
            );
        }
    }

    #[test]
    fn agrees_with_the_kernels_that_take_checked_rows() {
        let (lats, lngs, times, ends) = rows(&LENGTHS);

        // The kernels that take checked rows, reading the same rows through an index.
        let indices: Vec<usize> = (0..lats.len()).collect();
        let wide = |values: &[usize]| -> Vec<u64> { values.iter().map(|&v| v as u64).collect() };
        let codes: Vec<u32> = ends
            .iter()
            .enumerate()
            .flat_map(|(user, &end)| {
                let start = if user == 0 { 0 } else { ends[user - 1] };
                std::iter::repeat_n(user as u32, end - start)
            })
            .collect();

        let jumps = jump_lengths_try_presorted_impl(&lats, &lngs, &times, &ends)
            .unwrap()
            .unwrap();
        let expected =
            jump_lengths_indexed_impl(&lats, &lngs, &wide(&indices), &wide(&ends), None).unwrap();
        assert_eq!(jumps.0, expected.0);
        assert_eq!(jumps.1, expected.1);
        assert_close(&jumps.2, &expected.2);

        let totals = total_distance_try_presorted_impl(&lats, &lngs, &times, &ends)
            .unwrap()
            .unwrap();
        let expected = total_distance_indexed_impl(&lats, &lngs, &indices, &ends, None);
        assert_close(&totals, &expected.unwrap());

        let longest = maximum_distance_try_presorted_impl(&lats, &lngs, &times, &ends)
            .unwrap()
            .unwrap();
        let expected = maximum_distance_indexed_impl(&lats, &lngs, &indices, &ends, None);
        assert_close(&longest, &expected.unwrap());

        let (radii, validity) = radius_of_gyration_try_presorted_impl(&lats, &lngs, &ends)
            .unwrap()
            .unwrap();
        let expected =
            radius_of_gyration_grouped_impl(&lats, &lngs, Some(&codes), ends.len(), None).unwrap();
        assert_close(&radii, &expected.0);
        assert_eq!(validity, expected.1);
    }

    /// Which of the four kernels accept the rows.
    fn accepted(lats: &[f64], lngs: &[f64], times: &[i64], ends: &[usize]) -> [bool; 4] {
        [
            jump_lengths_try_presorted_impl(lats, lngs, times, ends)
                .unwrap()
                .is_some(),
            total_distance_try_presorted_impl(lats, lngs, times, ends)
                .unwrap()
                .is_some(),
            maximum_distance_try_presorted_impl(lats, lngs, times, ends)
                .unwrap()
                .is_some(),
            radius_of_gyration_try_presorted_impl(lats, lngs, ends)
                .unwrap()
                .is_some(),
        ]
    }

    #[test]
    fn rejects_a_coordinate_that_is_not_finite_wherever_it_is() {
        let lengths = [1, 2, BLOCK + 2, PIECE + 2, 1];
        let (lats, lngs, times, ends) = rows(&lengths);
        let n = lats.len();
        // Single-point users, both rows of a short one, and around a block and a piece end.
        let big = 3 + BLOCK + 2;
        for row in [
            0,
            1,
            2,
            3,
            3 + BLOCK,
            3 + BLOCK + 1,
            big + PIECE,
            big + PIECE + 1,
            n - 1,
        ] {
            for value in [f64::NAN, f64::INFINITY] {
                let mut bad = lats.clone();
                bad[row] = value;
                assert_eq!(accepted(&bad, &lngs, &times, &ends), [false; 4], "{row}");
                let mut bad = lngs.clone();
                bad[row] = value;
                assert_eq!(accepted(&lats, &bad, &times, &ends), [false; 4], "{row}");
            }
        }
    }

    #[test]
    fn rejects_time_going_backwards_within_a_user_only() {
        let (lats, lngs, times, ends) = rows(&[5, BLOCK + 3, PIECE + 3]);
        // `rows` restarts time with each user, which is allowed.
        assert_eq!(accepted(&lats, &lngs, &times, &ends), [true; 4]);
        for row in [
            1,
            4,
            5 + BLOCK,
            5 + BLOCK + 1,
            BLOCK + 8 + PIECE,
            BLOCK + 8 + PIECE + 1,
        ] {
            let mut bad = times.clone();
            bad[row] = bad[row - 1] - 1;
            // Radius of gyration does not depend on order.
            assert_eq!(
                accepted(&lats, &lngs, &bad, &ends),
                [false, false, false, true],
                "{row}"
            );
        }
    }

    #[test]
    fn rejects_columns_and_ends_that_do_not_match() {
        let (lats, lngs, times, _) = rows(&[3]);
        assert!(jump_lengths_try_presorted_impl(&lats, &lngs[1..], &times, &[3]).is_err());
        assert!(total_distance_try_presorted_impl(&lats, &lngs, &times[1..], &[3]).is_err());
        assert!(maximum_distance_try_presorted_impl(&lats, &lngs, &times, &[4]).is_err());
        assert!(radius_of_gyration_try_presorted_impl(&lats, &lngs, &[2, 1]).is_err());
    }

    #[test]
    fn radius_of_gyration_of_a_long_user_who_barely_moves() {
        // Centimetres of spread: the radius is as small as the rounding of the centre of mass.
        let n = 17 * PIECE + 5;
        let lats: Vec<f64> = (0..n)
            .map(|row| 39.984094 + 9e-8 * (row as f64 * 0.7).sin())
            .collect();
        let lngs: Vec<f64> = (0..n)
            .map(|row| 116.319236 + 9e-8 * (row as f64 * 1.3).cos())
            .collect();
        for ends in [vec![n], vec![3, 2 * PIECE + 7, n]] {
            let (radii, _) = radius_of_gyration_try_presorted_impl(&lats, &lngs, &ends)
                .unwrap()
                .unwrap();
            let mut start = 0;
            let codes: Vec<u32> = ends
                .iter()
                .enumerate()
                .flat_map(|(user, &end)| {
                    let length = end - std::mem::replace(&mut start, end);
                    std::iter::repeat_n(user as u32, length)
                })
                .collect();
            let expected =
                radius_of_gyration_grouped_impl(&lats, &lngs, Some(&codes), ends.len(), None);
            assert_close(&radii, &expected.unwrap().0);
        }
    }

    #[test]
    fn mean_square_displacement_agrees_with_the_indexed_kernel() {
        let (mut lats, lngs, seconds, ends) = rows(&[0, 1, 2, 500, PIECE + 2, 3, 40]);
        // Users without a first point, without any point and with gaps inside the window.
        for row in [0, 1, 3, 4, 200, 201, 250] {
            lats[row] = f64::NAN;
        }
        let mut valid = vec![true; lats.len()];
        valid[20] = false;
        let n = lats.len();
        let indices: Vec<usize> = (0..n).collect();
        for ticks_per_second in [1, 1_000, 1_000_000, 1_000_000_000] {
            // Before 1970 too, where rounding towards zero would differ.
            let times: Vec<i64> = seconds
                .iter()
                .map(|&t| (t - 50) * ticks_per_second + ticks_per_second / 3)
                .collect();
            let times_s: Vec<f64> = times
                .iter()
                .map(|&t| {
                    let ms = (t as i128 * 1000).div_euclid(ticks_per_second as i128);
                    ms as f64 / 1000.0
                })
                .collect();
            for delta_s in [-1.0, 0.0, 1.0, 100.0, 1e9, f64::NAN] {
                let expected = mean_square_displacement_indexed_impl(
                    &lats,
                    &lngs,
                    &times_s,
                    &indices,
                    &ends,
                    delta_s,
                    Some(&valid),
                )
                .unwrap();
                let actual = mean_square_displacement_try_presorted_impl(
                    &lats,
                    &lngs,
                    &times,
                    ticks_per_second,
                    &ends,
                    delta_s,
                    Some(&valid),
                )
                .unwrap();
                assert_eq!(actual, Some(expected), "{ticks_per_second} {delta_s}");
            }
        }
    }

    #[test]
    fn mean_square_displacement_rejects_disorder_null_times_and_bad_input() {
        let (lats, lngs, times, ends) = rows(&[3, PIECE + 3]);
        let run = |times: &[i64], ends: &[usize], ticks| {
            mean_square_displacement_try_presorted_impl(&lats, &lngs, times, ticks, ends, 1.0, None)
        };
        assert!(run(&times, &ends, 1).unwrap().is_some());
        for row in [2, 3 + PIECE + 1] {
            let mut bad = times.clone();
            bad[row] = -1;
            assert_eq!(run(&bad, &ends, 1).unwrap(), None);
        }
        let mut null = times.clone();
        null[3] = NULL_SENTINEL;
        assert_eq!(run(&null, &ends, 1).unwrap(), None);
        assert!(run(&times, &ends, 60).is_err());
        assert!(run(&times[1..], &ends, 1).is_err());
        assert_eq!(
            mean_square_displacement_try_presorted_impl(&[], &[], &[], 1, &[], 1.0, None).unwrap(),
            Some(0.0)
        );
    }
}
