# Changelog

## 0.4.0

45 public items that the `fastmob` package did not call were removed (listed below). Several results and
error cases differ too, and some calls need a type written out: the timed kernels and a few others became generic, so the compiler can no
longer infer the type of an empty literal or of a `collect()` passed straight in, as in
`waiting_times_impl(&[], &[])` or `real_entropy_users(ids.collect(), ranges, false)`.

The minimum Rust version is 1.94. 1.90 was declared before, but the `h3o` dependency does not compile on it.

### Removed

Each had a counterpart that is kept, or was a step only its own tests used.

Per-user measures (`measures::individual`):

- Kernels over `(start, end)` ranges and over presorted rows: `jump_lengths_presorted_impl`,
  `write_jump_lengths_presorted_range`, `total_distance_impl`, `total_distance_presorted_impl`,
  `maximum_distance_impl`, `maximum_distance_ranges_impl`, `radius_of_gyration_presorted_impl`,
  `rog_for_presorted_slices`, `rog_for_indexed_slice`, `max_distance_from_point_impl`,
  `k_radius_of_gyration_impl`, `home_location_impl`, `number_of_visits_impl`,
  `number_of_locations_impl`. Use the `_try_presorted` kernels (`try_presorted`), the `_from_ends`
  ones, or the `_indexed` ones.
- `radius_of_gyration_indexed_impl` and `number_of_visits_indexed_impl`: use
  `radius_of_gyration_grouped_impl` and `number_of_visits_grouped_impl`, which take the user of each row.
- `location_frequency_indexed_impl`, `location_frequency_indexed_with_row_validity_impl` and
  `recency_rank_indexed_impl`: use the `_values` functions.
- `compute_daily_motifs_indexed`, `_presorted`, `_indexed_joined` and `_presorted_joined`: use the
  `_with_options` functions with `DailyMotifOptions::default()`.
- `canonical_adjacency_form`, `canonical_adjacency_form_internal`, `k_radius_of_gyration_km`,
  `presorted_ranges_for_u32_codes`, `runs_are_grouped`, `waiting_times_for_range`,
  `waiting_times_seconds` (use `waiting_times_impl`).

Elsewhere:

- `preprocessing::stay_locations_rs`, an older stay detector (use `preprocessing::stay_locations`),
  and `preprocessing::simplify::corridor::farthest_feasible_index`.
- `social::co_presence_network::contact_graph_metrics` and `ContactGraphMetrics`: call
  `local_clustering_coefficients` and `topological_overlaps`.
- `models`: `model_distance_matrix_impl`, `model_truncated_power_law_samples`, `gravity_od_row_impl`
  (use `gravity_od_row_seq`, which returns running sums).
- `measures`: `time_bin_matrix_jsd_impl`, `square_displacement_km2`.
- `utils`: `adjacent_haversine_distances_km` (use `adjacent_haversine_distances_into_km`),
  `adjacent_haversine_sum_km`, `adjacent_haversine_max_km`, `unproject_local_planar_km`,
  `validate_coord_ranges`, `debug_assert_disjoint_ranges`.

### Memory safety

- `filter_trajectory_indexed_impl` and the other indexed segment and keep-mask functions could
  write out of bounds (segfault) for an index past the end, and raced on a repeated index.
- The range-based `*_trajectory_impl` functions gave two threads the same rows when ranges
  overlapped; only debug builds checked.
- The co-location time index was unsound on 32-bit x86.

### Behaviour changes

Input checks:

- Overlapping or out-of-bounds ranges now panic in release builds too.
- Indexed functions reject a `valid_rows` mask that does not have one entry per row: an error
  where they return a `Result`, a panic otherwise.
- A row index listed twice in the indexed segment and keep-mask functions gets an unspecified
  value in release builds (debug builds panic).
- `h3_connected_components` words the mask-length error like the other functions.
- The `k_radius_of_gyration*` functions return an error for `k == 0` instead of a radius of 0.
- `fit_visitation_law_impl` also returns the smallest and largest `rf` it used:
  `(eta, mu, r2, rf_min, rf_max)`.
- The EPR, Ditras, GeoSim and STS-EPR simulators return an error for a starting location that is not a row of the
  locations, instead of clamping it to the first or last one.
- `markov_fit_indexed` returns an error for ends that are reversed or past the indices, instead of panicking.

Entropy:

- Real entropy, and the predictability derived from it, now follow the Kontoyiannis estimator: a
  repeat has to occur entirely before the position it is counted at, and the last symbol is read.
  Before, `[0, 0, 0, 0]` and `[0, 0, 0, 1]` both gave 1.14; they give 1.00 and 1.33. Most values
  rise by a few percent. scikit-mobility differs where the stretch at a position reaches the end
  of the data: it always treats it as a repeat.

Simplification:

- `max_distance` keeps every dropped point within its tolerance. It measured from a point after the
  one it kept, so it could drop points well beyond it; it now keeps more points.

Home detection:

- With `start_night < end_night` the night window now covers only those hours: 1 to 5 means
  01:00-05:00. Before, it covered the whole day.
- `start_night == end_night` is now an error.

Privacy:

- The `HomeWork` attack uses each user's two **most** visited locations, ties going to the
  smallest cell centre. It used the two least visited ones, as scikit-mobility does.

Simplification:

- Chan-Chin and Imai-Iri only accept a segment if every point it
  skips is within the tolerance. Results change wherever a point was out of bounds: more points
  are kept. Moving traces can take up to about 2.5 times as long as in 0.3.0; long stops are
  faster than in 0.3.0.

Other results:

- A seeded GeoSim run produces different output: move times and move choices now come from
  separate random streams.
- `expand_trajectory` ends each run of imputed points at midnight, so a gap spanning several
  days yields one run per day.
- Cubic-spline interpolation computes the second derivatives correctly. It applied half the
  curvature and left a kink at every point, so inserted points change.

### Fixes

- `daily_activity_percentages` counts a stay of almost 24 hours once, not twice, in the bin it
  starts and ends in.
- `gravity_matrix_impl` returns an empty matrix for no locations instead of panicking.

### Added

- `DailyMotifOptions::carry_over_previous_night` (off by default) and the
  `compute_daily_motifs_*_with_options` functions, to start a day where the previous night was
  spent.
- Kernels that read rows already grouped by user without an index: the `measures::individual::try_presorted`
  module (jump lengths, total and maximum distance, radius of gyration, mean square
  displacement), which return `None` when a coordinate is not finite or time goes backwards, and
  `uncorrelated_entropy_presorted_impl`.
- Kernels that take one user code per row, for rows in any order:
  `radius_of_gyration_grouped_impl` and `number_of_visits_grouped_impl`.
- `string_run_boundaries` and `grouped_string_run_boundaries`: the runs of equal values of a
  string column, from its offsets and data.
- `network::segment_search`: `project_onto_segment` and `SegmentIndex`, a packed R-tree that
  finds the straight road segments within a radius of a point, exactly as measuring every
  segment does.

### Performance

- The kernels that take times (waiting times, k-radius of gyration, mean square displacement,
  interpolation, position queries, smoothing, simplification, the speed and outlier filters and
  stay locations) are generic over `Timestamp`, so an `i64` millisecond column is read where it
  is. `f64` seconds work as before. `Timestamp` moved to `utils::timestamp` and is still exported
  from `preprocessing::segment`.
- `diversity_users`, `real_entropy_users`, `trajectory_predictability_batch`,
  `visitation_distances_km`, `batch_distance_geometry_signatures` and `cluster_shape_signatures`
  accept borrowed columns as well as owned ones.
- New `measures::fitting::distance_distribution`: the maximum-likelihood search for distance
  distributions, with a vectorised logarithm (`fearless_simd`) and individual values summed on
  several threads.
- Location frequency, frequency and recency rank, number of locations, home location, k-radius of
  gyration and the individual mobility network no longer hash every user into a table sized for
  every row: a long user whose coordinates are mostly distinct, as in a GPS trace, is grouped by
  sorting, on several threads, and the output columns of long users are built in parallel. The
  results are the same. Where users revisit only a few places they can take up to about 2 ms per
  million rows longer than before.
- Douglas-Peucker, Chan-Chin and Imai-Iri use several threads within one long trajectory: the
  two sides of a split and the two walks run side by side, and the paths of the corridor methods
  are followed from several starts at once. The kept points are the same.
- Interpolation counts the added points first and writes straight into the output columns, long
  users in pieces on several threads (a random walk takes each user whole). The points are the
  same.
- The Kalman smoother runs one covariance recursion for both axes and writes its result straight
  into the output columns. Long trajectories smooth about four times faster; the values are the
  same.
- Real entropy and predictability read each sequence once into a suffix automaton instead of
  comparing every pair of positions, so they take linear instead of quadratic time. (What they
  return changed; see Behaviour changes.)
- `radius_of_gyration_try_presorted_impl` measures distances with NumKong's SIMD Haversine (feature
  `numkong`); latitudes past 90 degrees or longitudes past 360 keep the scalar formula. Each
  user's centre of mass is still summed in row order, so that the radius of a user who barely
  moves does not change.
