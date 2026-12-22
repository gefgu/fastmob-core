//! Triplegs, trips and tours.

use fastmob_core::hierarchy::trips::*;

use crate::common::{KM_PER_DEGREE, close_all};

#[test]
fn tripleg_length_goes_to_the_segment_of_the_later_point_except_on_arrival_at_a_stop() {
    let users = [0, 0, 0, 0, 0, 1, 1];
    let segments = [1, 1, 2, 2, 3, 7, 7];
    let stop = [false, false, true, true, false, false, false];
    let lats = [0.0, 1.0, 3.0, 4.0, 6.0, 50.0, 52.0];
    let lngs = [0.0; 7];
    let result = tripleg_lengths_attributed_impl(&users, &segments, &stop, &lats, &lngs).unwrap();
    assert_eq!(result.uid_codes, [0, 0, 0, 1]);
    assert_eq!(result.segment_ids, [1, 2, 3, 7]);
    // Arriving at the stop (2 degrees) counts for segment 1.
    let degrees = [3.0, 1.0, 2.0, 2.0];
    close_all(&result.lengths_km, &degrees.map(|d| d * KM_PER_DEGREE));
    assert!(tripleg_lengths_attributed_impl(&users, &segments, &stop, &lats, &[]).is_err());
}

#[test]
fn trips_collect_the_triplegs_between_activities() {
    // User 0: home, two legs through a short wait, work, one leg, shop, one leg with no arrival.
    // User 1: a leg before any activity.
    let users = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1];
    let kind = [0, 1, 0, 1, 0, 1, 0, 1, 1, 0];
    let activity = [
        true, false, false, false, true, false, true, false, false, true,
    ];
    let staypoints = [10, -1, 11, -1, 12, -1, 13, -1, -1, 20];
    let triplegs = [-1, 100, -1, 101, -1, 102, -1, 103, 200, -1];
    let started = [0, 10, 20, 30, 40, 50, 60, 70, 5, 6];
    let finished = [10, 20, 30, 40, 50, 60, 70, 80, 6, 9];
    let trips = trips_from_timeline_impl(
        &users,
        &kind,
        &activity,
        &staypoints,
        &triplegs,
        &started,
        &finished,
    )
    .unwrap();
    assert_eq!(trips.uid_codes, [0, 0, 0, 1]);
    assert_eq!(trips.started_at_us, [10, 50, 70, 5]);
    assert_eq!(trips.finished_at_us, [40, 60, 80, 6]);
    assert_eq!(trips.origin_staypoint_ids, [10, 12, 13, NULL_I64]);
    assert_eq!(trips.destination_staypoint_ids, [12, 13, NULL_I64, 20]);
    assert_eq!(trips.tripleg_offsets, [0, 2, 3, 4, 5]);
    assert_eq!(trips.tripleg_ids, [100, 101, 102, 103, 200]);
    assert!(
        trips_from_timeline_impl(
            &users,
            &kind,
            &activity,
            &staypoints,
            &triplegs,
            &started,
            &[]
        )
        .is_err()
    );
}

#[test]
fn a_tour_returns_to_its_starting_location() {
    const NONE: i64 = NULL_I64;
    // User 0: 1->2->3->1 is a tour, then 4->5 never returns, then 6->6 alone is a tour.
    // User 1 starts where user 0 did but does not come back; a null origin is skipped.
    let users = [0, 0, 0, 0, 0, 1, 1];
    let ids = [1, 2, 3, 4, 5, 6, 7];
    let started = [10, 20, 30, 40, 50, 60, 70];
    let finished = [11, 21, 31, 41, 51, 61, 71];
    let origin = [1, 2, 3, 4, 6, NONE, 1];
    let destination = [2, 3, 1, 5, 6, 1, 2];
    let tours =
        tours_from_trips_impl(&users, &ids, &started, &finished, &origin, &destination).unwrap();
    assert_eq!(tours.uid_codes, [0, 0]);
    assert_eq!(tours.location_ids, [1, 6]);
    assert_eq!(tours.started_at_us, [10, 50]);
    assert_eq!(tours.finished_at_us, [31, 51]);
    assert_eq!(tours.journey_offsets, [0, 3, 4]);
    assert_eq!(tours.journey_trip_ids, [1, 2, 3, 5]);
    assert!(tours_from_trips_impl(&users, &ids, &started, &finished, &origin, &[]).is_err());
}
