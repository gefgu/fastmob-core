//! Behaviour tests of the public kernels. Expected values are computed by hand or by the
//! brute-force references in the modules, never taken from the kernels themselves.
//!
//! One test binary, so that the crate is linked only once.

mod cleaning;
mod collective;
mod common;
mod entropy;
mod fitting;
mod flows;
mod grouping;
mod helpers;
mod hierarchy;
mod individual;
mod interpolate;
mod markov_diary;
mod millisecond_times;
mod motifs;
mod next_location;
mod privacy;
mod road;
mod simplify;
mod simulation;
mod smooth;
mod stays;
mod time_ordering;
mod trajectory_distance;
