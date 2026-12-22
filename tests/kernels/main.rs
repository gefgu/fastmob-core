//! Behaviour tests of the public kernels. Expected values are computed by hand or by the
//! brute-force references in the modules, never taken from the kernels themselves.
//!
//! One test binary, so that the crate is linked only once.

mod collective;
mod common;
mod entropy;
mod helpers;
mod hierarchy;
mod individual;
mod interpolate;
mod privacy;
mod smooth;
mod time_ordering;
mod trajectory_distance;
