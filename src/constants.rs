//! Values that more than one module needs.

/// `i64` value that marks a missing timestamp or id (the Python layer fills nulls with it).
pub(crate) const NULL_SENTINEL: i64 = i64::MIN;

pub(crate) const SECONDS_PER_HOUR: f64 = 3600.0;

pub(crate) const MINUTES_PER_DAY: usize = 24 * 60;

/// Gravity rejection-sampling attempts before the DITRAS and STS-EPR models fall back to
/// listing every allowed destination.
pub(crate) const GRAVITY_REJECTION_ATTEMPTS: usize = 16;
