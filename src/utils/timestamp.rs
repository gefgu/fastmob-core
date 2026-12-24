//! Times as the kernels read them: straight from the caller's column, never converted into a
//! new one first.

use crate::constants::NULL_SENTINEL;

/// A timestamp column a kernel can read without converting it first: `f64` seconds or `i64`
/// milliseconds.
pub trait Timestamp: Copy + Send + Sync {
    /// `self - earlier`, in seconds.
    fn seconds_since(self, earlier: Self) -> f64;
    /// The timestamp in seconds since the epoch.
    fn to_seconds(self) -> f64;
    /// `false` for a null timestamp: NaN/infinite seconds, or the millisecond null sentinel.
    fn is_usable(self) -> bool;
}

impl Timestamp for f64 {
    fn seconds_since(self, earlier: Self) -> f64 {
        self - earlier
    }
    fn to_seconds(self) -> f64 {
        self
    }
    fn is_usable(self) -> bool {
        self.is_finite()
    }
}

/// The `i64` value that marks a null timestamp.
pub const NULL_TIMESTAMP_MS: i64 = NULL_SENTINEL;

impl Timestamp for i64 {
    fn seconds_since(self, earlier: Self) -> f64 {
        // A null gives NaN, like a null in the seconds representation: no comparison holds.
        if self == NULL_TIMESTAMP_MS || earlier == NULL_TIMESTAMP_MS {
            return f64::NAN;
        }
        self.saturating_sub(earlier) as f64 / 1000.0
    }
    fn to_seconds(self) -> f64 {
        if self == NULL_TIMESTAMP_MS {
            return f64::NAN;
        }
        self as f64 / 1000.0
    }
    fn is_usable(self) -> bool {
        self != NULL_TIMESTAMP_MS
    }
}
