//! Distances behind the visitation law: from each visitor's home to the location visited.

use rayon::prelude::*;

use crate::utils::haversine::haversine_km;

/// Distance in km from `home[i]` to `location[i]`, for every `i`.
pub fn visitation_distances_km(
    home_latitudes: impl AsRef<[f64]>,
    home_longitudes: impl AsRef<[f64]>,
    location_latitudes: impl AsRef<[f64]>,
    location_longitudes: impl AsRef<[f64]>,
) -> Result<Vec<f64>, String> {
    let (home_latitudes, home_longitudes) = (home_latitudes.as_ref(), home_longitudes.as_ref());
    let location_latitudes = location_latitudes.as_ref();
    let location_longitudes = location_longitudes.as_ref();
    if home_latitudes.len() != home_longitudes.len() {
        return Err("home_latitudes and home_longitudes must have the same length".to_string());
    }
    if location_latitudes.len() != location_longitudes.len() {
        return Err(
            "location_latitudes and location_longitudes must have the same length".to_string(),
        );
    }
    if home_latitudes.len() != location_latitudes.len() {
        return Err("home and location coordinate arrays must have the same length".to_string());
    }

    Ok((0..home_latitudes.len())
        .into_par_iter()
        .map(|idx| {
            haversine_km(
                home_latitudes[idx],
                home_longitudes[idx],
                location_latitudes[idx],
                location_longitudes[idx],
            )
        })
        .collect())
}
