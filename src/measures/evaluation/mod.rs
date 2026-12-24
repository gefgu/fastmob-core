//! Comparisons between two datasets, e.g. real against generated.

pub mod cpc;
pub mod jsd;
pub mod kl_divergence;
#[cfg(feature = "stvd-emd")]
pub mod stvd_candidate_graph;
#[cfg(feature = "stvd-emd")]
pub mod stvd_emd;
#[cfg(feature = "stvd-emd")]
pub mod stvd_sparse_sinkhorn;
pub mod wasserstein;
