//! Method D (port of `afmdb/ringmethods/d.py`).

use crate::core::preprocess::{preprocess as pre, SigmaKind};
use crate::grid::Grid;
use crate::types::MethodResult;

/// Settings (`RingParams` of d.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    pub smooth_nm: f64,
    pub flatten_rows: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self { d_min_nm: 6.0, d_max_nm: 40.0, smooth_nm: 1.0, flatten_rows: true }
    }
}

/// `d.preprocess` → (smoothed image, σ).
pub fn preprocess(z: &Grid, nm_per_px: f64, p: &Params) -> (Grid, f64) {
    pre(z, nm_per_px, p.smooth_nm, p.flatten_rows, SigmaKind::NeighbourDiff)
}

/// `d.detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)`.
pub fn detect(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> MethodResult {
    let _ = (zs, sigma, nm_per_px, p);
    todo!("method D")
}
