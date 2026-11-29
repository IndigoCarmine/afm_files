//! Method B (port of `afmdb/ringmethods/b.py`).

use crate::grid::Grid;
use crate::types::MethodResult;

/// Settings (`RingParams` of b.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    pub d_min_nm: f64,
    pub d_max_nm: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self { d_min_nm: 6.0, d_max_nm: 40.0 }
    }
}

/// `b.detect_rings(fused, nm_per_px, params)` (B does its own preprocessing).
pub fn detect(fused: &Grid, nm_per_px: f64, p: &Params) -> MethodResult {
    let _ = (fused, nm_per_px, p);
    todo!("method B")
}
