//! Method F (port of `afmdb/ringmethods/f.py`).

use crate::front::Front;
use crate::types::MethodResult;

/// Settings (`RingParams` of f.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    pub smooth_nm: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self { d_min_nm: 6.0, d_max_nm: 40.0, smooth_nm: 1.0 }
    }
}

/// `f.detect_rings_prepared(pre, params)`.
pub fn detect_prepared(front: &Front, p: &Params) -> MethodResult {
    let _ = (front, p);
    todo!("method F")
}
