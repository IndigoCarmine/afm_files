//! Method S: shape fit of the rim ridge, circle + harmonic distortion (port of `afmdb/ring_shape.py`,
//! `method="image"`).

use crate::grid::Grid;
use crate::types::{FinalRing, ShapeFit};

/// Settings (`ShapeParams` of ring_shape.py, same defaults).
#[derive(Clone, Debug)]
pub struct ShapeParams {
    pub n_max: usize,
    /// PSF σ (px) of the smoothing already applied to the image
    pub psf_px: Option<f64>,
}

impl Default for ShapeParams {
    fn default() -> Self {
        Self { n_max: 4, psf_px: None }
    }
}

/// Fit every ring (with its neighbours drawn from the previous sweep). `img` is the image the rings were
/// measured on (`res.z`, the smoothed fused height), `sigma` its noise σ. Returns one entry per ring
/// (`None` when the fit failed; the ring then stays a circle).
pub fn refine(rings: &[FinalRing], img: &Grid, nm_per_px: f64, sigma: f64, p: &ShapeParams) -> Vec<Option<ShapeFit>> {
    let _ = (rings, img, nm_per_px, sigma, p);
    todo!("shape::refine")
}
