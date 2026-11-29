//! Multi-scale Hessian ridge measure (`b.py _ridge_single`, `ridge_map`, `_ridge_noise_scale`).

use crate::grid::{Grid, Mode};
use crate::ndimage::gaussian::{convolve_x, convolve_y, gaussian_filter, gaussian_kernel1d};
use crate::stats::percentile;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Mutex;

/// `ndimage.gaussian_filter(g, sigma, order=(oy, ox), mode, truncate)` (axis 0 first, as scipy).
fn gauss(g: &Grid, sigma: f64, oy: usize, ox: usize, truncate: f64, mode: Mode) -> Grid {
    let r = (truncate * sigma + 0.5) as usize;
    let a = convolve_y(g, &gaussian_kernel1d(sigma, oy, r), mode);
    convolve_x(&a, &gaussian_kernel1d(sigma, ox, r), mode)
}

/// `skimage.feature.hessian_matrix(img, sigma, order="rc", mode, use_gaussian_derivatives=True)` →
/// (Hrr, Hrc, Hcc): two first-derivative Gaussian filters of σ/√2 (truncate 8 if σ > 1, else 100).
pub fn hessian_matrix(img: &Grid, sigma: f64, mode: Mode) -> (Grid, Grid, Grid) {
    let truncate = if sigma > 1.0 { 8.0 } else { 100.0 };
    let s = (1.0 / 2f64.sqrt()) * sigma;
    let gr = gauss(img, s, 1, 0, truncate, mode);
    let gc = gauss(img, s, 0, 1, truncate, mode);
    let hrr = gauss(&gr, s, 1, 0, truncate, mode);
    let hrc = gauss(&gr, s, 0, 1, truncate, mode);
    let hcc = gauss(&gc, s, 0, 1, truncate, mode);
    (hrr, hrc, hcc)
}

/// `hessian_matrix_eigvals` for 2-D: (l1, l2) with l1 ≥ l2.
#[inline]
pub fn eigvals(m00: f64, m01: f64, m11: f64) -> (f64, f64) {
    let t = (m00 + m11) / 2.0;
    let h = (m01 * m01 + ((m00 - m11) / 2.0).powi(2)).sqrt();
    (t + h, t - h)
}

/// `_ridge_single`: `s²·max(0, −λ2 − α|λ1|)`.
fn ridge_single(img: &Grid, s: f64, alpha: f64) -> Grid {
    let (hrr, hrc, hcc) = hessian_matrix(img, s, Mode::Reflect);
    let mut out = Grid::new(img.w, img.h);
    for i in 0..out.data.len() {
        let (l1, l2) = eigvals(hrr.data[i], hrc.data[i], hcc.data[i]);
        out.data[i] = s * s * (-l2 - alpha * l1.abs()).max(0.0);
    }
    out
}

/// `ridge_map(img, sigmas_px, alpha)`: the maximum over the scales.
pub fn ridge_map(img: &Grid, sigmas: &[f64], alpha: f64) -> Grid {
    let maps: Vec<Grid> = sigmas
        .par_iter()
        .map(|&s| ridge_single(img, s, alpha))
        .collect();
    let mut out = Grid::new(img.w, img.h);
    for m in &maps {
        for (o, &v) in out.data.iter_mut().zip(&m.data) {
            // np.maximum
            if v > *o || v.is_nan() {
                *o = v;
            }
        }
    }
    out
}

type NoiseKey = (Vec<i64>, i64, i64);

static NOISE_CACHE: Mutex<Option<HashMap<NoiseKey, f64>>> = Mutex::new(None);

fn key3(v: f64) -> i64 {
    (v * 1000.0).round() as i64
}

/// `_ridge_noise_scale(sigmas_px, alpha, smooth_px)`: 95th percentile of the ridge measure of unit white noise
/// (160 × 160 from `default_rng(12345)`, reproduced by [`super::nprand`], smoothed as the image, 16 px border
/// dropped). Cached per (scales, α, smoothing).
pub fn ridge_noise_scale(sigmas: &[f64], alpha: f64, smooth_px: f64) -> f64 {
    let key = (
        sigmas.iter().map(|&s| key3(s)).collect::<Vec<_>>(),
        key3(alpha),
        key3(smooth_px),
    );
    if let Some(v) = NOISE_CACHE
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&key).copied())
    {
        return v;
    }
    let mut n = Grid::from_vec(160, 160, super::nprand::standard_normal(12345, 160 * 160));
    if smooth_px >= 0.4 {
        n = gaussian_filter(&n, smooth_px, Mode::Reflect);
    }
    let r = ridge_map(&n, sigmas, alpha);
    let inner: Vec<f64> = (16..144)
        .flat_map(|y| (16..144).map(move |x| (x, y)))
        .map(|(x, y)| r.get(x, y))
        .collect();
    let v = percentile(&inner, 95.0);
    NOISE_CACHE
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(key, v);
    v
}
