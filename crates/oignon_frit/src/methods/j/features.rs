//! Stage-1 pixel features of method J (j.py `features`, `candidate_mask`).
//!
//! The "closed ring" columns (bilinear samples on circles around the pixel) are computed per pixel; the
//! filter columns (LoG, Hessian, gradient, top-hats, relative height, roughness) are whole-image filters,
//! computed once into [`FeatureMaps`] (stored as float32, which is exactly what the model sees) and read at
//! any pixel set.

use crate::grid::{Grid, Mask, Mode};
use crate::ndimage::gaussian::{
    gaussian_filter, gaussian_filter_order, gaussian_gradient_magnitude, gaussian_laplace,
};
use crate::ndimage::morph::{grey_closing_disk, grey_opening_disk};
use crate::ndimage::rank::uniform_filter;
use crate::ndimage::spline::linear_at;
use crate::stats::{linspace, round_half_even};
use rayon::prelude::*;

pub const RHO_NM: [f64; 8] = [2.5, 3.5, 4.5, 6.0, 7.5, 9.5, 12.0, 15.0];
pub const N_DIR: usize = 12;
pub const LOG_NM: [f64; 5] = [1.5, 2.5, 4.0, 6.0, 9.0];
pub const HESS_NM: [f64; 3] = [1.5, 3.0, 5.0];
pub const BTH_NM: [f64; 5] = [3.0, 5.0, 8.0, 12.0, 16.0];
pub const WTH_NM: [f64; 2] = [3.0, 6.0];
pub const N_FEATURES: usize = 65;
/// columns computed per pixel (closed-ring features and their maxima)
const N_RING_COLS: usize = 4 * RHO_NM.len() + 7;
/// columns read from whole-image filters (all but the trailing `sigma`)
const N_MAP_COLS: usize = N_FEATURES - N_RING_COLS - 1;

fn fmt(v: f64) -> String {
    format!("{v:?}") // Python's str(float): 2.5, 6.0, 12.0
}

/// j.py `feature_names()`.
pub fn feature_names() -> Vec<String> {
    let mut n = vec![];
    for r in RHO_NM {
        let r = fmt(r);
        n.extend([
            format!("cmin_{r}"),
            format!("cq3_{r}"),
            format!("cmean_{r}"),
            format!("out_{r}"),
        ]);
    }
    for s in [
        "cq3_max",
        "cq3_arg_nm",
        "cmin_max",
        "cmean_max",
        "cmean_arg_nm",
        "cq3_max_s",
        "cmin_max_s",
    ] {
        n.push(s.to_string());
    }
    n.extend(LOG_NM.iter().map(|&s| format!("log_{}", fmt(s))));
    for s in HESS_NM {
        n.extend([format!("hl1_{}", fmt(s)), format!("hl2_{}", fmt(s))]);
    }
    n.extend(["grad_1.5".to_string(), "grad_3".to_string()]);
    n.extend(BTH_NM.iter().map(|&r| format!("bth_{}", fmt(r))));
    n.push("bth_5_s".to_string());
    n.extend(WTH_NM.iter().map(|&r| format!("wth_{}", fmt(r))));
    for s in ["rel_15", "rel_40", "std_5", "std_15", "sigma"] {
        n.push(s.to_string());
    }
    n
}

/// Sample offsets of `ndimage.shift(z, (-ρ sin t, -ρ cos t), order=1, mode="nearest")`: the shifted image at
/// (x, y) is `z(x - dx, y - dy)`; returns (dx, dy).
fn shifts(rp: f64, th: &[f64]) -> Vec<(f64, f64)> {
    th.iter().map(|&t| (-rp * t.cos(), -rp * t.sin())).collect()
}

/// `ndimage.shift(z, (dy, dx), order=1, mode="nearest")` at pixel (x, y) = `z(x - dx, y - dy)`. `linear_at` follows
/// scipy's arithmetic bit for bit, so differences that are exactly 0 in Python stay 0 (j.py thresholds them
/// with `> 0`, e.g. at the image edge where the samples clamp onto the same pixel).
#[inline]
fn at(z: &Grid, x: usize, y: usize, d: (f64, f64)) -> f64 {
    linear_at(z, x as f64 - d.0, y as f64 - d.1, Mode::Nearest)
}

/// Precomputed circle offsets for the closed-ring columns.
struct RingOffsets {
    inner: Vec<Vec<(f64, f64)>>,
    outer: Vec<Vec<(f64, f64)>>,
}

impl RingOffsets {
    fn new(f: f64) -> Self {
        let th = linspace(0.0, 2.0 * std::f64::consts::PI, N_DIR, false);
        let th2: Vec<f64> = th.iter().step_by(2).copied().collect();
        let mut inner = vec![];
        let mut outer = vec![];
        for rho in RHO_NM {
            let rp = rho / f;
            inner.push(shifts(rp, &th));
            outer.push(shifts(1.8 * rp, &th2));
        }
        Self { inner, outer }
    }

    /// The first `N_RING_COLS` columns at (x, y) (float64, before the float32 cast).
    fn cols(&self, z: &Grid, x: usize, y: usize, s: f64, out: &mut [f64]) {
        let z0 = z.get(x, y);
        let mut cq3 = [0.0; RHO_NM.len()];
        let mut cmin = [0.0; RHO_NM.len()];
        let mut cmean = [0.0; RHO_NM.len()];
        let mut vals = [0.0; N_DIR];
        for k in 0..RHO_NM.len() {
            for (v, &d) in vals.iter_mut().zip(&self.inner[k]) {
                *v = at(z, x, y, d) - z0;
            }
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            // vs.mean(0): the sorted values summed in order
            let mut sum = 0.0;
            for &v in &vals {
                sum += v;
            }
            let mean = sum / N_DIR as f64;
            let mut osum = 0.0;
            for &d in &self.outer[k] {
                osum += at(z, x, y, d);
            }
            let outer = osum / self.outer[k].len() as f64 - z0;
            out[4 * k] = vals[0];
            out[4 * k + 1] = vals[2];
            out[4 * k + 2] = mean;
            out[4 * k + 3] = mean - outer;
            cmin[k] = vals[0];
            cq3[k] = vals[2];
            cmean[k] = mean;
        }
        let argmax = |a: &[f64]| {
            let mut b = 0;
            for i in 1..a.len() {
                if a[i] > a[b] {
                    b = i;
                }
            }
            b
        };
        let (iq, im, ic) = (argmax(&cq3), argmax(&cmin), argmax(&cmean));
        let o = 4 * RHO_NM.len();
        out[o] = cq3[iq];
        out[o + 1] = RHO_NM[iq];
        out[o + 2] = cmin[im];
        out[o + 3] = cmean[ic];
        out[o + 4] = RHO_NM[ic];
        out[o + 5] = cq3[iq] / s;
        out[o + 6] = cmin[im] / s;
    }
}

/// The whole-image filter columns of `features`, as float32 images.
pub struct FeatureMaps {
    w: usize,
    cols: Vec<Vec<f32>>,
    s: f64,
    off: RingOffsets,
}

fn f32img(g: &Grid) -> Vec<f32> {
    g.data.iter().map(|&v| v as f32).collect()
}

impl FeatureMaps {
    pub fn new(zs: &Grid, sigma: f64, nm_per_px: f64) -> Self {
        let f = nm_per_px;
        let z = zs;
        let s = sigma.max(1e-3);
        let m = Mode::Nearest;
        // job k → its columns (in feature order)
        let n_jobs = LOG_NM.len() + HESS_NM.len() + 2 + BTH_NM.len() + WTH_NM.len() + 1 + 2;
        let parts: Vec<Vec<Vec<f32>>> = (0..n_jobs)
            .into_par_iter()
            .map(|mut k| {
                if k < LOG_NM.len() {
                    let sp = LOG_NM[k] / f;
                    return vec![f32img(&gaussian_laplace(z, sp, m).map(|v| sp * sp * v))];
                }
                k -= LOG_NM.len();
                if k < HESS_NM.len() {
                    let sp = HESS_NM[k] / f;
                    let hxx = gaussian_filter_order(z, sp, 0, 2, m);
                    let hyy = gaussian_filter_order(z, sp, 2, 0, m);
                    let hxy = gaussian_filter_order(z, sp, 1, 1, m);
                    let n = z.data.len();
                    let (mut l1, mut l2) = (Vec::with_capacity(n), Vec::with_capacity(n));
                    for i in 0..n {
                        let (a, b, c) = (hxx.data[i], hyy.data[i], hxy.data[i]);
                        let tr = a + b;
                        let h = (a - b) / 2.0;
                        let det = (h * h + c * c).sqrt();
                        l1.push((sp * sp * (tr / 2.0 + det)) as f32);
                        l2.push((sp * sp * (tr / 2.0 - det)) as f32);
                    }
                    return vec![l1, l2];
                }
                k -= HESS_NM.len();
                if k < 2 {
                    let sn = [1.5, 3.0][k];
                    return vec![f32img(
                        &gaussian_gradient_magnitude(z, sn / f, m).map(|v| v * f),
                    )];
                }
                k -= 2;
                if k < BTH_NM.len() {
                    let b = grey_closing_disk(z, BTH_NM[k] / f, m).sub(z);
                    let mut out = vec![f32img(&b)];
                    if BTH_NM[k] == 5.0 {
                        out.push(b.data.iter().map(|&v| (v / s) as f32).collect());
                    }
                    return out;
                }
                k -= BTH_NM.len();
                if k < WTH_NM.len() {
                    return vec![f32img(&z.sub(&grey_opening_disk(z, WTH_NM[k] / f, m)))];
                }
                k -= WTH_NM.len();
                if k == 0 {
                    let g2 = gaussian_filter(z, 2.0 / f, m);
                    let g15 = gaussian_filter(z, 15.0 / f, m);
                    let g40 = gaussian_filter(z, 40.0 / f, m);
                    return vec![f32img(&g2.sub(&g15)), f32img(&g2.sub(&g40))];
                }
                k -= 1;
                let wn = [5.0, 15.0][k];
                let w = ((round_half_even(2.0 * wn / f) as i64) | 1).max(3) as usize;
                let m1 = uniform_filter(z, w, m);
                let m2 = uniform_filter(&z.map(|v| v * v), w, m);
                vec![f32img(&m2.zip_map(&m1, |b, a| (b - a * a).max(0.0).sqrt()))]
            })
            .collect();
        let mut cols: Vec<Vec<f32>> = parts.into_iter().flatten().collect();
        // the bth job of 5 nm also returned bth_5_s right after bth_5; it comes after all bth columns
        let bth0 = LOG_NM.len() + 2 * HESS_NM.len() + 2;
        let b5s = cols.remove(bth0 + 2);
        cols.insert(bth0 + BTH_NM.len(), b5s);
        assert_eq!(cols.len(), N_MAP_COLS);
        Self {
            w: zs.w,
            cols,
            s,
            off: RingOffsets::new(f),
        }
    }

    /// The 65 features at pixel (x, y) (float32 as j.py returns them).
    pub fn row(&self, z: &Grid, x: usize, y: usize, out: &mut [f32]) {
        let mut rc = [0.0f64; N_RING_COLS];
        self.off.cols(z, x, y, self.s, &mut rc);
        for (o, v) in out.iter_mut().zip(rc) {
            *o = v as f32;
        }
        let i = y * self.w + x;
        for (k, c) in self.cols.iter().enumerate() {
            out[N_RING_COLS + k] = c[i];
        }
        out[N_FEATURES - 1] = self.s as f32;
    }

    /// Features at the given pixel indices (`y * w + x`), row-major `n × 65`.
    pub fn rows(&self, z: &Grid, idx: &[usize]) -> Vec<f32> {
        let mut out = vec![0.0f32; idx.len() * N_FEATURES];
        out.par_chunks_mut(N_FEATURES)
            .zip(idx.par_iter())
            .for_each(|(o, &i)| {
                self.row(z, i % self.w, i / self.w, o);
            });
        out
    }
}

/// j.py `features(zs, sigma, nm_per_px, mask)`: `n × 65` float32 (row-major) at the mask pixels in row-major
/// order, or at every pixel without a mask.
pub fn features(zs: &Grid, sigma: f64, nm_per_px: f64, mask: Option<&Mask>) -> Vec<f32> {
    let maps = FeatureMaps::new(zs, sigma, nm_per_px);
    let idx: Vec<usize> = match mask {
        Some(m) => (0..m.data.len()).filter(|&i| m.data[i]).collect(),
        None => (0..zs.data.len()).collect(),
    };
    maps.rows(zs, &idx)
}

/// j.py `candidate_mask`: pixels inside a depression — at some radius 2.5/4/6 nm, the third lowest of 8
/// directions is above the centre.
pub fn candidate_mask(zs: &Grid, nm_per_px: f64) -> Mask {
    let f = nm_per_px;
    let th = linspace(0.0, 2.0 * std::f64::consts::PI, 8, false);
    let offs: Vec<Vec<(f64, f64)>> = [2.5, 4.0, 6.0]
        .iter()
        .map(|&rho: &f64| shifts((rho / f).max(1.0), &th))
        .collect();
    let (w, h) = (zs.w, zs.h);
    let mut data = vec![false; w * h];
    data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut vals = [0.0; 8];
        for (x, o) in row.iter_mut().enumerate() {
            let z0 = zs.get(x, y);
            for off in &offs {
                for (v, &d) in vals.iter_mut().zip(off) {
                    *v = at(zs, x, y, d) - z0;
                }
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
                if vals[2] > 0.0 {
                    *o = true;
                    break;
                }
            }
        }
    });
    Mask { w, h, data }
}
