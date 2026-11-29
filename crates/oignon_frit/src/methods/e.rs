//! Method E (port of `afmdb/ringmethods/e.py`): polar unwrapping + closed ridge path by dynamic programming.
//!
//! 1. centre candidates: hole seeds (h-minima + open seeds) ∪ peaks of the ring − centre-disk matched filter;
//!    the first high enough peak of the direction-averaged radial profile gives the first radius `r0`;
//! 2. per candidate, the image is unwrapped to polar coordinates (`r = s·r0`, cubic spline) and the closed
//!    ridge `r(θ)` is found with a two-lap Viterbi (free start) followed by a closed re-solve;
//! 3. the ridge is snapped to the local maximum, smoothed by an order-4 Fourier series with outlier rounds,
//!    and measured (area-equivalent diameter, completeness, roughness, half-max contours, ...);
//! 4. a coarse pass screens the candidates and moves each centre to the contour centroid, then a full pass
//!    measures again; the rejection rules and the mutual post-filter (duplicates, gaps, composites, rim
//!    height outliers) follow e.py.
// index loops mirror e.py's array indexing (several arrays per index)
#![allow(clippy::needless_range_loop)]

use crate::core::hole_seeds::hole_seeds;
use crate::core::preprocess::{preprocess as pre, SigmaKind};
use crate::grid::{Grid, Mode};
use crate::linalg::{circle_fit, eigvalsh2, fourier_fit, harmonics};
use crate::ndimage::fft::{flip, Convolver};
use crate::ndimage::rank::maximum_filter;
use crate::ndimage::spline::spline_filter;
use crate::spatial::PointIndex;
use crate::stats::{arange, linspace, median, percentile, rint, round_half_even};
use crate::types::{Detection, MethodResult, Rejected};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Settings (`RingParams` of e.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    /// range of ridge (centre-line) diameters to look for
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    /// Gaussian σ of the preprocessing (0: no smoothing)
    pub smooth_nm: f64,
    /// depth of the hole seeds (h-minima), in noise σ
    pub h_sigma: f64,
    /// also seed from local minima of a blurred image (holes whose rim is broken)
    pub open_seeds: bool,
    /// also seed from peaks of the ring − centre-disk matched filter
    pub annulus_seeds: bool,
    /// lower bound of mean ridge height − centre, in noise σ (rim − outside: half of this)
    pub k_sigma: f64,
    /// number of polar directions
    pub n_theta: usize,
    /// radius range of the ridge search (ratio to r0)
    pub s_lo: f64,
    pub s_hi: f64,
    /// cost per |Δr|/r0 between neighbouring directions
    pub smooth_cost: f64,
    /// cost per descent already made on the way out (/ rim height)
    pub descent_cost: f64,
    /// part of the descent treated as noise (in σ)
    pub descent_free_sigma: f64,
    /// lower bound of a valid ridge height (ratio to the upper-quartile direction height)
    pub rim_rel_frac: f64,
    pub min_completeness: f64,
    /// RMS residual of r(θ) from its order-4 Fourier approximation / mean radius
    pub max_rough: f64,
    /// floor of the roughness bound [px]
    pub max_rough_floor_px: f64,
    /// largest radius step between neighbouring directions / mean radius
    pub max_jump: f64,
    pub min_axis_ratio: f64,
    /// centre dip depth / rim height lower bound
    pub min_dip_frac: f64,
    /// 3-fold component of the contour / radius upper bound
    pub max_tri: f64,
    /// angular unevenness of the ridge height upper bound
    pub max_rim_cv: f64,
    /// rim height upper bound; `None`: 3 × median of the accepted rings (with ≥ 5)
    pub max_rim_height_nm: Option<f64>,
    /// rim height lower bound = upper quartile of the accepted rings × this (with ≥ 5)
    pub min_rim_height_frac: f64,
    pub flatten_rows: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            h_sigma: 2.0,
            open_seeds: true,
            annulus_seeds: true,
            k_sigma: 6.0,
            n_theta: 72,
            s_lo: 0.45,
            s_hi: 1.5,
            smooth_cost: 1.0,
            descent_cost: 4.0,
            descent_free_sigma: 0.5,
            rim_rel_frac: 0.4,
            min_completeness: 0.5,
            max_rough: 0.10,
            max_rough_floor_px: 0.45,
            max_jump: 0.35,
            min_axis_ratio: 0.6,
            min_dip_frac: 0.3,
            max_tri: 0.17,
            max_rim_cv: 0.6,
            max_rim_height_nm: None,
            min_rim_height_frac: 0.3,
            flatten_rows: true,
        }
    }
}

/// `e.preprocess` → (smoothed image, σ).
pub fn preprocess(z: &Grid, nm_per_px: f64, p: &Params) -> (Grid, f64) {
    pre(
        z,
        nm_per_px,
        p.smooth_nm,
        p.flatten_rows,
        SigmaKind::Smoothed,
    )
}

/// The rim ridge contour of an accepted ring: vertices `(cx + rad[i]·cos th[i], cy + rad[i]·sin th[i])` [px].
#[derive(Clone, Debug, Default)]
pub struct RingContour {
    pub cx: f64,
    pub cy: f64,
    /// equally spaced directions from 0 (`n_theta` of them)
    pub th: Vec<f64>,
    /// ridge radius r(θ) [px]
    pub rad: Vec<f64>,
    /// directions with a valid ridge
    pub valid: Vec<bool>,
    /// outer half-max contour radius r(θ) [px], if determined
    pub r_outer: Option<Vec<f64>>,
    /// 3-fold component / radius
    pub tri: f64,
    /// angular unevenness of the ridge height
    pub rim_cv: f64,
    /// RMS residual of the path from the contour / mean radius
    pub roughness: f64,
    /// diameter of the circle fit to the ridge points [nm]
    pub d_fit_nm: f64,
    /// fraction of directions that cross another peak inside the contour
    pub inner_bump: f64,
}

impl RingContour {
    /// Vertices `(x, y)` of the ridge contour [px].
    pub fn points(&self) -> Vec<(f64, f64)> {
        self.th
            .iter()
            .zip(&self.rad)
            .map(|(&t, &r)| (self.cx + r * t.cos(), self.cy + r * t.sin()))
            .collect()
    }
}

/// `e.detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)`.
pub fn detect(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> MethodResult {
    detect_with_contours(zs, sigma, nm_per_px, p).0
}

// --------------------------------------------------------------------------- //
// Sampling with scipy's exact arithmetic
// --------------------------------------------------------------------------- //
//
// The closed-path DP often meets exact ties (equal |Δk| sums, U clipped at −1.5 or 0 outside the image), which
// ulp-level differences in the polar samples decide. So the samplers here reproduce scipy's `map_coordinates`
// bit for bit (weights of `get_spline_interpolation_weights`, terms `c·w_y·w_x` summed with y outer, x inner;
// checked against scipy 1.18), instead of the algebraically equal `ndimage::spline` evaluation.

#[inline]
fn clamp_idx(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// `map_coordinates(coef, [[y], [x]], order=3, prefilter=False, mode="nearest")`.
#[inline]
fn cubic_scipy(coef: &Grid, x: f64, y: f64) -> f64 {
    #[inline]
    fn weights(v: f64) -> ([f64; 4], isize) {
        let f = v.floor();
        let t = v - f;
        let z = 1.0 - t;
        let w0 = z * z * z / 6.0;
        let w1 = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0;
        let w2 = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
        ([w0, w1, w2, 1.0 - w0 - w1 - w2], f as isize - 1)
    }
    let (wx, sx) = weights(x);
    let (wy, sy) = weights(y);
    let (w, h) = (coef.w, coef.h);
    let xi = [
        clamp_idx(sx, w),
        clamp_idx(sx + 1, w),
        clamp_idx(sx + 2, w),
        clamp_idx(sx + 3, w),
    ];
    let mut t = 0.0;
    for j in 0..4 {
        let row = &coef.data[clamp_idx(sy + j as isize, h) * w..];
        for k in 0..4 {
            t += row[xi[k]] * wy[j] * wx[k];
        }
    }
    t
}

/// `map_coordinates(g, [[y], [x]], order=1, mode="nearest")`.
#[inline]
fn linear_scipy(g: &Grid, x: f64, y: f64) -> f64 {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = (x - fx, y - fy);
    let wx = [1.0 - tx, tx];
    let wy = [1.0 - ty, ty];
    let (w, h) = (g.w, g.h);
    let xi = [clamp_idx(fx as isize, w), clamp_idx(fx as isize + 1, w)];
    let mut t = 0.0;
    for j in 0..2 {
        let row = &g.data[clamp_idx(fy as isize + j as isize, h) * w..];
        for k in 0..2 {
            t += row[xi[k]] * wy[j] * wx[k];
        }
    }
    t
}

// --------------------------------------------------------------------------- //
// Candidate centres
// --------------------------------------------------------------------------- //

/// `_ring_kernel(r)`: thin ring (positive, sum 1) − centre disk (negative, sum 1).
fn ring_kernel(r: f64) -> Grid {
    let h = (r + 2.5).ceil() as isize;
    let n = (2 * h + 1) as usize;
    let rho = |x: usize, y: usize| ((x as isize - h) as f64).hypot((y as isize - h) as f64);
    let ann = Grid::from_fn(n, n, |x, y| (-0.5 * ((rho(x, y) - r) / 0.6).powi(2)).exp());
    let sa: f64 = ann.data.iter().sum();
    let rd = (0.45 * r).max(0.75);
    let disk = Grid::from_fn(n, n, |x, y| if rho(x, y) <= rd { 1.0 } else { 0.0 });
    let sd: f64 = disk.data.iter().sum();
    ann.zip_map(&disk, |a, d| a / sa - d / sd)
}

/// `annulus_peaks`: local maxima `(x, y, r)` of the matched filter (best over radii) above `thr`.
fn annulus_peaks(zs: &Grid, r_min: f64, r_max: f64, thr: f64) -> Vec<(f64, f64, f64)> {
    let radii = if r_max > r_min {
        arange(r_min, r_max + 1e-9, 0.5)
    } else {
        vec![r_min]
    };
    let rmax = radii.iter().cloned().fold(r_min, f64::max);
    let kmax = 2 * (rmax + 2.5).ceil() as usize + 1;
    let conv = Convolver::new(zs, kmax, kmax);
    let n = zs.data.len();
    let mut best = vec![f64::NEG_INFINITY; n];
    let mut best_r = vec![0.0; n];
    let threads = rayon::current_num_threads().max(1);
    for chunk in radii.chunks(threads.max(4)) {
        let resps: Vec<Grid> = chunk
            .par_iter()
            .map(|&r| conv.same(&flip(&ring_kernel(r))))
            .collect();
        for (&r, resp) in chunk.iter().zip(&resps) {
            for i in 0..n {
                if resp.data[i] > best[i] {
                    best[i] = resp.data[i];
                    best_r[i] = r;
                }
            }
        }
    }
    let win = 3usize.max((round_half_even(1.5 * r_min) as i64 | 1) as usize);
    let bg = Grid::from_vec(zs.w, zs.h, best);
    let mf = maximum_filter(&bg, win, Mode::Nearest);
    let mut out = vec![];
    for y in 0..zs.h {
        for x in 0..zs.w {
            let i = y * zs.w + x;
            if bg.data[i] == mf.data[i] && bg.data[i] > thr {
                out.push((x as f64, y as f64, best_r[i]));
            }
        }
    }
    out
}

/// `_first_peak_radius`: radius of the first high enough peak (≥ half the highest) of the direction-averaged
/// radial profile; NaN if none or the highest is below `min_top`.
fn first_peak_radius(zs: &Grid, pts: &[(f64, f64)], r_max: f64, min_top: f64) -> Vec<f64> {
    let n_th = 36;
    let th = linspace(0.0, 2.0 * PI, n_th, false);
    let (ct, st): (Vec<f64>, Vec<f64>) = th.iter().map(|t| (t.cos(), t.sin())).unzip();
    let rs = arange(0.0, 1.3 * r_max + 1.0 + 1e-9, 0.25);
    let nr = rs.len();
    pts.par_iter()
        .map(|&(px, py)| {
            let mut prof = vec![0.0; nr];
            let mut inner = vec![];
            for a in 0..n_th {
                for (j, &r) in rs.iter().enumerate() {
                    let v = linear_scipy(zs, px + ct[a] * r, py + st[a] * r);
                    prof[j] += v;
                    if r <= 0.5 {
                        inner.push(v);
                    }
                }
            }
            let base = median(&inner);
            let rel: Vec<f64> = prof.iter().map(|v| v / n_th as f64 - base).collect();
            let mut lmax = vec![false; nr];
            for j in 1..nr.saturating_sub(1) {
                lmax[j] = rel[j] >= rel[j - 1] && rel[j] > rel[j + 1] && rs[j] >= 0.6;
            }
            let top = (0..nr)
                .filter(|&j| lmax[j])
                .map(|j| rel[j])
                .fold(f64::NEG_INFINITY, f64::max);
            let first = (0..nr).find(|&j| lmax[j] && rel[j] >= 0.5 * top);
            match first {
                Some(j) if top >= min_top => rs[j].max(0.6),
                _ => f64::NAN,
            }
        })
        .collect()
}

// --------------------------------------------------------------------------- //
// Closed ridge path (dynamic programming)
// --------------------------------------------------------------------------- //

const S_MAX: f64 = 3.2;
const N_S: usize = 215;
const REFINE_PX: f64 = 0.3;
const SMOOTH_K: usize = 4;

/// `_dp_step`: `new[k] = min_d prev[k + d] + w·|d|` (|d| ≤ J), first d (from −J) on ties.
#[inline]
fn dp_step(prev: &[f64], j: usize, wd: &[f64], best: &mut [f64], arg: &mut [i8]) {
    let k_n = prev.len();
    let ji = j as isize;
    for k in 0..k_n {
        let mut b = f64::INFINITY;
        let mut a = 0i8;
        for d in -ji..=ji {
            let idx = k as isize + d;
            if idx < 0 || idx >= k_n as isize {
                continue;
            }
            let c = prev[idx as usize] + wd[(d + ji) as usize];
            if c < b {
                b = c;
                a = d as i8;
            }
        }
        best[k] = b;
        arg[k] = a;
    }
}

fn backtrack(args: &[i8], k_n: usize, t_n: usize, last: usize) -> Vec<usize> {
    let mut path = vec![0usize; t_n];
    path[t_n - 1] = last;
    for t in (1..t_n).rev() {
        let a = args[(t - 1) * k_n + path[t]] as isize;
        path[t - 1] = (path[t] as isize + a) as usize;
    }
    path
}

fn argmin(v: &[f64]) -> usize {
    let mut bi = 0;
    for (i, &x) in v.iter().enumerate() {
        if x < v[bi] {
            bi = i;
        }
    }
    bi
}

/// `closed_ridge_path` for one candidate: `u` is `n × k_n` (row = direction). Two laps with a free start, then
/// the path from the start of lap 2 that returns within `j` of it.
fn closed_ridge_path(u: &[f64], n: usize, k_n: usize, j: usize, w: f64) -> Vec<usize> {
    let wd: Vec<f64> = (0..=2 * j)
        .map(|i| w * (i as isize - j as isize).unsigned_abs() as f64)
        .collect();
    let mut cost = u[..k_n].to_vec();
    let mut best = vec![0.0; k_n];
    let mut args = vec![0i8; (2 * n - 1) * k_n];
    for t in 1..2 * n {
        dp_step(&cost, j, &wd, &mut best, &mut args[(t - 1) * k_n..t * k_n]);
        let row = &u[(t % n) * k_n..(t % n + 1) * k_n];
        for k in 0..k_n {
            cost[k] = best[k] + row[k];
        }
    }
    let full = backtrack(&args, k_n, 2 * n, argmin(&cost));
    let lap = full[n..].to_vec();
    let j0 = lap[0];
    let mut cost = vec![f64::INFINITY; k_n];
    cost[j0] = u[j0];
    let mut args = vec![0i8; (n - 1) * k_n];
    for t in 1..n {
        dp_step(&cost, j, &wd, &mut best, &mut args[(t - 1) * k_n..t * k_n]);
        let row = &u[t * k_n..(t + 1) * k_n];
        for k in 0..k_n {
            cost[k] = best[k] + row[k];
        }
    }
    let end: Vec<f64> = (0..k_n)
        .map(|k| {
            let gap = k.abs_diff(j0);
            if gap <= j {
                cost[k] + w * gap as f64
            } else {
                f64::INFINITY
            }
        })
        .collect();
    let last = argmin(&end);
    if !end[last].is_finite() {
        return lap;
    }
    backtrack(&args, k_n, n, last)
}

// --------------------------------------------------------------------------- //
// Contour geometry
// --------------------------------------------------------------------------- //

/// `_area_radius`: area-equivalent radius of the polygon with equally spaced radii `r`.
fn area_radius(r: &[f64]) -> f64 {
    let n = r.len();
    let s: f64 = (0..n).map(|i| r[i] * r[(i + 1) % n]).sum();
    let area = 0.5 * (2.0 * PI / n as f64).sin() * s;
    (area.max(0.0) / PI).sqrt()
}

/// `_polygon_axis_ratio`: minor/major axis from the second area moments of the polygon `r(θ)`.
fn polygon_axis_ratio(th: &[f64], r: &[f64]) -> f64 {
    let n = th.len();
    let x: Vec<f64> = (0..n).map(|i| r[i] * th[i].cos()).collect();
    let y: Vec<f64> = (0..n).map(|i| r[i] * th[i].sin()).collect();
    let (mut a, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (x0, y0, x1, y1) = (x[i], y[i], x[(i + 1) % n], y[(i + 1) % n]);
        let cr = x0 * y1 - x1 * y0;
        a += cr;
        sx += (x0 + x1) * cr;
        sy += (y0 + y1) * cr;
        sxx += cr * (x0 * x0 + x0 * x1 + x1 * x1);
        syy += cr * (y0 * y0 + y0 * y1 + y1 * y1);
        sxy += cr * (x0 * y1 + 2.0 * x0 * y0 + 2.0 * x1 * y1 + x1 * y0);
    }
    let a = a / 2.0;
    if a.abs() < 1e-9 {
        return 0.0;
    }
    let (mx, my) = (sx / (6.0 * a), sy / (6.0 * a));
    let sxx = sxx / (12.0 * a) - mx * mx;
    let syy = syy / (12.0 * a) - my * my;
    let sxy = sxy / (24.0 * a) - mx * my;
    let (l0, l1) = eigvalsh2(sxx, sxy, syy);
    if l1 > 0.0 {
        (l0.max(0.0) / l1).sqrt()
    } else {
        0.0
    }
}

/// `_centroid` of the polygon `centre + r(θ)`.
fn centroid(cx: f64, cy: f64, th: &[f64], r: &[f64]) -> (f64, f64) {
    let n = th.len();
    let x: Vec<f64> = (0..n).map(|i| cx + r[i] * th[i].cos()).collect();
    let y: Vec<f64> = (0..n).map(|i| cy + r[i] * th[i].sin()).collect();
    let (mut a, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (x0, y0, x1, y1) = (x[i], y[i], x[(i + 1) % n], y[(i + 1) % n]);
        let cr = x0 * y1 - x1 * y0;
        a += cr;
        sx += (x0 + x1) * cr;
        sy += (y0 + y1) * cr;
    }
    let a = a / 2.0;
    if a.abs() < 1e-9 {
        return (cx, cy);
    }
    (sx / (6.0 * a), sy / (6.0 * a))
}

// --------------------------------------------------------------------------- //
// Measurement of one contour
// --------------------------------------------------------------------------- //

#[derive(Clone, Debug)]
struct Fit {
    cx: f64,
    cy: f64,
    r: f64,
    r_area: f64,
    r_fit: f64,
    resid: f64,
    completeness: f64,
    axis_ratio: f64,
    rough: f64,
    jump: f64,
    tri: f64,
    rim_cv: f64,
    rim: f64,
    center: f64,
    bg: f64,
    contrast: f64,
    rim_contrast: f64,
    r_outer: Option<f64>,
    r_inner: Option<f64>,
    th: Vec<f64>,
    rad: Vec<f64>,
    valid: Vec<bool>,
    r_out_th: Option<Vec<f64>>,
    inner_bump: f64,
}

fn nanmedian(v: &[f64]) -> f64 {
    median(
        &v.iter()
            .cloned()
            .filter(|x| !x.is_nan())
            .collect::<Vec<_>>(),
    )
}

/// Evaluate the Fourier series `coef` at `th`.
fn fourier_eval(coef: &[f64], th: f64, kmax: usize) -> f64 {
    let mut v = coef[0];
    for q in 1..=kmax {
        let qt = q as f64 * th;
        v += coef[2 * q - 1] * qt.cos() + coef[2 * q] * qt.sin();
    }
    v
}

/// `_measure`: contour and features from the polar image `pm` (`n × m`, row = direction) and the path `k`.
#[allow(clippy::too_many_arguments)]
fn measure(
    pm: &[f64],
    m: usize,
    s: &[f64],
    th: &[f64],
    cx: f64,
    cy: f64,
    r0: f64,
    k: &[usize],
    sigma: f64,
    rim_rel_frac: f64,
    shape: (usize, usize),
) -> Fit {
    let n = th.len();
    let ds = s[1] - s[0];
    let at = |i: usize, j: usize| pm[i * m + j];
    // sub-pixel: move to the maximum within ±REFINE_PX, then parabolic interpolation
    let mw = (round_half_even(REFINE_PX / (r0 * ds)) as i64).max(1);
    let mut rad_raw = vec![0.0; n];
    for i in 0..n {
        let mut kk = 0usize;
        let mut best = f64::NEG_INFINITY;
        for d in -mw..=mw {
            let c = (k[i] as i64 + d).clamp(1, m as i64 - 2) as usize;
            if d == -mw || at(i, c) > best {
                best = at(i, c);
                kk = c;
            }
        }
        let (ym, yc, yp) = (at(i, kk - 1), at(i, kk), at(i, kk + 1));
        let den = ym - 2.0 * yc + yp;
        let mut dj = if den < 0.0 {
            0.5 * (ym - yp) / den
        } else {
            0.0
        };
        if !dj.is_finite() {
            dj = if dj.is_nan() {
                0.0
            } else {
                dj.signum() * f64::MAX
            };
        }
        let dj = dj.clamp(-0.5, 0.5);
        rad_raw[i] = (s[kk] + dj * ds) * r0;
    }
    // contour = order-4 Fourier approximation of the path (outlier rounds)
    let mut keep = vec![true; n];
    let mut rad = vec![0.0; n];
    for _ in 0..3 {
        let (tk, rk): (Vec<f64>, Vec<f64>) = (0..n)
            .filter(|&i| keep[i])
            .map(|i| (th[i], rad_raw[i]))
            .unzip();
        let coef = fourier_fit(&tk, &rk, SMOOTH_K);
        for i in 0..n {
            rad[i] = fourier_eval(&coef, th[i], SMOOTH_K);
        }
        let res: Vec<f64> = (0..n).map(|i| rad_raw[i] - rad[i]).collect();
        let kres: Vec<f64> = (0..n).filter(|&i| keep[i]).map(|i| res[i].abs()).collect();
        let mad = 1.4826 * median(&kres);
        let thr = (2.5 * mad).max(0.35);
        let new: Vec<bool> = res.iter().map(|r| r.abs() <= thr).collect();
        if new.iter().filter(|&&b| b).count() < n / 2 || new == keep {
            break;
        }
        keep = new;
    }
    let (lo, hi) = (s[1] * r0, s[m - 2] * r0);
    for r in rad.iter_mut() {
        *r = r.clamp(lo, hi);
    }
    let r_mean = rad.iter().sum::<f64>() / n as f64;
    let rough = ((0..n).map(|i| (rad_raw[i] - rad[i]).powi(2)).sum::<f64>() / n as f64).sqrt()
        / r_mean.max(1e-9);
    let mut h = vec![0.0; n];
    let mut kk = vec![0usize; n];
    for i in 0..n {
        let u = rad[i] / r0 / ds;
        let k0 = (u.floor() as i64).clamp(0, m as i64 - 2) as usize;
        let t = u - k0 as f64;
        h[i] = (1.0 - t) * at(i, k0) + t * at(i, k0 + 1);
        kk[i] = (rint(u) as i64).clamp(1, m as i64 - 2) as usize;
    }

    let rad_min = rad.iter().cloned().fold(f64::INFINITY, f64::min);
    let s_c = 0.25f64.min(0.4 * rad_min / r0);
    let s_lim = s_c.max(ds);
    let mut cvals = vec![];
    for i in 0..n {
        for j in 0..m {
            if s[j] <= s_lim {
                cvals.push(at(i, j));
            }
        }
    }
    let center = median(&cvals);
    let j_inner = 1usize.max((0.1 / ds) as usize);
    let span_out = (r_mean.max(2.0) + 2.0) / r0 / ds;
    let span_rise = 2.0f64.max(r_mean) / r0 / ds;
    let mut inner_min = vec![f64::INFINITY; n];
    let mut outer_min = vec![f64::INFINITY; n];
    let mut rise = vec![0.0; n];
    for i in 0..n {
        for j in j_inner..=kk[i].min(m - 1) {
            inner_min[i] = inner_min[i].min(at(i, j));
        }
        let mut any = false;
        let mut rmax = f64::NEG_INFINITY;
        for j in kk[i] + 1..m {
            let jf = j as f64;
            if jf <= kk[i] as f64 + span_out {
                any = true;
                outer_min[i] = outer_min[i].min(at(i, j));
            }
            if jf <= kk[i] as f64 + span_rise {
                rmax = rmax.max(at(i, j));
            }
        }
        if !any {
            outer_min[i] = outer_min[i].min(at(i, m - 1));
        }
        rise[i] = rmax - h[i];
    }
    let rel: Vec<f64> = h.iter().map(|v| v - center).collect();
    let lvl = (2.0 * sigma).max(rim_rel_frac * percentile(&rel, 75.0));
    let mut valid: Vec<bool> = (0..n)
        .map(|i| {
            h[i] - inner_min[i] >= lvl
                && h[i] - outer_min[i] >= (1.5 * sigma).max(0.15 * rel[i])
                && rise[i] <= sigma.max(0.25 * rel[i])
        })
        .collect();
    for i in 0..n {
        let ex = cx + rad[i] * th[i].cos();
        let ey = cy + rad[i] * th[i].sin();
        valid[i] &=
            ex >= 0.0 && ey >= 0.0 && ex <= (shape.0 - 1) as f64 && ey <= (shape.1 - 1) as f64;
    }
    let n_valid = valid.iter().filter(|&&b| b).count();
    let completeness = n_valid as f64 / n as f64;
    // inner bump: from the centre to just before the ridge, a rise then a drop of max(3σ, rel/4)
    let j_in = 1usize.max(round_half_even(0.1 / ds) as usize);
    let back = 1i64.max(round_half_even(0.5 / (r0 * ds)) as i64);
    let mut n_bump = 0usize;
    for i in 0..n {
        let end = kk[i] as i64 - back; // exclusive
        let mut run = f64::NEG_INFINITY;
        let mut drop = 0.0f64;
        let mut j = j_in as i64;
        while j < end && j < m as i64 {
            let v = at(i, j as usize);
            run = run.max(v);
            drop = drop.max(run - v);
            j += 1;
        }
        if drop > (3.0 * sigma).max(0.25 * rel[i]) {
            n_bump += 1;
        }
    }
    let inner_bump = n_bump as f64 / n as f64;

    let amp4 = harmonics(th, &rad, 4);
    let jump = (0..n)
        .map(|i| (rad_raw[(i + 1) % n] - rad_raw[i]).abs())
        .fold(0.0, f64::max)
        / r_mean.max(1e-9);
    let axis_ratio = polygon_axis_ratio(th, &rad);
    let tri = if amp4[0] > 0.0 {
        amp4[3] / amp4[0]
    } else {
        1.0
    };
    let px: Vec<f64> = (0..n).map(|i| cx + rad[i] * th[i].cos()).collect();
    let py: Vec<f64> = (0..n).map(|i| cy + rad[i] * th[i].sin()).collect();
    let sel: Vec<usize> = if n_valid >= 6 {
        (0..n).filter(|&i| valid[i]).collect()
    } else {
        (0..n).collect()
    };
    let sx: Vec<f64> = sel.iter().map(|&i| px[i]).collect();
    let sy: Vec<f64> = sel.iter().map(|&i| py[i]).collect();
    let (fx, fy, fr) = circle_fit(&sx, &sy);
    let resid = (sel
        .iter()
        .map(|&i| ((px[i] - fx).hypot(py[i] - fy) - fr).powi(2))
        .sum::<f64>()
        / sel.len() as f64)
        .sqrt();
    let rim_cv = if n_valid >= 8 {
        let tv: Vec<f64> = (0..n).filter(|&i| valid[i]).map(|i| th[i]).collect();
        let rv: Vec<f64> = (0..n).filter(|&i| valid[i]).map(|i| rel[i]).collect();
        let hh = harmonics(&tv, &rv, 3);
        if hh[0] > 0.0 {
            hh[1..].iter().map(|v| v * v).sum::<f64>().sqrt() / hh[0]
        } else {
            9.9
        }
    } else {
        9.9
    };
    let (hv, bv): (Vec<f64>, Vec<f64>) = if n_valid > 0 {
        (0..n)
            .filter(|&i| valid[i])
            .map(|i| (h[i], outer_min[i]))
            .unzip()
    } else {
        (h.clone(), outer_min.clone())
    };
    let rim = median(&hv);
    let bg = median(&bv);
    let h_mean = h.iter().sum::<f64>() / n as f64;
    let contrast = h_mean - center;
    let rim_contrast = h_mean - outer_min.iter().sum::<f64>() / n as f64;

    // half-max contours
    let mut r_out = vec![f64::NAN; n];
    let mut r_in = vec![f64::NAN; n];
    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let lv = 0.5 * (h[i] + outer_min[i]);
        let stop = ((m - 1) as f64).min(kk[i] as f64 + span_out) as usize;
        if let Some(b) = (kk[i]..=stop).position(|j| at(i, j) <= lv) {
            if b > 0 {
                let j = kk[i] + b;
                let (p0, p1) = (at(i, j - 1), at(i, j));
                let t = if p0 != p1 { (p0 - lv) / (p0 - p1) } else { 0.0 };
                r_out[i] = (s[j - 1] + t * ds) * r0;
            }
        }
        let lv = 0.5 * (h[i] + center);
        if let Some(b) = (0..=kk[i]).rev().position(|j| at(i, j) <= lv) {
            if b > 0 {
                let j = kk[i] - b;
                let (p0, p1) = (at(i, j + 1), at(i, j));
                let t = if p0 != p1 { (p0 - lv) / (p0 - p1) } else { 0.0 };
                r_in[i] = (s[j + 1] - t * ds) * r0;
            }
        }
    }
    let n_v = n_valid.max(1) as f64;
    let (mut r_outer, mut r_inner, mut r_out_th) = (None, None, None);
    let off: Vec<f64> = (0..n).map(|i| r_out[i] - rad[i]).collect();
    if off.iter().filter(|v| v.is_finite()).count() as f64 >= 0.5 * n_v {
        let med = nanmedian(&off);
        let ro: Vec<f64> = (0..n)
            .map(|i| rad[i] + (if off[i].is_finite() { off[i] } else { med }).max(0.0))
            .collect();
        r_outer = Some(area_radius(&ro));
        r_out_th = Some(ro);
    }
    let off: Vec<f64> = (0..n).map(|i| rad[i] - r_in[i]).collect();
    if off.iter().filter(|v| v.is_finite()).count() as f64 >= 0.5 * n_v {
        let med = nanmedian(&off);
        let ri: Vec<f64> = (0..n)
            .map(|i| (rad[i] - (if off[i].is_finite() { off[i] } else { med }).max(0.0)).max(0.0))
            .collect();
        r_inner = Some(area_radius(&ri));
    }
    Fit {
        cx,
        cy,
        r: r_mean,
        r_area: area_radius(&rad),
        r_fit: fr,
        resid,
        completeness,
        axis_ratio,
        rough,
        jump,
        tri,
        rim_cv,
        rim,
        center,
        bg,
        contrast,
        rim_contrast,
        r_outer,
        r_inner,
        th: th.to_vec(),
        rad,
        valid,
        r_out_th,
        inner_bump,
    }
}

/// `trace_rings`: per candidate `(x, y, r0)`, polar unwrap → closed ridge DP → contour features.
fn trace_rings(
    coef: &Grid,
    shape: (usize, usize),
    cand: &[(f64, f64, f64)],
    sigma: f64,
    p: &Params,
    coarse: usize,
) -> Vec<Fit> {
    let th = linspace(0.0, 2.0 * PI, (p.n_theta / coarse).max(16), false);
    let s = linspace(0.0, S_MAX, (N_S - 1) / coarse + 1, true);
    let n = th.len();
    let m = s.len();
    let ds = s[1] - s[0];
    let k_lo = (p.s_lo / ds).ceil() as usize;
    let k_hi = ((p.s_hi / ds).floor() as usize).min(m - 1);
    let k0 = round_half_even(0.15 / ds) as usize;
    let jj = 2usize.max(round_half_even(2.0 * PI / n as f64 / ds) as usize);
    let w = p.smooth_cost * ds;
    let (ct, st): (Vec<f64>, Vec<f64>) = th.iter().map(|t| (t.cos(), t.sin())).unzip();
    let (cols, rows) = shape;
    let kn = k_hi + 1 - k_lo;
    cand.par_iter()
        .map(|&(cx, cy, r0)| {
            let mut pm = vec![0.0; n * m];
            let mut outside = vec![false; n * m];
            for i in 0..n {
                for j in 0..m {
                    let rr = r0 * s[j];
                    let x = cx + ct[i] * rr;
                    let y = cy + st[i] * rr;
                    pm[i * m + j] = cubic_scipy(coef, x, y);
                    outside[i * m + j] =
                        x < -0.5 || y < -0.5 || x > cols as f64 - 0.5 || y > rows as f64 - 0.5;
                }
            }
            let mut cv = vec![];
            for i in 0..n {
                for j in 0..m {
                    if s[j] <= 0.25 {
                        cv.push(pm[i * m + j]);
                    }
                }
            }
            let center = median(&cv);
            let tops: Vec<f64> = (0..n)
                .map(|i| {
                    (k_lo..=k_hi)
                        .map(|j| pm[i * m + j] - center)
                        .fold(f64::NEG_INFINITY, f64::max)
                })
                .collect();
            let top = median(&tops);
            let sc = top.max(3.0 * sigma);
            let mut u = vec![0.0; n * kn];
            for i in 0..n {
                let row = &pm[i * m..(i + 1) * m];
                let mut run = f64::NEG_INFINITY;
                let mut desc = f64::NEG_INFINITY;
                for j in 0..=k_hi {
                    let mut pen = 0.0;
                    if j >= k0 {
                        run = run.max(row[j]);
                        desc = desc.max(run - row[j]);
                        pen = (desc - p.descent_free_sigma * sigma).max(0.0);
                    }
                    if j >= k_lo {
                        let rel = row[j] - center;
                        let mut v = -(rel / sc).min(1.5) + p.descent_cost * pen / sc;
                        if outside[i * m + j] {
                            v = 0.0;
                        }
                        u[i * kn + j - k_lo] = v;
                    }
                }
            }
            let path: Vec<usize> = closed_ridge_path(&u, n, kn, jj, w)
                .into_iter()
                .map(|k| k + k_lo)
                .collect();
            measure(
                &pm,
                m,
                &s,
                &th,
                cx,
                cy,
                r0,
                &path,
                sigma,
                p.rim_rel_frac,
                shape,
            )
        })
        .collect()
}

// --------------------------------------------------------------------------- //
// Detection
// --------------------------------------------------------------------------- //

/// Python's `format(x, ".{prec}g")`.
fn fmt_g(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    if x == 0.0 {
        return "0".into();
    }
    let p = prec.max(1);
    let e = format!("{:.*e}", p - 1, x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= p as i32 {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mant), sign, exp.abs())
    } else {
        let dec = (p as i32 - 1 - exp).max(0) as usize;
        strip(&format!("{:.*}", dec, x))
    }
}

/// An accepted ring with its contour (for the post-filter).
struct Acc {
    det: Detection,
    contour: RingContour,
}

/// `_reject_reason`.
fn reject_reason(g: &Detection, f: &Fit, p: &Params, r_min: f64, r_max: f64, sigma: f64) -> String {
    if f.r_area < r_min * 0.95 || f.r_area > r_max * 1.05 {
        return format!("直径が範囲外 ({} nm)", fmt_g(g.d_center_nm, 3));
    }
    if g.completeness < p.min_completeness {
        return format!("稜線が途切れている (completeness {:.2})", g.completeness);
    }
    if f.rough * f.r > (p.max_rough * f.r).max(p.max_rough_floor_px) {
        return format!("輪郭がでこぼこ (凹凸 {:.2}·r)", f.rough);
    }
    if f.jump > p.max_jump && f.jump * f.r > 1.0 {
        return format!("輪郭が隣へ飛ぶ (半径の段差 {:.2}·r)", f.jump);
    }
    if g.axis_ratio < p.min_axis_ratio {
        return format!("扁平 (軸比 {:.2})", g.axis_ratio);
    }
    if g.rim_height_nm <= 0.0 || g.dip_nm < p.min_dip_frac * g.rim_height_nm {
        return "中心がくぼんでいない".into();
    }
    let contrast = f.contrast;
    if contrast < p.k_sigma * sigma {
        return format!(
            "くぼみが浅い (稜線 − 中心 = 雑音の {:.1}σ)",
            contrast / sigma
        );
    }
    let rc = f.rim_contrast.min(g.rim_height_nm);
    if rc < 0.5 * p.k_sigma * sigma {
        return format!("リムが低い (雑音の {:.1}σ)", rc / sigma);
    }
    if f.tri > p.max_tri {
        return format!("三角形(隙間) (3 回対称成分 {:.2})", f.tri);
    }
    if f.rim_cv > p.max_rim_cv {
        return format!("リムの高さが方向で大きく違う ({:.2})", f.rim_cv);
    }
    String::new()
}

/// Like [`detect`], also returning the ridge contour of each accepted ring (same order as `rings`).
pub fn detect_with_contours(
    zs: &Grid,
    sigma: f64,
    nm_per_px: f64,
    p: &Params,
) -> (MethodResult, Vec<RingContour>) {
    assert!(nm_per_px > 0.0, "nm_per_px が正でない");
    let mut warnings: Vec<String> = vec![];
    let sigma = sigma.max(1e-6);
    let r_min = (p.d_min_nm / 2.0 / nm_per_px).max(1.0);
    let r_max = (p.d_max_nm / 2.0 / nm_per_px).max(r_min);
    let (cols, rows) = (zs.w, zs.h);
    let min_top = 0.6 * p.k_sigma * sigma;

    // 1. centre candidates: holes ∪ matched-filter peaks
    let (seeds, _labels) = hole_seeds(
        zs,
        p.h_sigma * sigma,
        PI * (0.8 * r_max).powi(2),
        if p.open_seeds { r_min } else { 0.0 },
    );
    let mut pts: Vec<(f64, f64)> = seeds.iter().map(|sd| (sd.x, sd.y)).collect();
    let ann = if p.annulus_seeds {
        annulus_peaks(zs, r_min, r_max, 0.5 * p.k_sigma * sigma)
    } else {
        vec![]
    };
    if !pts.is_empty() {
        let tree = PointIndex::new(pts.clone(), (0.3 * r_max).max(1.5));
        for &(x, y, r) in &ann {
            if tree.ball(x, y, 1.5f64.max(0.3 * r)).is_empty() {
                pts.push((x, y));
            }
        }
    } else {
        pts = ann.iter().map(|&(x, y, _)| (x, y)).collect();
    }
    let mut rejected: Vec<Rejected> = vec![];
    let rej =
        |rejected: &mut Vec<Rejected>, ring: Option<Detection>, x: f64, y: f64, why: String| {
            rejected.push(Rejected {
                ring,
                x_px: x,
                y_px: y,
                reason: why,
            });
        };
    let mut cand: Vec<(f64, f64, f64)> = vec![];
    if !pts.is_empty() {
        let r0 = first_peak_radius(zs, &pts, r_max, min_top);
        for (&(x, y), &r) in pts.iter().zip(&r0) {
            if r.is_finite() {
                cand.push((x, y, r.max(0.8 * r_min)));
            } else {
                rej(
                    &mut rejected,
                    None,
                    x,
                    y,
                    "くぼみが浅い(方向平均のリムが低い)".into(),
                );
            }
        }
    }
    let coef = spline_filter(zs, Mode::Nearest);

    // 2–4. ridge contour → move the centre to the contour centroid and measure again
    let fits1 = if cand.is_empty() {
        vec![]
    } else {
        trace_rings(&coef, (cols, rows), &cand, sigma, p, 2)
    };
    let mut cand2 = vec![];
    let mut origin = vec![];
    for (c, f) in cand.iter().zip(&fits1) {
        if f.completeness < 0.3 || f.contrast < 0.5 * p.k_sigma * sigma {
            rej(
                &mut rejected,
                None,
                c.0,
                c.1,
                "稜線が少ない・低い(1 回目)".into(),
            );
            continue;
        }
        let (nx, ny) = centroid(f.cx, f.cy, &f.th, &f.rad);
        if !(0.0 <= nx && nx <= (cols - 1) as f64 && 0.0 <= ny && ny <= (rows - 1) as f64) {
            rej(&mut rejected, None, c.0, c.1, "中心が視野の外".into());
            continue;
        }
        if (nx - c.0).hypot(ny - c.1) > (0.8 * f.r).max(1.5) {
            rej(
                &mut rejected,
                None,
                c.0,
                c.1,
                "中心が候補から大きく動いた".into(),
            );
            continue;
        }
        cand2.push((nx, ny, f.r.max(0.6)));
        origin.push((c.0, c.1));
    }
    let fits = if cand2.is_empty() {
        vec![]
    } else {
        trace_rings(&coef, (cols, rows), &cand2, sigma, p, 1)
    };

    let mut accepted: Vec<Acc> = vec![];
    for (&(x0, y0), f) in origin.iter().zip(&fits) {
        let rim_height = f.rim - f.bg;
        let r_out = f.r_out_th.as_ref().unwrap_or(&f.rad);
        let mut at_edge = false;
        for (i, &t) in f.th.iter().enumerate() {
            let ox = f.cx + r_out[i] * t.cos();
            let oy = f.cy + r_out[i] * t.sin();
            if ox < 0.0 || oy < 0.0 || ox > (cols - 1) as f64 || oy > (rows - 1) as f64 {
                at_edge = true;
            }
        }
        let det = Detection {
            x_px: f.cx,
            y_px: f.cy,
            d_center_nm: 2.0 * f.r_area * nm_per_px,
            d_outer_nm: f.r_outer.map(|r| 2.0 * r * nm_per_px),
            d_inner_nm: f.r_inner.map(|r| 2.0 * r * nm_per_px),
            rim_height_nm: rim_height,
            dip_nm: f.rim - f.center,
            axis_ratio: f.axis_ratio,
            completeness: f.completeness,
            resid_nm: f.resid * nm_per_px,
            score: f.completeness * f.contrast.min(f.rim_contrast).max(0.0) / sigma
                * (1.0 - f.rough).max(0.0),
            at_edge,
        };
        let mut why = reject_reason(&det, f, p, r_min, r_max, sigma);
        if why.is_empty() {
            // hole bottom far above the surrounding floor (a dip on top of an aggregate)
            let hw = (2.0 * f.r + r_max).max(4.0 * r_max).ceil() as i64;
            let xa = round_half_even(f.cx) as i64;
            let ya = round_half_even(f.cy) as i64;
            let (y0w, y1w) = ((ya - hw).max(0), (ya + hw + 1).min(rows as i64));
            let (x0w, x1w) = ((xa - hw).max(0), (xa + hw + 1).min(cols as i64));
            let mut win = vec![];
            for yy in y0w..y1w {
                for xx in x0w..x1w {
                    win.push(zs.get(xx as usize, yy as usize));
                }
            }
            let floor = if win.is_empty() {
                f.center
            } else {
                percentile(&win, 5.0)
            };
            if f.center - floor > 2.0 * rim_height.max(f.rim - f.center) {
                why = format!(
                    "穴の底が下地より高い ({} nm、凝集塊の上のくぼみ)",
                    fmt_g(f.center - floor, 2)
                );
            }
        }
        if !why.is_empty() {
            rej(&mut rejected, Some(det), x0, y0, why);
        } else {
            let contour = RingContour {
                cx: f.cx,
                cy: f.cy,
                th: f.th.clone(),
                rad: f.rad.clone(),
                valid: f.valid.clone(),
                r_outer: f.r_out_th.clone(),
                tri: f.tri,
                rim_cv: f.rim_cv,
                roughness: f.rough,
                d_fit_nm: 2.0 * f.r_fit * nm_per_px,
                inner_bump: f.inner_bump,
            };
            accepted.push(Acc { det, contour });
        }
    }

    let mut kept = postfilter(accepted, &mut rejected, p, nm_per_px, r_max);

    if !kept.is_empty() {
        let med_px =
            median(&kept.iter().map(|g| g.det.d_center_nm).collect::<Vec<_>>()) / nm_per_px;
        if med_px < 4.0 {
            warnings.push(format!(
                "リムの直径が {med_px:.1} px しかない: 画素が粗く直径の誤差が大きい"
            ));
        }
    }
    kept.sort_by(|a, b| {
        (a.det.y_px, a.det.x_px)
            .partial_cmp(&(b.det.y_px, b.det.x_px))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (rings, contours): (Vec<Detection>, Vec<RingContour>) =
        kept.into_iter().map(|a| (a.det, a.contour)).unzip();
    (
        MethodResult {
            rings,
            rejected,
            sigma_nm: sigma,
            warnings,
        },
        contours,
    )
}

/// `_postfilter`: duplicates, gaps, composites of small rings and rim height outliers (by score).
fn postfilter(
    mut accepted: Vec<Acc>,
    rejected: &mut Vec<Rejected>,
    p: &Params,
    nm_per_px: f64,
    r_max: f64,
) -> Vec<Acc> {
    let rad = |g: &Acc| g.det.d_center_nm / 2.0 / nm_per_px;
    let rad_out = |g: &Acc| g.det.d_outer_nm.unwrap_or(g.det.d_center_nm) / 2.0 / nm_per_px;
    let index = |rs: &[Acc]| {
        PointIndex::new(
            rs.iter().map(|g| (g.det.x_px, g.det.y_px)).collect(),
            r_max.max(1.0),
        )
    };
    let push = |rejected: &mut Vec<Rejected>, g: Acc, why: String| {
        rejected.push(Rejected {
            x_px: g.det.x_px,
            y_px: g.det.y_px,
            ring: Some(g.det),
            reason: why,
        });
    };

    // duplicates: centre distance < 0.8·max(r)
    accepted.sort_by(|a, b| {
        b.det
            .score
            .partial_cmp(&a.det.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let tree = index(&accepted);
    let mut is_kept = vec![false; accepted.len()];
    for gi in 0..accepted.len() {
        let g = &accepted[gi];
        let dup = tree
            .ball(g.det.x_px, g.det.y_px, 0.8 * r_max * 1.2 + 1.0)
            .into_iter()
            .any(|ki| {
                let k = &accepted[ki];
                is_kept[ki]
                    && (g.det.x_px - k.det.x_px).hypot(g.det.y_px - k.det.y_px)
                        < 0.8 * rad(g).max(rad(k))
            });
        if !dup {
            is_kept[gi] = true;
        }
    }
    let mut kept = vec![];
    for (g, k) in accepted.into_iter().zip(is_kept) {
        if k {
            kept.push(g);
        } else {
            push(rejected, g, "重複".into());
        }
    }

    // fractions of g's valid ridge points that lie on the contour of each other ring k in `others`
    let on_contours = |g: usize,
                       all: &[Acc],
                       tree: &PointIndex,
                       allow: &dyn Fn(usize) -> bool,
                       size_max: Option<f64>,
                       size_min: Option<f64>|
     -> Vec<f64> {
        let ga = &all[g];
        let c = &ga.contour;
        let (px, py): (Vec<f64>, Vec<f64>) = (0..c.th.len())
            .filter(|&i| c.valid[i])
            .map(|i| {
                (
                    c.cx + c.rad[i] * c.th[i].cos(),
                    c.cy + c.rad[i] * c.th[i].sin(),
                )
            })
            .unzip();
        if px.is_empty() {
            return vec![];
        }
        let rg = rad(ga);
        let mut out = vec![];
        for ki in tree.ball(ga.det.x_px, ga.det.y_px, r_max * 1.3 + 2.0 * rg + 2.0) {
            if !allow(ki) || ki == g {
                continue;
            }
            let k = &all[ki];
            let rk = rad(k);
            if size_max.is_some_and(|s| rk > s * rg) || size_min.is_some_and(|s| rg >= s * rk) {
                continue;
            }
            let dist = (ga.det.x_px - k.det.x_px).hypot(ga.det.y_px - k.det.y_px);
            if dist < 0.5 * rg.max(rk) || dist > 1.3 * rk + 2.0 * rg + 2.0 {
                continue;
            }
            let kc = &k.contour;
            let n = kc.th.len();
            let tol = (0.15 * rk).max(0.6);
            let mut hit = 0usize;
            for (&x, &y) in px.iter().zip(&py) {
                let phi = (y - kc.cy).atan2(x - kc.cx).rem_euclid(2.0 * PI);
                let uu = phi / (2.0 * PI) * n as f64;
                let fl = uu.floor();
                let i0 = (fl as i64).rem_euclid(n as i64) as usize;
                let t = uu - fl;
                let rk_phi = (1.0 - t) * kc.rad[i0] + t * kc.rad[(i0 + 1) % n];
                if ((x - kc.cx).hypot(y - kc.cy) - rk_phi).abs() < tol {
                    hit += 1;
                }
            }
            out.push(hit as f64 / px.len() as f64);
        }
        out
    };

    // gaps: most of the ridge lies on long arcs of larger confirmed rings; check from the largest
    let tree = index(&kept);
    let mut order: Vec<usize> = (0..kept.len()).collect();
    order.sort_by(|&a, &b| {
        (-kept[a].det.d_center_nm, -kept[a].det.score)
            .partial_cmp(&(-kept[b].det.d_center_nm, -kept[b].det.score))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let confirmed = std::cell::RefCell::new(vec![false; kept.len()]);
    let mut is_gap = vec![false; kept.len()];
    for &g in &order {
        let arcs: Vec<f64> = {
            let conf = confirmed.borrow();
            on_contours(g, &kept, &tree, &|k| conf[k], None, Some(0.85))
                .into_iter()
                .filter(|&f| f >= 0.2)
                .collect()
        };
        let sum: f64 = arcs.iter().sum();
        let mx = arcs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if (arcs.len() >= 2 && sum >= 0.5) || (!arcs.is_empty() && mx >= 0.45) {
            is_gap[g] = true;
        } else {
            confirmed.borrow_mut()[g] = true;
        }
    }
    let mut next = vec![];
    let mut gaps = vec![];
    for (g, gp) in kept.into_iter().zip(&is_gap) {
        if *gp {
            gaps.push(g);
        } else {
            next.push(g);
        }
    }
    // rejected in the order the gaps were found
    let mut gap_order: Vec<(usize, Acc)> = vec![];
    {
        let gap_idx: Vec<usize> = (0..is_gap.len()).filter(|&i| is_gap[i]).collect();
        let pos: Vec<usize> = gap_idx
            .iter()
            .map(|i| order.iter().position(|o| o == i).unwrap())
            .collect();
        for (pp, g) in pos.into_iter().zip(gaps) {
            gap_order.push((pp, g));
        }
        gap_order.sort_by_key(|x| x.0);
    }
    for (_, g) in gap_order {
        push(rejected, g, "隙間(稜線が周りのリングのリム)".into());
    }
    let mut kept = next;

    // empty space surrounded by small rings
    let tree = index(&kept);
    let mut composite = vec![false; kept.len()];
    for gi in 0..kept.len() {
        let g = &kept[gi];
        let rr = rad(g);
        let n_small = tree
            .ball(g.det.x_px, g.det.y_px, rr + 1.3 * r_max)
            .into_iter()
            .filter(|&ki| {
                let k = &kept[ki];
                ki != gi
                    && rad(k) < 0.7 * rr
                    && (g.det.x_px - k.det.x_px).hypot(g.det.y_px - k.det.y_px)
                        < rr + rad_out(k).max(rad(k) + 1.0)
            })
            .count();
        let s: f64 = on_contours(gi, &kept, &tree, &|_| true, Some(0.7), None)
            .iter()
            .sum();
        if n_small >= 3 || s >= 0.5 {
            composite[gi] = true;
        }
    }
    if composite.iter().any(|&c| c) {
        let mut next = vec![];
        let mut comp = vec![];
        for (g, c) in kept.into_iter().zip(composite) {
            if c {
                comp.push(g);
            } else {
                next.push(g);
            }
        }
        for g in comp {
            push(rejected, g, "小さいリングの集まり".into());
        }
        kept = next;
    }

    let mut hmax = p.max_rim_height_nm;
    if kept.len() >= 5 {
        let hs: Vec<f64> = kept.iter().map(|g| g.det.rim_height_nm).collect();
        let h_med = median(&hs);
        if hmax.is_none() {
            hmax = Some(3.0 * h_med);
        }
        let hmin = p.min_rim_height_frac * percentile(&hs, 75.0);
        let (ok, low): (Vec<Acc>, Vec<Acc>) =
            kept.into_iter().partition(|g| g.det.rim_height_nm >= hmin);
        kept = ok;
        for g in low {
            push(
                rejected,
                g,
                format!("リムが低すぎる (< {} nm、雑音とみなす)", fmt_g(hmin, 3)),
            );
        }
    }
    if let Some(hmax) = hmax {
        let (ok, high): (Vec<Acc>, Vec<Acc>) =
            kept.into_iter().partition(|g| g.det.rim_height_nm <= hmax);
        kept = ok;
        for g in high {
            push(
                rejected,
                g,
                format!("リムが高すぎる (> {} nm、凝集塊とみなす)", fmt_g(hmax, 3)),
            );
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_g_like_python() {
        assert_eq!(fmt_g(0.123456, 3), "0.123");
        assert_eq!(fmt_g(12.0, 3), "12");
        assert_eq!(fmt_g(1234.5, 3), "1.23e+03");
        assert_eq!(fmt_g(0.00001234, 2), "1.2e-05");
        assert_eq!(fmt_g(0.5, 2), "0.5");
    }

    #[test]
    fn closed_path_follows_a_ridge() {
        // ridge at k = 3 + (i % 2) on a 10-direction, 8-state cost
        let (n, k) = (10, 8);
        let mut u = vec![1.0; n * k];
        for i in 0..n {
            u[i * k + 3 + i % 2] = -1.0;
        }
        let path = closed_ridge_path(&u, n, k, 2, 0.1);
        for i in 0..n {
            assert_eq!(path[i], 3 + i % 2);
        }
    }

    #[test]
    fn polygon_geometry_of_a_circle() {
        let th = linspace(0.0, 2.0 * PI, 72, false);
        let r = vec![5.0; 72];
        assert!((area_radius(&r) - 5.0).abs() < 0.01);
        assert!((polygon_axis_ratio(&th, &r) - 1.0).abs() < 1e-9);
        let (cx, cy) = centroid(3.0, 4.0, &th, &r);
        assert!((cx - 3.0).abs() < 1e-9 && (cy - 4.0).abs() < 1e-9);
    }
}
