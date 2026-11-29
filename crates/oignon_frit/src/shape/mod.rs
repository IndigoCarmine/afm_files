//! Method S: shape fit of the rim ridge, circle + harmonic distortion (port of `afmdb/ring_shape.py`,
//! `method="image"`, `init="circle"`).
//!
//! Each accepted ring's rim ridge is `r(φ) = r0 + Σ_{n=2..N} (a_n cos nφ + b_n sin nφ)` (φ in pixel
//! coordinates, from x = column towards y = row, downwards). The model fitted to the window pixels is a
//! torus whose ridge follows r(φ): a skewed Gaussian cross-section (inner σ w(1 − s), outer w(1 + s)),
//! height h(1 + c1 cosφ + s1 sinφ + c2 cos2φ + s2 sin2φ), on a local plane; integrated over the pixel area
//! (`oversample`) and optionally blurred (`psf_px`). Neighbouring rings (drawn from the previous sweep's
//! fits) are combined with max; `sweeps` Jacobi sweeps, rings in parallel within a sweep. Robust (soft L1)
//! bounded trust-region fit ([`lsq`]). The order is chosen by BIC among N = 1 … N_max, and only the
//! significant harmonics are kept in the contour.
//!
//! Not ported: `method="contour"` and `init="contour"` (not used by ring tune; with the default
//! `init="circle"` the contour fit of `_init_fit` is computed but never used).

mod lsq;
pub mod model;

use crate::grid::Grid;
use crate::spatial::PointIndex;
use crate::stats::{median, percentile};
use crate::types::{FinalRing, ShapeFit};
use model::{fit_image, torus, Patch, Torus};
use rayon::prelude::*;

/// 1.1774: position of the half maximum of a Gaussian / σ.
pub const K_HALF: f64 = 1.177_410_022_515_474_6;

/// Order selection (`ShapeParams.select`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    /// BIC over N = 1 … N_max, then keep the significant harmonics of the chosen fit
    Bic,
    /// keep the significant harmonics of the N_max fit
    Sig,
}

/// Settings (`ShapeParams` of ring_shape.py, same defaults; `method`, `init`, `n_rays` omitted, see the
/// module docs).
#[derive(Clone, Debug)]
pub struct ShapeParams {
    /// upper limit of the harmonic order
    pub n_max: usize,
    /// shortest resolvable wavelength along the rim [px]; N_max = floor(2π·r0 / this)
    pub lambda_min_px: f64,
    pub select: Select,
    /// BIC penalty factor
    pub bic_penalty: f64,
    /// Tikhonov: σ of the prior on coefficient / r0
    pub ridge: f64,
    /// significant: A_n ≥ sig_k·σ(A_n)
    pub sig_k: f64,
    /// factor on the Jacobian σ(A_n) (calibrated on simulated images)
    pub sigma_inflate: f64,
    /// significant: A_n ≥ floor[n − 2] (the last value for larger n)
    pub floor: Vec<f64>,
    /// PSF σ (px) of the blur already applied to the image. `None` is taken as 0 (Python falls back to
    /// `RingParams.smooth_nm / nm_per_px` for `RingResult.z`; pass it explicitly).
    pub psf_px: Option<f64>,
    /// window radius = r max + this × w_out + 1 px
    pub margin_w: f64,
    /// harmonic order of the rim height (0..=2)
    pub height_harmonics: usize,
    /// different inner / outer widths
    pub skew: bool,
    /// draw the neighbours from the previous sweep and combine with max
    pub neighbours: bool,
    pub sweeps: usize,
    pub oversample: usize,
    /// rim height min / max below this: no distortion is significant
    pub min_rim_frac: f64,
    /// skip rings whose window lies less than this inside the image
    pub min_inside: f64,
    pub max_nfev: usize,
    /// centre shift ≤ this × r
    pub max_shift: f64,
    /// r0 / r range
    pub r_range: (f64, f64),
    /// |a_n|, |b_n| ≤ this × r
    pub max_coef: f64,
    /// rim σ ≤ max(1.5 px, this × r)
    pub max_w_frac: f64,
    /// samples of the contour geometry (area, perimeter, Feret)
    pub n_samples: usize,
}

impl Default for ShapeParams {
    fn default() -> Self {
        Self {
            n_max: 4,
            lambda_min_px: 4.0,
            select: Select::Bic,
            bic_penalty: 2.0,
            ridge: 0.3,
            sig_k: 3.0,
            sigma_inflate: 1.8,
            floor: vec![0.07, 0.05, 0.05],
            psf_px: None,
            margin_w: 2.5,
            height_harmonics: 2,
            skew: true,
            neighbours: true,
            sweeps: 2,
            oversample: 2,
            min_rim_frac: 0.35,
            min_inside: 0.7,
            max_nfev: 60,
            max_shift: 0.4,
            r_range: (0.7, 1.35),
            max_coef: 0.3,
            max_w_frac: 1.2,
            n_samples: 360,
        }
    }
}

/// Geometry of `r(θ) = r0 + offset + Σ(a_n cos nθ + b_n sin nθ)` (`contour_geometry`).
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub mean_d: f64,
    pub area_d: f64,
    pub perimeter: f64,
    pub feret_max: f64,
    pub feret_min: f64,
}

/// `contour_geometry(r0, coef, n_samples, offset)`; `coef` = [(a_2, b_2), (a_3, b_3), …] (absolute).
pub fn contour_geometry(r0: f64, coef: &[(f64, f64)], n_samples: usize, offset: f64) -> Geometry {
    let ns = n_samples;
    let mut xs = Vec::with_capacity(ns);
    let mut ys = Vec::with_capacity(ns);
    for i in 0..ns {
        let th = i as f64 * (std::f64::consts::TAU / ns as f64);
        let mut r = r0 + offset;
        for (k, &(a, b)) in coef.iter().enumerate() {
            let n = (k + 2) as f64;
            r += a * (n * th).cos() + b * (n * th).sin();
        }
        let r = r.max(0.0);
        xs.push(r * th.cos());
        ys.push(r * th.sin());
    }
    let mut area = 0.0;
    let mut per = 0.0;
    for i in 0..ns {
        let j = (i + 1) % ns;
        area += xs[i] * ys[j] - xs[j] * ys[i];
        per += (xs[j] - xs[i]).hypot(ys[j] - ys[i]);
    }
    let area = 0.5 * area.abs();
    let (mut fmax, mut fmin) = (f64::NEG_INFINITY, f64::INFINITY);
    for a in 0..180 {
        let ang = a as f64 * (std::f64::consts::PI / 180.0);
        let (s, c) = ang.sin_cos();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..ns {
            let p = c * xs[i] + s * ys[i];
            lo = lo.min(p);
            hi = hi.max(p);
        }
        fmax = fmax.max(hi - lo);
        fmin = fmin.min(hi - lo);
    }
    Geometry {
        mean_d: 2.0 * (r0 + offset),
        area_d: 2.0 * (area / std::f64::consts::PI).sqrt(),
        perimeter: per,
        feret_max: fmax,
        feret_min: fmin,
    }
}

/// `amplitudes(r0, coef, cov)`: (A_n, σ(A_n) (NaN without covariance), φ_n [deg]) for n = 2…
pub fn amplitudes(
    r0: f64,
    coef: &[(f64, f64)],
    cov: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nc = coef.len();
    let mut amp = Vec::with_capacity(nc);
    let mut err = vec![f64::NAN; nc];
    let mut ph = Vec::with_capacity(nc);
    for (k, &(a, b)) in coef.iter().enumerate() {
        let n = (k + 2) as f64;
        amp.push(a.hypot(b) / r0);
        ph.push((b.atan2(a).to_degrees() / n).rem_euclid(360.0 / n));
    }
    if let Some(cov) = cov {
        let dim = (cov.len() as f64).sqrt() as usize;
        if dim >= 2 * nc {
            for (k, &(a, b)) in coef.iter().enumerate() {
                let va = cov[2 * k * dim + 2 * k];
                let vb = cov[(2 * k + 1) * dim + 2 * k + 1];
                let cab = cov[2 * k * dim + 2 * k + 1];
                let m2 = a * a + b * b;
                let mut v = if m2 > 1e-12 * r0 * r0 {
                    (a * a * va + b * b * vb + 2.0 * a * b * cab) / m2
                } else {
                    0.5 * (va + vb)
                };
                if m2 < 4.0 * (va + vb) {
                    v = v.max(0.5 * (va + vb));
                }
                err[k] = v.max(0.0).sqrt() / r0;
            }
        }
    }
    (amp, err, ph)
}

/// Highest order resolvable on the rim (1 = circle only).
pub fn n_max_for(r0_px: f64, p: &ShapeParams) -> usize {
    let v = (2.0 * std::f64::consts::PI * r0_px / p.lambda_min_px).floor();
    (p.n_max as f64).min(v).max(1.0) as usize
}

fn floor_n(n: usize, p: &ShapeParams) -> f64 {
    if p.floor.is_empty() {
        return 0.0;
    }
    p.floor[(n - 2).min(p.floor.len() - 1)]
}

/// Rim height min / max of h(1 + c1 cosθ + s1 sinθ + c2 cos2θ + s2 sin2θ).
pub fn rim_fraction(hh: &[f64; 4]) -> f64 {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..360 {
        let th = i as f64 * (std::f64::consts::TAU / 360.0);
        let h = 1.0
            + hh[0] * th.cos()
            + hh[1] * th.sin()
            + hh[2] * (2.0 * th).cos()
            + hh[3] * (2.0 * th).sin();
        lo = lo.min(h);
        hi = hi.max(h);
    }
    lo.max(0.0) / hi.max(1e-12)
}

fn bic(f: &Torus, k: usize, pen: f64) -> f64 {
    let n = f.n_data.max(1) as f64;
    let ne = (n / f.corr.max(1.0)).max(k as f64 + 1.0);
    ne * (f.rss.max(1e-12) / n).ln() + pen * k as f64 * ne.ln()
}

fn select(fits: &[(usize, Torus)], nmax: usize, p: &ShapeParams, n_other: usize) -> usize {
    if p.select == Select::Sig {
        return nmax;
    }
    let mut best = 1;
    let mut bb: Option<f64> = None;
    for (n, f) in fits {
        if !f.ok {
            continue;
        }
        let b = bic(f, n_other + 2 * (n - 1), p.bic_penalty);
        if bb.is_none_or(|v| b < v - 1e-9) {
            best = *n;
            bb = Some(b);
        }
    }
    best
}

fn round_to(x: f64, d: i32) -> f64 {
    let s = 10f64.powi(d);
    (x * s).round() / s
}

/// `_shape_fields`: the output of one ring from the selected fit and the N_max fit.
fn shape_fields(fit: &Torus, full: &Torus, nmax: usize, f_nm: f64, p: &ShapeParams) -> ShapeFit {
    let (amp, mut err, ph) = amplitudes(full.r0, &full.coef, full.cov.as_deref());
    for e in err.iter_mut() {
        *e *= p.sigma_inflate;
    }
    let mut sig: Vec<usize> = (0..amp.len())
        .filter(|&k| {
            let e = if err[k].is_finite() {
                err[k]
            } else {
                f64::INFINITY
            };
            amp[k] >= p.sig_k * e && amp[k] >= floor_n(k + 2, p)
        })
        .map(|k| k + 2)
        .collect();
    let rim = rim_fraction(&full.hh);
    let mut fit = fit.clone();
    if rim < p.min_rim_frac {
        sig.clear();
        fit.coef.clear();
    }
    let (mut coef, src): (Vec<(f64, f64)>, &Torus) = match p.select {
        Select::Sig => (
            (2..=nmax)
                .map(|n| {
                    if sig.contains(&n) {
                        full.coef[n - 2]
                    } else {
                        (0.0, 0.0)
                    }
                })
                .collect(),
            full,
        ),
        Select::Bic => (
            fit.coef
                .iter()
                .enumerate()
                .map(|(k, &c)| {
                    if sig.contains(&(k + 2)) {
                        c
                    } else {
                        (0.0, 0.0)
                    }
                })
                .collect(),
            &fit,
        ),
    };
    let order = (0..coef.len())
        .filter(|k| sig.contains(&(k + 2)))
        .map(|k| k + 2)
        .max()
        .unwrap_or(1);
    coef.truncate(order - 1);
    let (r0, x, y) = (src.r0, src.x, src.y);
    let geo = contour_geometry(r0, &coef, p.n_samples, 0.0);
    let geo_o = contour_geometry(r0, &coef, p.n_samples, K_HALF * src.w_out());
    ShapeFit {
        order,
        n_max: nmax,
        coef: coef
            .iter()
            .enumerate()
            .map(|(k, &(a, b))| (k + 2, round_to(a / r0, 5), round_to(b / r0, 5)))
            .collect(),
        amp: amp
            .iter()
            .enumerate()
            .map(|(k, &a)| (k + 2, round_to(a, 5)))
            .collect(),
        amp_err: err
            .iter()
            .enumerate()
            .map(|(k, &e)| {
                (
                    k + 2,
                    if e.is_finite() {
                        round_to(e, 5)
                    } else {
                        f64::NAN
                    },
                )
            })
            .collect(),
        phase_deg: ph
            .iter()
            .enumerate()
            .map(|(k, &v)| (k + 2, round_to(v, 2)))
            .collect(),
        sig,
        x_px: x,
        y_px: y,
        r0_px: r0,
        d_mean_nm: geo.mean_d * f_nm,
        d_area_nm: geo.area_d * f_nm,
        perimeter_nm: geo.perimeter * f_nm,
        feret_max_nm: geo.feret_max * f_nm,
        feret_min_nm: geo.feret_min * f_nm,
        d_outer_mean_nm: Some(geo_o.mean_d * f_nm),
        d_outer_area_nm: Some(geo_o.area_d * f_nm),
        w_nm: src.w * f_nm,
        resid_nm: src.resid,
        rim_frac: round_to(rim, 3),
    }
}

/// `_init_fit` (the circle start; the contour fit is not needed with `init="circle"`): (base, N_max).
fn init_fit(g: &FinalRing, f_nm: f64, p: &ShapeParams) -> (Torus, usize) {
    let r0 = g.d_center_nm / 2.0 / f_nm;
    let w = match g.d_outer_nm {
        Some(d) if d > g.d_center_nm => (d - g.d_center_nm) / 2.0 / f_nm / K_HALF,
        _ => 0.3 * r0,
    };
    let w = w.max(0.5).min((0.5 * r0).max(0.6));
    (Torus::circle(g.x_px, g.y_px, r0, w), n_max_for(r0, p))
}

/// `_height_init`: rim height and background level from the window pixels.
fn height_init(f: &Torus, pt: &Patch) -> Torus {
    let (mut rim, mut out) = (vec![], vec![]);
    for i in 0..pt.z.len() {
        let d = (pt.x[i] - f.x).hypot(pt.y[i] - f.y);
        if (d - f.r0).abs() <= (0.7 * f.w).max(0.7) {
            rim.push(pt.z[i]);
        }
        if d >= f.r0 + 2.0 * f.w {
            out.push(pt.z[i]);
        }
    }
    let b0 = if out.len() >= 5 {
        percentile(&out, 30.0)
    } else {
        percentile(&pt.z, 10.0)
    };
    let h = if !rim.is_empty() {
        median(&rim) - b0
    } else {
        percentile(&pt.z, 90.0) - b0
    };
    Torus {
        h: h.max(0.05),
        bg: [b0, 0.0, 0.0],
        hh: [0.0; 4],
        s: 0.0,
        ..f.clone()
    }
}

/// Output of one ring in one sweep: the N_max fit, and on the last sweep (selected fit, N_max fit, N_max).
type TaskOut = (Option<Torus>, Option<(Torus, Torus, usize)>);

#[allow(clippy::too_many_arguments)]
fn fit_task(
    img: &Grid,
    geom: (f64, f64, f64, f64),
    init: &Torus,
    nb: &[&Torus],
    nmax: usize,
    sig: f64,
    psf: f64,
    p: &ShapeParams,
    last: bool,
) -> TaskOut {
    let (cx, cy, rad, r_ref) = geom;
    let refc = (cx, cy, r_ref);
    let nh = p.height_harmonics.min(2);
    let pt = Patch::new(img, cx, cy, rad, p.oversample, psf);
    let mut lay: Option<Vec<f64>> = None;
    for fj in nb {
        let (t, _) = torus(fj, &pt.xs, &pt.ys, nh, p.skew, false);
        lay = Some(match lay {
            None => t,
            Some(l) => l.iter().zip(&t).map(|(a, b)| a.max(*b)).collect(),
        });
    }
    // raise the order from 1 (circle), each from the previous solution
    let mut fits: Vec<(usize, Torus)> = vec![];
    let mut prev = Torus {
        coef: vec![],
        ..init.clone()
    };
    for n in 1..=nmax {
        let f = fit_image(&pt, &prev, n, lay.as_deref(), sig, p, refc);
        if !f.ok {
            break;
        }
        fits.push((n, f.clone()));
        prev = f;
    }
    let Some(full) = fits
        .iter()
        .find(|(n, _)| *n == nmax)
        .map(|(_, f)| f.clone())
    else {
        return (None, None);
    };
    if !last {
        return (Some(full), None);
    }
    if p.select == Select::Bic {
        for n in 1..nmax {
            if !fits.iter().any(|(m, _)| *m == n) {
                let start = Torus {
                    coef: full.coef[..n - 1].to_vec(),
                    ..full.clone()
                };
                let f = fit_image(&pt, &start, n, lay.as_deref(), sig, p, refc);
                fits.push((n, f));
            }
        }
    }
    let k_other = 3 + 2 + p.skew as usize + 2 * nh + 3;
    let sel = select(&fits, nmax, p, k_other);
    let sf = fits
        .iter()
        .find(|(n, _)| *n == sel)
        .map(|(_, f)| f.clone())
        .unwrap_or_else(|| full.clone());
    (Some(full.clone()), Some((sf, full, nmax)))
}

/// Fit every ring's shape (`ring_shape.refine` with `method="image"`).
///
/// Inputs as in the ring tune path (`ringtune.core.finalize` → `refine(res, ShapeParams(psf_px=psf_px))`
/// with `front` and `z` unset): `img` is `res.z`, the front end's smoothed height `zs`; `sigma` is
/// `res.sigma_nm`, the noise σ given to `finalize`; the blur is `p.psf_px` (`finalize` default 0, the
/// ring tune worker passes `smooth_nm·k / nm_per_px`). The rings' `x_px`, `y_px`, `d_center_nm` and
/// `d_outer_nm` (after the centre fit) are used. Returns one entry per ring, `None` where the window
/// leaves the image or the fit failed (the ring then stays a circle). Rings are fitted in parallel within
/// a sweep; the result does not depend on the thread count.
pub fn refine(
    rings: &[FinalRing],
    img: &Grid,
    nm_per_px: f64,
    sigma: f64,
    p: &ShapeParams,
) -> Vec<Option<ShapeFit>> {
    let f = nm_per_px;
    let psf = p.psf_px.unwrap_or(0.0);
    let sig = sigma;
    let n = rings.len();
    let inits: Vec<(Torus, usize)> = rings.iter().map(|g| init_fit(g, f, p)).collect();
    let mut cur: Vec<Option<Torus>> = vec![None; n];
    let mut geom: Vec<Option<(f64, f64, f64, f64)>> = vec![None; n];
    for (i, (base, _)) in inits.iter().enumerate() {
        let cf = base;
        let rad = cf.r0 + p.margin_w * cf.w_out() + 1.0;
        let pt = Patch::new(img, cf.x, cf.y, rad, p.oversample, psf);
        if pt.inside_frac < p.min_inside || pt.z.len() < 20 {
            continue;
        }
        geom[i] = Some((base.x, base.y, rad, base.r0));
        cur[i] = Some(height_init(cf, &pt));
    }
    let xy: Vec<(f64, f64)> = rings.iter().map(|g| (g.x_px, g.y_px)).collect();
    let reach: Vec<f64> = cur
        .iter()
        .map(|c| c.as_ref().map_or(0.0, |c| c.r0 + 3.0 * c.w_out()))
        .collect();
    let reach_max = reach.iter().cloned().fold(0.0, f64::max);
    let tree = PointIndex::new(xy.clone(), (2.0 * reach_max + 1.0).max(1.0));
    let nbrs: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            if cur[i].is_none() || !p.neighbours {
                return vec![];
            }
            tree.ball(xy[i].0, xy[i].1, reach[i] + reach_max + 1.0)
                .into_iter()
                .filter(|&j| {
                    j != i
                        && cur[j].is_some()
                        && (xy[j].0 - xy[i].0).hypot(xy[j].1 - xy[i].1) < reach[i] + reach[j]
                })
                .collect()
        })
        .collect();
    let todo: Vec<usize> = (0..n).filter(|&i| cur[i].is_some()).collect();
    let mut fin: Vec<Option<(Torus, Torus, usize)>> = vec![None; n];
    let sweeps = p.sweeps.max(1);
    for sweep in 0..sweeps {
        let last = sweep == sweeps - 1;
        let done: Vec<(usize, TaskOut)> = todo
            .par_iter()
            .map(|&i| {
                let nb: Vec<&Torus> = nbrs[i].iter().map(|&j| cur[j].as_ref().unwrap()).collect();
                let out = fit_task(
                    img,
                    geom[i].unwrap(),
                    cur[i].as_ref().unwrap(),
                    &nb,
                    inits[i].1,
                    sig,
                    psf,
                    p,
                    last,
                );
                (i, out)
            })
            .collect();
        for (i, (full, fo)) in done {
            if let Some(full) = full {
                cur[i] = Some(full);
            }
            if last {
                fin[i] = fo;
            }
        }
    }
    fin.into_iter()
        .map(|o| o.map(|(sel, full, nmax)| shape_fields(&sel, &full, nmax, f, p)))
        .collect()
}

/// Closed rim contour of a fit, `n` points (x_px, y_px) (`contour_xy`).
pub fn contour(fit: &ShapeFit, n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let th = i as f64 * (std::f64::consts::TAU / n as f64);
            let r = fit.radius_at(th);
            (fit.x_px + r * th.cos(), fit.y_px + r * th.sin())
        })
        .collect()
}

/// Outer contour (rim outer half maximum, `contour_xy(outer=True)`); `None` without the outer diameter.
pub fn contour_outer(fit: &ShapeFit, n: usize, nm_per_px: f64) -> Option<Vec<(f64, f64)>> {
    let off = (fit.d_outer_mean_nm? - fit.d_mean_nm) / 2.0 / nm_per_px;
    Some(
        (0..n)
            .map(|i| {
                let th = i as f64 * (std::f64::consts::TAU / n as f64);
                let r = fit.radius_at(th) + off;
                (fit.x_px + r * th.cos(), fit.y_px + r * th.sin())
            })
            .collect(),
    )
}
