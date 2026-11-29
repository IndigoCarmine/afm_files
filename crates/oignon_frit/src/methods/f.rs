//! Method F (port of `afmdb/ringmethods/f.py` `detect_rings_prepared`): dark-centre radial symmetry and holes
//! measured against the local surface (for rings sitting on islands and aggregates).
//!
//! * local surface `S` = grey opening with a disk of radius `surface_nm` (islands and the substrate stay, rings
//!   vanish); `Z = zs − S` does not depend on the island height. Black top-hat `B` = closing − height is a
//!   positive peak in a hole whose height is the hole depth alone;
//! * candidates: local maxima of `B` and of the dark-centre fast radial symmetry transform of `Z`
//!   (Loy & Zelinsky 2003); a fast 16-direction enclosure test; a watershed of `Z` with the hole cores of `B` as
//!   markers;
//! * fit: method C's basin fit on `Z` with F's options (`near_top`, `shoulders`), the inner-slope gradient
//!   direction test (`min_symmetry`), relaxed shape rules for strong holes, H's multi-channel check; the
//!   diameters are re-measured on `zs` minus a larger-disk opening (`measure_surface_nm`);
//! * then the size-outlier rule, the mutual post-filter of C/H ([`post_filter`]) and the tip deconvolution.

use super::c::{self, reject_reason, ring_from_fit, Check};
use super::h::evidence_check;
use crate::core::basin::{Basin, BasinFit, BasinOptions};
use crate::core::postfilter::{fmt_g, post_filter, PostParams};
use crate::core::rays::{argmin_abs, crossing};
use crate::core::tip::{deconvolve_rings, Deconv, TipRing};
use crate::front::Front;
use crate::grid::{Grid, Labels, Mask, Mode};
use crate::linalg::robust_circle;
use crate::ndimage::gaussian::{delta_response, gaussian_filter, gaussian_filter_order};
use crate::ndimage::label::label;
use crate::ndimage::morph::{grey_closing_disk, grey_opening_disk};
use crate::ndimage::rank::rank_disk;
use crate::ndimage::spline::{linear_at, Spline};
use crate::ndimage::watershed::watershed;
use crate::spatial::PointIndex;
use crate::stats::{arange, linspace, median, percentile, rint};
use crate::types::{Detection, MethodResult, Rejected};
use rayon::prelude::*;

/// Settings (`RingParams` of f.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    pub smooth_nm: f64,
    pub h_sigma: f64,
    pub open_seeds: bool,
    pub k_sigma: f64,
    pub n_rays: usize,
    pub rim_rel_frac: f64,
    pub min_completeness: f64,
    pub max_resid_frac: f64,
    pub max_resid_floor_px: f64,
    pub min_axis_ratio: f64,
    pub min_dip_frac: f64,
    pub max_tri: f64,
    pub max_rim_cv: f64,
    pub max_rim_height_nm: Option<f64>,
    pub min_rim_height_frac: f64,
    pub flatten_rows: bool,
    /// blind tip estimation → erosion → `d_outer_deconv_nm`
    pub deconv_tip: bool,
    pub tip_half_nm: f64,
    pub tip_fit_nm: f64,
    /// use Peak Force Error for the x derivative (front end)
    pub use_error: bool,
    pub min_grad_ncc: f64,
    pub min_tr_ratio: f64,
    /// mask and inpaint scan scars (front end)
    pub mask_scars: bool,
    /// radius of the disk whose opening is the local surface for detection (larger than rings, smaller than
    /// islands)
    pub surface_nm: f64,
    /// radius of the disk of the local surface the diameters are measured against
    pub measure_surface_nm: f64,
    /// radius of the closing disk of the black top-hat (also used ×1.6)
    pub hole_close_nm: f64,
    /// candidates: local maxima of the top-hat ≥ this·σ (radial-symmetry maxima: half of it)
    pub cand_tophat_sigma: f64,
    /// restrict the ridge search to watershed basins of the hole cores
    pub basins: bool,
    /// take the "shoulder" as the ridge in rays where the rim is swallowed by an island slope
    pub shoulders: bool,
    /// fast pre-selection: fraction of 16 directions with a point 0.5·k_sigma·σ above the centre
    pub min_enclosure: f64,
    /// refit candidates that fail on `Z` on the height image
    pub retry_raw: bool,
    /// reject rings larger than this × the median that are not cleanly closed (0 = off)
    pub size_outlier: f64,
    /// lower bound of the fraction of 12 sectors whose inner-slope gradient points outwards
    pub min_symmetry: f64,
    /// strong hole: contrast ≥ this·σ and ≥ 90 % outward gradient → relaxed shape rules
    pub strong_k_sigma: f64,
    pub strong_resid_frac: f64,
    pub strong_min_completeness: f64,
    /// measure the ridge and outer diameter on height − local surface
    pub measure_on_surface: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            h_sigma: 2.0,
            open_seeds: true,
            k_sigma: 6.0,
            n_rays: 72,
            rim_rel_frac: 0.4,
            min_completeness: 0.5,
            max_resid_frac: 0.15,
            max_resid_floor_px: 0.5,
            min_axis_ratio: 0.6,
            min_dip_frac: 0.3,
            max_tri: 0.2,
            max_rim_cv: 0.6,
            max_rim_height_nm: None,
            min_rim_height_frac: 0.3,
            flatten_rows: true,
            deconv_tip: true,
            tip_half_nm: 10.0,
            tip_fit_nm: 2.0,
            use_error: true,
            min_grad_ncc: 0.25,
            min_tr_ratio: 0.25,
            mask_scars: true,
            surface_nm: 14.0,
            measure_surface_nm: 20.0,
            hole_close_nm: 6.0,
            cand_tophat_sigma: 3.5,
            basins: true,
            shoulders: true,
            min_enclosure: 0.75,
            retry_raw: false,
            size_outlier: 1.5,
            min_symmetry: 0.7,
            strong_k_sigma: 15.0,
            strong_resid_frac: 0.22,
            strong_min_completeness: 0.6,
            measure_on_surface: true,
        }
    }
}

impl Params {
    /// The fields of C's individual checks ([`reject_reason`]).
    pub fn core(&self) -> c::Params {
        c::Params {
            d_min_nm: self.d_min_nm,
            d_max_nm: self.d_max_nm,
            smooth_nm: self.smooth_nm,
            h_sigma: self.h_sigma,
            open_seeds: self.open_seeds,
            k_sigma: self.k_sigma,
            n_rays: self.n_rays,
            rim_rel_frac: self.rim_rel_frac,
            min_completeness: self.min_completeness,
            max_resid_frac: self.max_resid_frac,
            max_resid_floor_px: self.max_resid_floor_px,
            min_axis_ratio: self.min_axis_ratio,
            min_dip_frac: self.min_dip_frac,
            max_tri: self.max_tri,
            max_rim_cv: self.max_rim_cv,
            max_rim_height_nm: self.max_rim_height_nm,
            min_rim_height_frac: self.min_rim_height_frac,
            flatten_rows: self.flatten_rows,
        }
    }

    /// The front-end settings these parameters imply.
    pub fn front(&self) -> crate::front::FrontParams {
        crate::front::FrontParams {
            d_min_nm: self.d_min_nm,
            d_max_nm: self.d_max_nm,
            smooth_nm: self.smooth_nm,
            flatten_rows: self.flatten_rows,
            use_error: self.use_error,
            mask_scars: self.mask_scars,
        }
    }
}

/// A ring of F: the C/H fields (`base`; `d_center_nm` / `d_outer_nm` re-measured on the measuring surface) and
/// F's own fields.
#[derive(Clone, Debug, Default)]
pub struct Ring {
    pub base: c::Ring,
    /// fraction of sectors whose inner-slope gradient points outwards
    pub symmetry: Option<f64>,
    /// black top-hat at the centre
    pub tophat_nm: Option<f64>,
    /// radial symmetry at the centre / its 99th percentile over the image
    pub frst: Option<f64>,
    /// outer half-height diameter on the height image (no surface removed)
    pub d_outer_raw_nm: Option<f64>,
    /// accepted as a strong hole with relaxed shape rules
    pub relaxed: bool,
}

/// A rejected candidate: the ring if it was measured, the candidate position, the reason.
#[derive(Clone, Debug)]
pub struct RejectedRing {
    pub ring: Option<Ring>,
    pub x_px: f64,
    pub y_px: f64,
    pub reason: String,
}

/// Intermediate images (f.py `res.maps`).
#[derive(Clone, Debug)]
pub struct Maps {
    pub surface: Grid,
    pub tophat: Grid,
    pub frst: Grid,
    pub z_surface_removed: Grid,
}

/// Full result of method F.
#[derive(Clone, Debug)]
pub struct FResult {
    /// accepted rings sorted by (y, x)
    pub rings: Vec<Ring>,
    pub rejected: Vec<RejectedRing>,
    pub nm_per_px: f64,
    pub sigma_nm: f64,
    /// watershed basins of `Z`
    pub labels: Labels,
    pub warnings: Vec<String>,
    pub n_candidates: usize,
    pub maps: Maps,
    pub deconv: Option<Deconv>,
}

impl FResult {
    pub fn to_method_result(&self) -> MethodResult {
        let det = |g: &Ring| -> Detection { g.base.to_detection() };
        MethodResult {
            rings: self.rings.iter().map(det).collect(),
            rejected: self
                .rejected
                .iter()
                .map(|r| Rejected {
                    ring: r.ring.as_ref().map(det),
                    x_px: r.x_px,
                    y_px: r.y_px,
                    reason: r.reason.clone(),
                })
                .collect(),
            sigma_nm: self.sigma_nm,
            warnings: self.warnings.clone(),
        }
    }
}

/// f.py `local_surface(zs, nm_per_px, params)` → (local surface S, black top-hat B).
pub fn local_surface(zs: &Grid, nm_per_px: f64, p: &Params) -> (Grid, Grid) {
    let r_s = (p.surface_nm / nm_per_px).max(2.0);
    let r_h = (p.hole_close_nm / nm_per_px).max(1.5);
    let mut b = Grid::new(zs.w, zs.h);
    for r in [r_h, 1.6 * r_h] {
        let cl = grey_closing_disk(zs, r, Mode::Nearest);
        for ((bv, &c), &z) in b.data.iter_mut().zip(&cl.data).zip(&zs.data) {
            let v = c - z;
            // np.maximum(B, v, out=B)
            if v > *bv || v.is_nan() {
                *bv = v;
            }
        }
    }
    let surf = grey_opening_disk(zs, r_s, Mode::Nearest);
    (surf, b)
}

/// Gaussian derivatives `(∂/∂x, ∂/∂y)` with σ = `s` (mode nearest), as f.py takes them.
fn gradients(img: &Grid, s: f64) -> (Grid, Grid) {
    (
        gaussian_filter_order(img, s, 0, 1, Mode::Nearest),
        gaussian_filter_order(img, s, 1, 0, Mode::Nearest),
    )
}

/// f.py `frst_dark(img, radii, alpha, grad_sigma, min_mag)`: the dark-centre-only fast radial symmetry transform.
pub fn frst_dark(img: &Grid, radii: &[usize], alpha: f64, grad_sigma: f64, min_mag: f64) -> Grid {
    let (gx, gy) = gradients(img, grad_sigma);
    frst_dark_grad(&gx, &gy, radii, alpha, min_mag)
}

/// [`frst_dark`] from precomputed gradients.
pub fn frst_dark_grad(gx: &Grid, gy: &Grid, radii: &[usize], alpha: f64, min_mag: f64) -> Grid {
    let (cols, rows) = (gx.w, gx.h);
    let thr = min_mag.max(1e-12);
    // voting pixels in raster order (np.nonzero), as bincount accumulates them
    let mut votes: Vec<(f64, f64, f64)> = vec![]; // x, y, |g|
    let mut units: Vec<(f64, f64)> = vec![]; // g / |g|
    for y in 0..rows {
        for x in 0..cols {
            let (a, b) = (gx.get(x, y), gy.get(x, y));
            let m = a.hypot(b);
            if m > thr {
                votes.push((x as f64, y as f64, m));
                units.push((a / m, b / m));
            }
        }
    }
    let mut out = Grid::new(cols, rows);
    if votes.is_empty() || radii.is_empty() {
        return out;
    }
    let pow = |v: f64| if alpha == 2.0 { v * v } else { v.powf(alpha) };
    for &n in radii {
        let nf = n as f64;
        let mut o = vec![0.0f64; rows * cols];
        let mut mm = vec![0.0f64; rows * cols];
        for (v, u) in votes.iter().zip(&units) {
            let px = rint(v.0 - nf * u.0);
            let py = rint(v.1 - nf * u.1);
            if px >= 0.0 && px < cols as f64 && py >= 0.0 && py < rows as f64 {
                let idx = py as usize * cols + px as usize;
                o[idx] += 1.0;
                mm[idx] += v.2;
            }
        }
        let k = if n <= 1 { 9.9 } else { 8.0 };
        let f = Grid::from_vec(
            cols,
            rows,
            mm.iter()
                .zip(&o)
                .map(|(&m, &c)| (m / k) * pow(c.min(k) / k))
                .collect(),
        );
        let g = gaussian_filter(&f, 0.25 * nf, Mode::Constant);
        for (a, b) in out.data.iter_mut().zip(&g.data) {
            *a += b;
        }
    }
    let nr = radii.len() as f64;
    out.map(|v| v / nr)
}

/// f.py `_deriv_kernel_energy(s_px, order)`: Σ k² of the 2-D Gaussian derivative kernel.
fn deriv_kernel_energy(s_px: f64, order_y: usize, order_x: usize) -> f64 {
    let n = 2 * (4.0 * s_px.max(0.5)).ceil() as usize + 3;
    delta_response(n, s_px, order_y, order_x)
        .data
        .iter()
        .map(|v| v * v)
        .sum()
}

/// f.py `_symmetry(gx, gy, cx, cy, r)`: fraction of 12 sectors where the mean radial gradient component on the
/// inner slope (0.35..0.85·r) is positive (outwards = dark centre).
fn symmetry(gx: &Grid, gy: &Grid, cx: f64, cy: f64, r: f64) -> f64 {
    let n_sec = 12;
    let th = linspace(0.0, std::f64::consts::TAU, 6 * n_sec, false);
    let rr: Vec<f64> = [0.35, 0.5, 0.65, 0.85]
        .iter()
        .map(|f| f * r.max(1.0))
        .collect();
    let mut gr = vec![0.0; th.len()];
    for &q in &rr {
        for (t, g) in th.iter().zip(gr.iter_mut()) {
            let (c, s) = (t.cos(), t.sin());
            let (x, y) = (cx + q * c, cy + q * s);
            let a = linear_at(gx, x, y, Mode::Nearest);
            let b = linear_at(gy, x, y, Mode::Nearest);
            *g += a * c + b * s;
        }
    }
    let gr: Vec<f64> = gr.iter().map(|v| v / rr.len() as f64).collect();
    let pos = gr
        .chunks(6)
        .filter(|ch| ch.iter().sum::<f64>() / ch.len() as f64 > 0.0)
        .count();
    pos as f64 / n_sec as f64
}

/// f.py `_measure_at(basin, cx, cy, r)`: re-measure the ridge circle near radius `r` on the basin's image →
/// (centre-line radius, outer half-height radius or None); None when fewer than 1/3 of the rays have a ridge.
fn measure_at(basin: &Basin, cx: f64, cy: f64, r: f64) -> Option<(f64, Option<f64>)> {
    let s = basin.sample(cx, cy, Some(r), true);
    let rs = &s.rays.rs;
    let tol = (0.3 * r).max(1.0);
    let ok: Vec<usize> = (0..basin.th.len())
        .filter(|&i| s.rad[i].is_finite() && (s.rad[i] - r).abs() <= tol)
        .collect();
    if ok.len() < 6.max(basin.th.len() / 3) {
        return None;
    }
    let px: Vec<f64> = ok.iter().map(|&i| cx + s.rad[i] * basin.ct[i]).collect();
    let py: Vec<f64> = ok.iter().map(|&i| cy + s.rad[i] * basin.st[i]).collect();
    let (_, _, rc, _) = robust_circle(&px, &py);
    let mut out = vec![];
    for &i in &ok {
        let row = s.rays.row(i);
        let jp = argmin_abs(rs, s.rad[i]);
        let lim = s.rad[i] + r.max(2.0) + 2.0;
        let far: Vec<usize> = (0..rs.len())
            .filter(|&j| rs[j] > s.rad[i] && rs[j] <= lim)
            .collect();
        if let Some(&last) = far.last() {
            let b = far.iter().map(|&j| row[j]).fold(f64::INFINITY, f64::min);
            if let Some(ro) = crossing(row, rs, jp, last, 0.5 * (s.hgt[i] + b)) {
                out.push(ro);
            }
        }
    }
    let r_out = if out.len() as f64 >= 0.5 * ok.len() as f64 {
        Some(median(&out))
    } else {
        None
    };
    Some((rc, r_out))
}

/// f.py `_enclosure(Z, xs, ys, r_hi, level)`: per candidate, the fraction of 16 directions with a point at
/// radius 1..r_hi at least `level` above the centre (bilinear).
fn enclosure(z: &Grid, x: f64, y: f64, r_hi: f64, level: f64) -> f64 {
    let n = 16;
    let th = linspace(0.0, std::f64::consts::TAU, n, false);
    let rs = arange(1.0, r_hi + 1e-9, 0.5);
    let c = linear_at(z, x, y, Mode::Nearest);
    let hit = th
        .iter()
        .filter(|t| {
            let (ct, st) = (t.cos(), t.sin());
            let m = rs
                .iter()
                .map(|&r| linear_at(z, x + r * ct, y + r * st, Mode::Nearest))
                .fold(f64::NEG_INFINITY, f64::max);
            m - c >= level
        })
        .count();
    hit as f64 / n as f64
}

/// A hole-centre candidate: position (integer pixel), black top-hat and radial symmetry there.
#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub x: f64,
    pub y: f64,
    pub b: f64,
    pub fr: f64,
}

/// f.py `_candidates(B, Fr, sigma, params, r_min)`.
fn candidates(b: &Grid, fr: &Grid, sigma: f64, p: &Params, r_min: f64) -> Vec<Cand> {
    let rad = (0.6 * r_min).max(1.5);
    let mb = rank_disk(b, rad, true, Mode::Nearest);
    let mf = rank_disk(fr, rad, true, Mode::Nearest);
    let thr_f = percentile(&fr.data, 95.0);
    let mut pts = vec![];
    for i in 0..b.data.len() {
        let (bv, fv) = (b.data[i], fr.data[i]);
        let loc_b = bv == mb.data[i] && bv >= p.cand_tophat_sigma * sigma;
        let loc_f = fv == mf.data[i] && fv > thr_f && bv >= 0.5 * p.cand_tophat_sigma * sigma;
        if loc_b || loc_f {
            pts.push(Cand {
                x: (i % b.w) as f64,
                y: (i / b.w) as f64,
                b: bv,
                fr: fv,
            });
        }
    }
    if pts.is_empty() {
        return pts;
    }
    let f99 = percentile(&fr.data, 99.0).max(1e-12);
    let key = |c: &Cand| -(c.b / sigma) * (0.25 + (c.fr / f99).min(2.0));
    pts.sort_by(|a, b| {
        key(a)
            .partial_cmp(&key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let idx = PointIndex::new(pts.iter().map(|c| (c.x, c.y)).collect(), rad);
    let mut taken = vec![false; pts.len()];
    let mut out = vec![];
    for (i, c) in pts.iter().enumerate() {
        if taken[i] {
            continue;
        }
        for j in idx.ball(c.x, c.y, rad) {
            taken[j] = true;
        }
        out.push(*c);
    }
    out
}

/// One candidate fitted and judged (f.py `evaluate`), plus the re-measurements of an accepted one.
struct Eval {
    ring: Option<Ring>,
    why: String,
    /// crest points of the fit (accepted candidates)
    pts: (Vec<f64>, Vec<f64>),
    /// fitted centre
    centre: (f64, f64),
}

/// f.py `_detect_f(zs, sigma, nm_per_px, params, warnings, check)` on a preprocessed image (no tip
/// deconvolution).
pub fn detect_f(
    zs: &Grid,
    sigma: f64,
    nm_per_px: f64,
    p: &Params,
    check: Option<Check>,
) -> FResult {
    let sigma = sigma.max(1e-6);
    let r_min = (p.d_min_nm / 2.0 / nm_per_px).max(1.0);
    let r_max = (p.d_max_nm / 2.0 / nm_per_px).max(r_min);
    let (surf, b) = local_surface(zs, nm_per_px, p);
    let z = if p.measure_on_surface {
        zs.sub(&surf)
    } else {
        zs.clone()
    };
    let (gx, gy) = gradients(&z, 0.7);
    let g_noise = sigma * deriv_kernel_energy(0.7, 0, 1).sqrt();
    let radii: Vec<usize> = (2..=((0.7 * r_max).ceil().max(6.0) as usize)).collect();
    let fr = frst_dark_grad(&gx, &gy, &radii, 2.0, 2.0 * g_noise);
    let f99 = percentile(&fr.data, 99.0).max(1e-12);
    let cands = candidates(&b, &fr, sigma, p, r_min);
    let (rows, cols) = (zs.h, zs.w);

    let mut rejected: Vec<RejectedRing> = vec![];
    let enc: Vec<f64> = cands
        .par_iter()
        .map(|c| enclosure(&z, c.x, c.y, 1.3 * r_max + 1.0, 0.5 * p.k_sigma * sigma))
        .collect();
    let mut keep: Vec<Cand> = vec![];
    for (c, &e0) in cands.iter().zip(&enc) {
        if e0 < p.min_enclosure {
            rejected.push(RejectedRing {
                ring: None,
                x_px: c.x,
                y_px: c.y,
                reason: format!("リムに囲まれていない (囲まれた方向 {e0:.2})"),
            });
        } else {
            keep.push(*c);
        }
    }
    // basins: watershed of Z; markers = the hole cores of B containing a candidate, and the other candidates
    let labels = if p.basins && !keep.is_empty() {
        let mx = rank_disk(&b, r_min + 1.0, true, Mode::Nearest);
        let core = Mask::from_fn(cols, rows, |x, y| {
            let v = b.get(x, y);
            v >= p.cand_tophat_sigma * sigma && v >= 0.4 * mx.get(x, y)
        });
        let (comp, ncomp) = label(&core, true);
        let ids: Vec<u32> = keep
            .iter()
            .map(|c| comp.get(c.x as usize, c.y as usize))
            .collect();
        let mut used = vec![false; ncomp + 1];
        for &i in &ids {
            used[i as usize] = true;
        }
        let mut markers = Labels::new(cols, rows);
        for (m, &v) in markers.data.iter_mut().zip(&comp.data) {
            if v > 0 && used[v as usize] {
                *m = v;
            }
        }
        let mut next = ncomp as u32 + 1;
        for (c, &id) in keep.iter().zip(&ids) {
            if id == 0 {
                markers.data[c.y as usize * cols + c.x as usize] = next;
                next += 1;
            }
        }
        watershed(&z, &markers)
    } else {
        Labels {
            w: cols,
            h: rows,
            data: vec![1; cols * rows],
        }
    };
    let coef = Spline::from_filtered(&z, Mode::Nearest);
    let (raw_coef, zm_coef) = if p.measure_on_surface {
        let r_m = (p.measure_surface_nm / nm_per_px).max(2.0);
        let zm = zs.sub(&grey_opening_disk(zs, r_m, Mode::Nearest));
        let cm = Spline::from_filtered(&zm, Mode::Nearest);
        (
            Some(Spline::from_filtered(zs, Mode::Nearest)),
            Some((zm, cm)),
        )
    } else {
        (None, None)
    };
    let cp = p.core();
    let strong_cp = c::Params {
        max_resid_frac: p.strong_resid_frac,
        ..cp.clone()
    };
    let fit_opt = BasinOptions {
        min_top: 0.6 * p.k_sigma * sigma,
        near_top: true,
        shoulders: p.shoulders,
    };

    // one candidate on image `img` (bilinear) / `img_coef` (cubic): (Ring, fit) or the reason
    let evaluate = |img: &Grid,
                    img_coef: &Spline,
                    x0: f64,
                    y0: f64,
                    own: u32|
     -> (Option<Ring>, Option<BasinFit>, String) {
        let basin = Basin::new(
            img,
            img_coef,
            &labels,
            own,
            sigma,
            r_min,
            r_max,
            p.n_rays,
            p.rim_rel_frac,
            fit_opt,
        );
        let fit = match basin.refine(x0, y0) {
            Ok(f) => f,
            Err(why) => return (None, None, why.to_string()),
        };
        let sym = symmetry(&gx, &gy, fit.cx, fit.cy, fit.r);
        let mut base = ring_from_fit(&fit, nm_per_px, sigma, cols, rows);
        base.score *= 0.5 + 0.5 * sym;
        let mut ring = Ring {
            base,
            symmetry: Some(sym),
            tophat_nm: Some(linear_at(&b, fit.cx, fit.cy, Mode::Nearest)),
            frst: Some(linear_at(&fr, fit.cx, fit.cy, Mode::Nearest) / f99),
            ..Default::default()
        };
        let mut why = reject_reason(&ring.base, &fit, &cp, r_min, r_max, sigma);
        let strong = ring.base.contrast_nm >= p.strong_k_sigma * sigma && sym >= 0.9;
        if !why.is_empty()
            && strong
            && !ring.base.at_edge
            && ring.base.completeness >= p.strong_min_completeness
            && fit.tri <= p.max_tri
        {
            // strong hole (deep, outward gradient all round): relax the rim-height and residual rules
            let relaxed_fit = BasinFit {
                rim_cv: 0.0,
                ..fit.clone()
            };
            why = reject_reason(&ring.base, &relaxed_fit, &strong_cp, r_min, r_max, sigma);
            ring.relaxed = why.is_empty();
        }
        if why.is_empty() && sym < p.min_symmetry {
            why = format!("中心が暗い放射対称でない (外向きの勾配 {sym:.2})");
        }
        if why.is_empty() {
            if let Some(ch) = check {
                why = ch(&mut ring.base, &fit);
            }
        }
        (Some(ring), Some(fit), why)
    };

    // every candidate independently (in parallel); the "within 1 px of an accepted centre" skip is applied in
    // candidate order afterwards (the evaluation of a candidate does not depend on it)
    let evals: Vec<Eval> = keep
        .par_iter()
        .map(|c| {
            let (x0, y0) = (c.x, c.y);
            let own = labels.get(x0 as usize, y0 as usize);
            let (mut ring, mut fit, mut why) = evaluate(&z, &coef, x0, y0, own);
            if !why.is_empty() && p.retry_raw {
                if let Some(rc) = &raw_coef {
                    let (r2, f2, w2) = evaluate(zs, rc, x0, y0, own);
                    if w2.is_empty() {
                        (ring, fit, why) = (r2, f2, w2);
                    }
                }
            }
            if !why.is_empty() {
                return Eval {
                    ring,
                    why,
                    pts: (vec![], vec![]),
                    centre: (f64::NAN, f64::NAN),
                };
            }
            let fit = fit.unwrap();
            let mut ring = ring.unwrap();
            if let (Some((zm, cm)), Some(rc)) = (&zm_coef, &raw_coef) {
                let mopt = BasinOptions::default();
                let bm = Basin::new(
                    zm,
                    cm,
                    &labels,
                    own,
                    sigma,
                    r_min,
                    r_max,
                    p.n_rays,
                    p.rim_rel_frac,
                    mopt,
                );
                if let Some((rcen, rout)) = measure_at(&bm, fit.cx, fit.cy, fit.r) {
                    ring.base.d_center_nm = 2.0 * rcen * nm_per_px;
                    ring.base.d_outer_nm = rout.map(|v| 2.0 * v * nm_per_px);
                }
                let br = Basin::new(
                    zs,
                    rc,
                    &labels,
                    own,
                    sigma,
                    r_min,
                    r_max,
                    p.n_rays,
                    p.rim_rel_frac,
                    mopt,
                );
                ring.d_outer_raw_nm = measure_at(&br, fit.cx, fit.cy, fit.r)
                    .and_then(|m| m.1)
                    .map(|v| 2.0 * v * nm_per_px);
            } else {
                ring.d_outer_raw_nm = ring.base.d_outer_nm;
            }
            Eval {
                ring: Some(ring),
                why,
                pts: fit.pts.clone(),
                centre: (fit.cx, fit.cy),
            }
        })
        .collect();

    let mut accepted: Vec<Ring> = vec![];
    let mut crest: Vec<(Vec<f64>, Vec<f64>)> = vec![];
    let mut done: Vec<(f64, f64)> = vec![];
    for (c, e) in keep.iter().zip(evals) {
        if !done.is_empty() {
            let dmin = done
                .iter()
                .map(|d| (d.0 - c.x).hypot(d.1 - c.y))
                .fold(f64::INFINITY, f64::min);
            if dmin < 1.0 {
                continue;
            }
        }
        if !e.why.is_empty() {
            rejected.push(RejectedRing {
                ring: e.ring,
                x_px: c.x,
                y_px: c.y,
                reason: e.why,
            });
            continue;
        }
        done.push(e.centre);
        accepted.push(e.ring.unwrap());
        crest.push(e.pts);
    }

    // size outliers: larger than size_outlier × the median and not cleanly closed
    if p.size_outlier != 0.0 && accepted.len() >= 10 {
        let ds: Vec<f64> = accepted.iter().map(|g| g.base.d_center_nm).collect();
        let d_med = median(&ds);
        let is_big = |g: &Ring| {
            let b = &g.base;
            b.d_center_nm > p.size_outlier * d_med
                && !(b.completeness >= 0.8 && b.resid_nm <= 0.1 * b.d_center_nm / 2.0)
        };
        let big: Vec<bool> = accepted.iter().map(is_big).collect();
        if big.iter().any(|&v| v) {
            let mut kept_r = vec![];
            let mut kept_c = vec![];
            let mut out = vec![];
            for ((g, cr), bg) in accepted.into_iter().zip(crest).zip(&big) {
                if *bg {
                    out.push(g);
                } else {
                    kept_r.push(g);
                    kept_c.push(cr);
                }
            }
            for g in out {
                let reason = format!(
                    "大きさの外れ (中心線 {} nm > 中央値の {} 倍、稜線が一周きれいでない)",
                    fmt_g(g.base.d_center_nm, 3),
                    fmt_g(p.size_outlier, 6)
                );
                let (x, y) = (g.base.x_px, g.base.y_px);
                rejected.push(RejectedRing {
                    ring: Some(g),
                    x_px: x,
                    y_px: y,
                    reason,
                });
            }
            accepted = kept_r;
            crest = kept_c;
        }
    }

    let items: Vec<_> = accepted
        .iter()
        .zip(crest)
        .map(|(g, pts)| c::pf_item(&g.base, pts, nm_per_px))
        .collect();
    let post = post_filter(
        &items,
        &PostParams {
            r_max,
            max_rim_height_nm: p.max_rim_height_nm,
            min_rim_height_frac: p.min_rim_height_frac,
        },
    );
    for (i, why) in post.rejected {
        let g = &accepted[i];
        rejected.push(RejectedRing {
            ring: Some(g.clone()),
            x_px: g.base.x_px,
            y_px: g.base.y_px,
            reason: why,
        });
    }
    let rings: Vec<Ring> = post.kept.iter().map(|&i| accepted[i].clone()).collect();
    FResult {
        rings,
        rejected,
        nm_per_px,
        sigma_nm: sigma,
        labels,
        warnings: post.warnings,
        n_candidates: cands.len(),
        maps: Maps {
            surface: surf,
            tophat: b,
            frst: fr,
            z_surface_removed: z,
        },
        deconv: None,
    }
}

/// `f.detect_rings_prepared(pre, params)`.
pub fn detect_prepared(front: &Front, p: &Params) -> MethodResult {
    detect_prepared_full(front, p).to_method_result()
}

/// `f.detect_rings_prepared` with every field of the Python result.
pub fn detect_prepared_full(front: &Front, p: &Params) -> FResult {
    let f = front.nm_per_px;
    let check = evidence_check(front, p.min_grad_ncc, p.min_tr_ratio);
    let mut res = detect_f(&front.zs, front.sigma, f, p, Some(&check));
    if p.deconv_tip && !res.rings.is_empty() {
        let tr: Vec<TipRing> = res
            .rings
            .iter()
            .map(|g| TipRing {
                x_px: g.base.x_px,
                y_px: g.base.y_px,
                d_center_nm: g.base.d_center_nm,
                d_outer_nm: g.base.d_outer_nm,
                rim_height_nm: g.base.rim_height_nm,
            })
            .collect();
        let d = deconvolve_rings(&front.zs, f, res.sigma_nm, &tr, p.tip_half_nm, p.tip_fit_nm);
        for (g, &(dc, dout)) in res.rings.iter_mut().zip(&d.per_ring) {
            g.base.d_center_deconv_nm = dc;
            g.base.d_outer_deconv_nm = dout;
        }
        res.warnings.extend(d.warnings.iter().cloned());
        res.deconv = Some(d);
    }
    res
}
