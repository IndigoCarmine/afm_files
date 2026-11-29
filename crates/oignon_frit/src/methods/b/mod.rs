//! Method B (port of `afmdb/ringmethods/b.py`): Hessian ridge + circle Hough + torus fit.
//!
//! 1. preprocessing ([`pre::preprocess`]): row-wise linear flattening without the features, noise σ from the
//!    neighbour differences, light Gaussian smoothing;
//! 2. ridge enhancement ([`ridge::ridge_map`]): multi-scale Hessian measure of bright ridges, thresholded at
//!    `ridge_k`× the measure of white noise, small objects removed and skeletonised ([`skimage`]);
//! 3. candidates ([`hough::hough_candidates`]): circle Hough peaks, prescreened on the smoothed image;
//! 4. torus fits ([`fit::fit_torus`]): pass 1 per candidate (quick robust LM), pass 2 in score order with the
//!    accepted neighbours' rims masked, pass 3 (bounded TRF least squares, [`crate::optim::least_squares`])
//!    with all other accepted rings as neighbours and the solid-particle comparison;
//! 5. height cap, final overlap removal, elliptic fit for the axis ratio.

pub mod fit;
pub mod hough;
pub mod model;
pub mod nprand;
pub mod pre;
pub mod ridge;
pub mod skimage;

use crate::grid::{Grid, Mask};
use crate::stats::median;
use crate::types::{Detection, MethodResult, Rejected};
use fit::{completeness, data_dip, fit_blob, fit_ellipse, fit_torus, inner_ridge, Fit, Neighbour};
use rayon::prelude::*;
use std::sync::Arc;

/// Half width at half maximum of a Gaussian / σ.
pub const FWHM_HALF: f64 = 1.177_410_022_515_474_7; // sqrt(2 ln 2)

/// Settings (`RingParams` of b.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    /// range of d_center searched
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    // preprocessing
    /// flattening: features are outside med ± k·MAD
    pub flatten_k: f64,
    /// Gaussian smoothing σ (0 = none; skipped below 0.4 px)
    pub smooth_nm: f64,
    // ridge enhancement
    /// Hessian scales (at least 0.6 px)
    pub ridge_sigmas_nm: Vec<f64>,
    /// ridge measure = s²·(−λ2 − α|λ1|)
    pub ridge_alpha: f64,
    /// binarisation threshold in units of the ridge measure of white noise
    pub ridge_k: f64,
    // Hough
    /// minimum fraction of ridge pixels on the circle
    pub hough_threshold: f64,
    /// minimum spacing of candidate centres (min radius [px] × this, ≥ 2 px)
    pub min_sep_frac: f64,
    /// prescreen: rim mean − centre > this·σ (smoothed image)
    pub prescreen_k: f64,
    /// prescreen: fraction of rim points above the middle of centre and rim
    pub prescreen_frac: f64,
    pub max_candidates: usize,
    // fit and acceptance
    /// also fit the elliptic model to the accepted rings (axis ratio)
    pub elliptic: bool,
    /// h > k·σ
    pub k_height: f64,
    /// centre dip (data) > k·σ/√n
    pub k_dip: f64,
    /// dip / h lower bound
    pub min_dip_frac: f64,
    /// R > this·w (no solid particles)
    pub min_r_over_w: f64,
    /// SSR(ring) < this·SSR(Gaussian particle), else a particle
    pub blob_ratio: f64,
    /// minimum R² of the fit
    pub min_r2: f64,
    /// core residual RMS above both this·σ and max_resid_frac·h fails
    pub max_resid_sigma: f64,
    pub max_resid_frac: f64,
    /// minimum minor/major axis of the ellipse
    pub min_axis_ratio: f64,
    /// minimum fraction of supported sectors
    pub min_completeness: f64,
    /// maximum fraction of skeleton pixels inside the hole (ρ < R − max(1.5w, 1 px))
    pub max_inner_ridge: f64,
    pub n_sectors: usize,
    /// rim height cap (None = median of the accepted × max_height_factor)
    pub max_height_nm: Option<f64>,
    pub max_height_factor: f64,
    /// centre distance < this·(R1 + R2) is an overlap (the lower score goes)
    pub overlap_frac: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            flatten_k: 2.5,
            smooth_nm: 0.8,
            ridge_sigmas_nm: vec![1.2, 2.0, 3.2],
            ridge_alpha: 0.75,
            ridge_k: 3.0,
            hough_threshold: 0.33,
            min_sep_frac: 0.7,
            prescreen_k: 2.0,
            prescreen_frac: 0.5,
            max_candidates: 6000,
            elliptic: true,
            k_height: 3.0,
            k_dip: 2.0,
            min_dip_frac: 0.25,
            min_r_over_w: 0.8,
            blob_ratio: 0.9,
            min_r2: 0.3,
            max_resid_sigma: 4.0,
            max_resid_frac: 0.45,
            min_axis_ratio: 0.6,
            min_completeness: 0.5,
            max_inner_ridge: 0.2,
            n_sectors: 12,
            max_height_nm: None,
            max_height_factor: 3.0,
            overlap_frac: 0.75,
        }
    }
}

/// b.py's `Ring` with the working attributes (`_soft`, `_init`, `_fit`).
#[derive(Clone, Debug)]
pub struct Ring {
    pub x_px: f64,
    pub y_px: f64,
    pub x_nm: f64,
    pub y_nm: f64,
    pub d_center_nm: f64,
    pub d_outer_nm: f64,
    pub d_inner_nm: Option<f64>,
    pub rim_height_nm: f64,
    pub dip_nm: f64,
    pub axis_ratio: f64,
    pub completeness: f64,
    pub resid_nm: f64,
    pub score: f64,
    pub at_edge: bool,
    pub rim_width_nm: f64,
    pub r_center_err_nm: f64,
    pub r2: f64,
    pub resid_sigma: f64,
    pub blob_ratio: f64,
    pub angle_deg: f64,
    pub hough: f64,
    pub rim_asym: f64,
    pub hole_step_nm: f64,
    soft: bool,
    init: (f64, f64, f64, f64),
    fit: Option<Arc<Fit>>,
}

impl Ring {
    pub fn detection(&self) -> Detection {
        Detection {
            x_px: self.x_px,
            y_px: self.y_px,
            d_center_nm: self.d_center_nm,
            d_outer_nm: Some(self.d_outer_nm),
            d_inner_nm: self.d_inner_nm,
            rim_height_nm: self.rim_height_nm,
            dip_nm: self.dip_nm,
            axis_ratio: self.axis_ratio,
            completeness: self.completeness,
            resid_nm: self.resid_nm,
            score: self.score,
            at_edge: self.at_edge,
        }
    }
}

/// Python's `repr` of a float parameter in a message ("3.0", "0.8").
fn pyf(v: f64) -> String {
    format!("{v:?}")
}

/// Everything `_evaluate` reads besides the fit.
struct Ctx<'a> {
    w: usize,
    h: usize,
    ridge_bin: &'a Mask,
    skel: &'a Mask,
    sigma: f64,
    sx: f64,
    sy: f64,
    p: &'a Params,
}

/// `_evaluate(f, acc, ...)`: the ring and the rejection reason ("" when accepted).
fn evaluate(f: Fit, acc: f64, c: &Ctx, blob: bool) -> (Ring, String) {
    let [_b0, _bx, _by, h, cx, cy, r, w, ma, mb, kap] = f.p;
    let (sx, sy, sigma, p) = (c.sx, c.sy, c.sigma, c.p);
    let px = (sx * sy).sqrt();
    let r_out = r + w * FWHM_HALF;
    let r_in = r - w * FWHM_HALF;
    let resid = (f.ssr / f.n.max(1) as f64).sqrt();
    let r2 = if f.sst > 0.0 {
        1.0 - f.ssr / f.sst
    } else {
        0.0
    };
    let (dip, ncen) = data_dip(&f, px);
    let comp = completeness(&f, c.ridge_bin, sx, sy, p.n_sectors);
    let at_edge = cx - r_out < 0.0
        || cy - r_out < 0.0
        || cx + r_out > (c.w - 1) as f64 * sx
        || cy + r_out > (c.h - 1) as f64 * sy;
    let mut ring = Ring {
        x_px: cx / sx,
        y_px: cy / sy,
        x_nm: cx,
        y_nm: cy,
        d_center_nm: 2.0 * r,
        d_outer_nm: 2.0 * r_out,
        d_inner_nm: if r_in > 0.0 { Some(2.0 * r_in) } else { None },
        rim_height_nm: h,
        dip_nm: dip,
        axis_ratio: 1.0,
        completeness: comp,
        resid_nm: resid,
        score: 0.0,
        at_edge,
        rim_width_nm: w,
        r_center_err_nm: f.r_err,
        r2,
        resid_sigma: if sigma > 0.0 { resid / sigma } else { f64::NAN },
        blob_ratio: f64::NAN,
        angle_deg: 0.0,
        hough: acc,
        rim_asym: ma.hypot(mb),
        hole_step_nm: kap * h,
        soft: false,
        init: (0.0, 0.0, 0.0, 0.0),
        fit: None,
    };
    ring.score = (h / sigma) * comp * r2.max(0.0);
    let fit = Arc::new(f);
    ring.fit = Some(fit.clone());
    let bad = |mut ring: Ring, msg: String, soft: bool| {
        ring.soft = soft;
        (ring, msg)
    };
    if !(p.d_min_nm / 2.0 <= r && r <= p.d_max_nm / 2.0) {
        return bad(ring, format!("直径が範囲外: {:.1} nm", 2.0 * r), false);
    }
    if h < p.k_height * sigma {
        return bad(
            ring,
            format!("縁が低い: h={h:.2} nm < {}σ", pyf(p.k_height)),
            false,
        );
    }
    if r < p.min_r_over_w * w {
        return bad(
            ring,
            format!("穴が無い（R={r:.1} < {}·w={w:.1} nm）", pyf(p.min_r_over_w)),
            true,
        );
    }
    let dip_model = h * (1.0 - (-0.5 * (r / w).powi(2)).exp() - kap);
    if dip_model < p.min_dip_frac * h
        || dip < p.min_dip_frac * h
        || dip < p.k_dip * sigma / (ncen.max(1) as f64).sqrt()
    {
        return bad(
            ring,
            format!("中心が低くない: 凹み {dip:.2} nm（h={h:.2}）"),
            true,
        );
    }
    if r2 < p.min_r2 {
        return bad(ring, format!("当てはまりが悪い: R²={r2:.2}"), true);
    }
    if resid > p.max_resid_frac * h && resid > p.max_resid_sigma * sigma {
        let rs = ring.resid_sigma;
        return bad(
            ring,
            format!(
                "残差が大きい: {resid:.2} nm（{rs:.1}σ, {:.2}·h）",
                resid / h
            ),
            true,
        );
    }
    if comp < p.min_completeness {
        return bad(ring, format!("縁が途切れている: 完全度 {comp:.2}"), true);
    }
    let inner = inner_ridge(cx, cy, r - (1.5 * w).max(px), c.skel, sx, sy);
    if inner > p.max_inner_ridge {
        return bad(
            ring,
            format!("穴の中に稜線（別の粒/リング）: {inner:.2}"),
            true,
        );
    }
    if !blob {
        return (ring, String::new());
    }
    let bssr = fit_blob(&fit, sigma);
    ring.blob_ratio = if bssr > 0.0 && bssr.is_finite() {
        fit.ssr / bssr
    } else {
        0.0
    };
    if ring.blob_ratio > p.blob_ratio {
        let br = ring.blob_ratio;
        return bad(ring, format!("中実の粒と区別できない: SSR比 {br:.2}"), true);
    }
    (ring, String::new())
}

fn dist(a: &Ring, b: &Ring) -> f64 {
    (a.x_nm - b.x_nm).hypot(a.y_nm - b.y_nm)
}

/// Accepted rings near `ring` (the neighbour rule of passes 2 and 3).
fn neighbours(ring: &Ring, accepted: &[Ring], skip: Option<usize>) -> Vec<Neighbour> {
    let (r1, w1) = (ring.d_center_nm / 2.0, ring.rim_width_nm);
    accepted
        .iter()
        .enumerate()
        .filter(|(k, _)| Some(*k) != skip)
        .map(|(_, o)| o)
        .filter(|o| {
            dist(ring, o)
                < r1 + o.d_center_nm / 2.0 + 3.0 * (w1 + o.rim_width_nm) + (0.6 * r1).max(2.5 * w1)
        })
        .map(|o| (o.x_nm, o.y_nm, o.d_center_nm / 2.0, o.rim_width_nm))
        .collect()
}

fn reject(rejected: &mut Vec<Rejected>, ring: Option<&Ring>, x: f64, y: f64, reason: String) {
    rejected.push(Rejected {
        ring: ring.map(|r| r.detection()),
        x_px: x,
        y_px: y,
        reason,
    });
}

/// Counters of the passes (b.py's `RingResult.stats`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub candidates: usize,
    pub refit: usize,
    pub refit_rejected: usize,
    pub rescued: usize,
    pub refit3: usize,
}

/// Full output of [`detect_full`]: the method result, the accepted rings with all of B's fields, and counters.
#[derive(Clone, Debug, Default)]
pub struct Output {
    pub result: MethodResult,
    pub rings: Vec<Ring>,
    pub stats: Stats,
}

/// `b.detect_rings(fused, nm_per_px, params)` (B does its own preprocessing).
pub fn detect(fused: &Grid, nm_per_px: f64, p: &Params) -> MethodResult {
    detect_full(fused, nm_per_px, p).result
}

/// [`detect`] with B's own ring fields and the pass counters.
pub fn detect_full(z: &Grid, nm_per_px: f64, p: &Params) -> Output {
    let (sx, sy) = (nm_per_px, nm_per_px);
    let px = (sx * sy).sqrt();
    let mut warnings: Vec<String> = vec![];
    if z.w.min(z.h) < 8 {
        // b.py raises ValueError here
        warnings.push(format!("2 次元の高さ像が要る（shape=({}, {})）", z.h, z.w));
        return Output {
            result: MethodResult {
                warnings,
                ..Default::default()
            },
            ..Default::default()
        };
    }
    let (flat, smooth, mut sigma) = pre::preprocess(z, sx, sy, p);
    if sigma <= 0.0 {
        sigma = (crate::stats::std(&flat.data) * 0.01).max(1e-6);
        warnings.push("ノイズ σ が 0（平らすぎる像）".into());
    }
    let r_min_px = p.d_min_nm / 2.0 / px;
    let r_max_px = p.d_max_nm / 2.0 / px;
    if r_min_px < 2.0 {
        warnings.push(format!(
            "最小直径 {} nm は {:.1} px しかなく、小さいリングは検出が不確か",
            pyf(p.d_min_nm),
            2.0 * r_min_px
        ));
    }
    let sig_px: Vec<f64> = p
        .ridge_sigmas_nm
        .iter()
        .map(|s| 0.6f64.max(s / px))
        .collect();
    let smooth_px = if p.smooth_nm > 0.0 {
        p.smooth_nm / px
    } else {
        0.0
    };
    let ridge = ridge::ridge_map(&smooth, &sig_px, p.ridge_alpha);
    let thr =
        p.ridge_k * ridge::ridge_noise_scale(&sig_px, p.ridge_alpha, smooth_px) / 1.645 * sigma;
    let ridge_bin = skimage::remove_small_objects(&Mask::from_grid(&ridge, |v| v > thr), 3);
    let skel = skimage::skeletonize(&ridge_bin);
    let cands = hough::hough_candidates(&skel, r_min_px, r_max_px, p, Some(&smooth), sigma);
    if cands.len() >= p.max_candidates {
        warnings.push(format!("候補が上限 {} に達した", p.max_candidates));
    }
    let ctx = Ctx {
        w: flat.w,
        h: flat.h,
        ridge_bin: &ridge_bin,
        skel: &skel,
        sigma,
        sx,
        sy,
        p,
    };
    let mut stats = Stats {
        candidates: cands.len(),
        ..Default::default()
    };
    let mut rejected: Vec<Rejected> = vec![];

    // pass 1: each candidate alone
    let pass1: Vec<Result<(Ring, String), String>> = cands
        .par_iter()
        .map(|c| {
            let (cx_nm, cy_nm, r0) = (c.x * sx, c.y * sy, c.r * px);
            let w0 = (0.6 * px).max(0.22 * r0);
            let f = fit_torus(&flat, cx_nm, cy_nm, r0, w0, sigma, sx, sy, p, &[], false)?;
            let (mut ring, reason) = evaluate(f, c.acc, &ctx, false);
            ring.init = (cx_nm, cy_nm, r0, w0);
            Ok((ring, reason))
        })
        .collect();
    let mut first: Vec<(Ring, String)> = vec![];
    for (c, r) in cands.iter().zip(pass1) {
        match r {
            Err(reason) => reject(&mut rejected, None, c.x, c.y, reason),
            Ok(t) => first.push(t),
        }
    }

    // pass 2: in score order, refit with the accepted neighbours' rims masked
    first.sort_by(|a, b| {
        (!a.1.is_empty()).cmp(&!b.1.is_empty()).then(
            b.0.score
                .partial_cmp(&a.0.score)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    let mut accepted: Vec<Ring> = vec![];
    for (ring, reason) in first {
        let failed = !reason.is_empty();
        if failed && !ring.soft {
            reject(&mut rejected, Some(&ring), ring.x_px, ring.y_px, reason);
            continue;
        }
        if accepted
            .iter()
            .any(|o| dist(&ring, o) < p.overlap_frac * (ring.d_center_nm + o.d_center_nm) / 2.0)
        {
            let msg = if failed {
                reason
            } else {
                "重なり/重複".into()
            };
            reject(&mut rejected, Some(&ring), ring.x_px, ring.y_px, msg);
            continue;
        }
        if failed
            && accepted
                .iter()
                .any(|o| dist(&ring, o) < o.d_center_nm / 2.0)
        {
            reject(&mut rejected, Some(&ring), ring.x_px, ring.y_px, reason);
            continue;
        }
        let nb = neighbours(&ring, &accepted, None);
        let mut ring = ring;
        if !nb.is_empty() {
            let init = if failed {
                ring.init
            } else {
                (
                    ring.x_nm,
                    ring.y_nm,
                    ring.d_center_nm / 2.0,
                    ring.rim_width_nm,
                )
            };
            stats.refit += 1;
            if failed {
                stats.refit_rejected += 1;
            }
            let f2 = match fit_torus(
                &flat, init.0, init.1, init.2, init.3, sigma, sx, sy, p, &nb, false,
            ) {
                Ok(f) => f,
                Err(e) => {
                    reject(
                        &mut rejected,
                        Some(&ring),
                        ring.x_px,
                        ring.y_px,
                        format!("隣を除くと{e}"),
                    );
                    continue;
                }
            };
            let (ring2, reason2) = evaluate(f2, ring.hough, &ctx, false);
            if !reason2.is_empty() {
                reject(
                    &mut rejected,
                    Some(&ring2),
                    ring2.x_px,
                    ring2.y_px,
                    format!("隣を除くと{reason2}"),
                );
                continue;
            }
            if accepted.iter().any(|o| {
                dist(&ring2, o) < p.overlap_frac * (ring2.d_center_nm + o.d_center_nm) / 2.0
            }) {
                reject(
                    &mut rejected,
                    Some(&ring2),
                    ring2.x_px,
                    ring2.y_px,
                    "重なり/重複".into(),
                );
                continue;
            }
            if failed {
                stats.rescued += 1;
            }
            ring = ring2;
        } else if failed {
            reject(&mut rejected, Some(&ring), ring.x_px, ring.y_px, reason);
            continue;
        }
        accepted.push(ring);
    }

    // pass 3: weakest first, exact fit with every other accepted ring as a neighbour, particle comparison
    accepted.sort_by(|a, b| {
        a.score
            .partial_cmp(&b.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut i = 0;
    while i < accepted.len() {
        let ring = accepted[i].clone();
        let nb = neighbours(&ring, &accepted, Some(i));
        stats.refit3 += 1;
        let f2 = fit_torus(
            &flat,
            ring.x_nm,
            ring.y_nm,
            ring.d_center_nm / 2.0,
            ring.rim_width_nm,
            sigma,
            sx,
            sy,
            p,
            &nb,
            true,
        );
        let (ring2, reason2) = match f2 {
            Err(e) => (None, e),
            Ok(f) => {
                let (r2, why) = evaluate(f, ring.hough, &ctx, true);
                (Some(r2), why)
            }
        };
        if !reason2.is_empty() {
            let pre = if nb.is_empty() {
                "仕上げで"
            } else {
                "隣を除くと"
            };
            let shown = ring2.as_ref().unwrap_or(&ring);
            reject(
                &mut rejected,
                Some(shown),
                ring.x_px,
                ring.y_px,
                format!("{pre}{reason2}"),
            );
            accepted.remove(i);
            continue;
        }
        accepted[i] = ring2.unwrap();
        i += 1;
    }

    // aggregates: rim height cap
    if !accepted.is_empty() {
        let hmax = p.max_height_nm.unwrap_or_else(|| {
            p.max_height_factor
                * median(&accepted.iter().map(|r| r.rim_height_nm).collect::<Vec<_>>())
        });
        let mut keep = vec![];
        for r in accepted {
            if r.rim_height_nm > hmax {
                let msg = format!(
                    "縁が高すぎる（凝集体?）: {:.2} > {hmax:.2} nm",
                    r.rim_height_nm
                );
                reject(&mut rejected, Some(&r), r.x_px, r.y_px, msg);
            } else {
                keep.push(r);
            }
        }
        accepted = keep;
    }

    // final overlap removal, highest score first
    accepted.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut fin: Vec<Ring> = vec![];
    for r in accepted {
        if fin
            .iter()
            .any(|o| dist(&r, o) < p.overlap_frac * (r.d_center_nm + o.d_center_nm) / 2.0)
        {
            reject(
                &mut rejected,
                Some(&r),
                r.x_px,
                r.y_px,
                "重なり/重複".into(),
            );
        } else {
            fin.push(r);
        }
    }

    // axis ratio (accepted rings only)
    if p.elliptic {
        let el: Vec<(f64, f64)> = fin
            .par_iter()
            .map(|r| fit_ellipse(r.fit.as_ref().unwrap(), sigma))
            .collect();
        let mut keep = vec![];
        for (mut r, (ratio, ang)) in fin.into_iter().zip(el) {
            r.axis_ratio = ratio;
            r.angle_deg = ang;
            if ratio < p.min_axis_ratio {
                let msg = format!("楕円すぎる: 軸比 {ratio:.2}");
                reject(&mut rejected, Some(&r), r.x_px, r.y_px, msg);
            } else {
                keep.push(r);
            }
        }
        fin = keep;
    }
    for r in fin.iter_mut() {
        r.fit = None;
    }
    fin.sort_by(|a, b| {
        a.y_px
            .partial_cmp(&b.y_px)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                a.x_px
                    .partial_cmp(&b.x_px)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    let result = MethodResult {
        rings: fin.iter().map(|r| r.detection()).collect(),
        rejected,
        sigma_nm: sigma,
        warnings,
    };
    Output {
        result,
        rings: fin,
        stats,
    }
}
