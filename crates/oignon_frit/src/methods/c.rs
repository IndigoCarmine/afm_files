//! Method C (port of `afmdb/ringmethods/c.py`): hole seeds → watershed basins → ridge circle per basin →
//! individual checks ([`reject_reason`]) → mutual post-filter ([`crate::core::postfilter`]).
//!
//! [`detect_core`] is also h.py's `_detect_core` (method H adds a per-candidate check callback).

use crate::core::basin::{Basin, BasinFit, BasinOptions};
use crate::core::hole_seeds::hole_seeds;
use crate::core::postfilter::{fmt_g, post_filter, PfItem, PostParams};
use crate::core::preprocess::{preprocess as pre, SigmaKind};
use crate::grid::{Grid, Labels, Mode};
use crate::ndimage::spline::Spline;
use crate::types::{at_edge, Detection, MethodResult, Rejected};
use rayon::prelude::*;

/// Settings (`RingParams` of c.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    pub smooth_nm: f64,
    /// depth of the hole seeds (h-minima) in σ
    pub h_sigma: f64,
    /// also seed holes that are not h-minima (local minima of a slightly blurred image)
    pub open_seeds: bool,
    /// lower bound of annulus mean − centre in σ (rim − outside: half of it)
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
        }
    }
}

/// A ring of C / H with every field of the Python `Ring` (H's extra fields are `None` for C).
#[derive(Clone, Debug, Default)]
pub struct Ring {
    pub x_px: f64,
    pub y_px: f64,
    pub x_nm: f64,
    pub y_nm: f64,
    pub d_center_nm: f64,
    pub d_outer_nm: Option<f64>,
    pub d_inner_nm: Option<f64>,
    pub rim_height_nm: f64,
    pub dip_nm: f64,
    pub axis_ratio: f64,
    pub completeness: f64,
    pub resid_nm: f64,
    pub score: f64,
    pub at_edge: bool,
    pub tri: f64,
    pub rim_cv: f64,
    pub contrast_nm: f64,
    pub rim_contrast_nm: f64,
    pub d_outer_deconv_nm: Option<f64>,
    pub d_center_deconv_nm: Option<f64>,
    pub grad_ncc: Option<f64>,
    pub contrast_trace_nm: Option<f64>,
    pub contrast_retrace_nm: Option<f64>,
}

impl Ring {
    pub fn to_detection(&self) -> Detection {
        Detection {
            x_px: self.x_px,
            y_px: self.y_px,
            d_center_nm: self.d_center_nm,
            d_outer_nm: self.d_outer_nm,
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

/// A rejected candidate: the ring if it was measured, the seed position, the reason.
#[derive(Clone, Debug)]
pub struct RejectedRing {
    pub ring: Option<Ring>,
    pub x_px: f64,
    pub y_px: f64,
    pub reason: String,
}

/// Full result of [`detect_core`] (c.py / h.py `RingResult` without the image).
#[derive(Clone, Debug)]
pub struct CoreResult {
    /// accepted rings sorted by (y, x)
    pub rings: Vec<Ring>,
    pub rejected: Vec<RejectedRing>,
    pub nm_per_px: f64,
    pub sigma_nm: f64,
    pub labels: Labels,
    pub warnings: Vec<String>,
}

impl CoreResult {
    pub fn to_method_result(&self) -> MethodResult {
        MethodResult {
            rings: self.rings.iter().map(Ring::to_detection).collect(),
            rejected: self
                .rejected
                .iter()
                .map(|r| Rejected {
                    ring: r.ring.as_ref().map(Ring::to_detection),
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

/// `c.preprocess` → (smoothed image, σ).
pub fn preprocess(z: &Grid, nm_per_px: f64, p: &Params) -> (Grid, f64) {
    pre(
        z,
        nm_per_px,
        p.smooth_nm,
        p.flatten_rows,
        SigmaKind::Smoothed,
    )
}

/// `c.detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)`.
pub fn detect(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> MethodResult {
    detect_core(zs, sigma, nm_per_px, p, None).to_method_result()
}

/// Extra per-candidate evidence (h.py `check(ring, fit)`): empty string = accept, else the reason.
pub type Check<'a> = &'a (dyn Fn(&mut Ring, &BasinFit) -> String + Sync);

/// `_detect_core(zs, sigma, nm_per_px, params, warnings, check)` of c.py / h.py on a preprocessed image.
pub fn detect_core(
    zs: &Grid,
    sigma: f64,
    nm_per_px: f64,
    p: &Params,
    check: Option<Check>,
) -> CoreResult {
    let sigma = sigma.max(1e-6);
    let r_min = (p.d_min_nm / 2.0 / nm_per_px).max(1.0);
    let r_max = (p.d_max_nm / 2.0 / nm_per_px).max(r_min);
    let (seeds, labels) = hole_seeds(
        zs,
        p.h_sigma * sigma,
        std::f64::consts::PI * (0.8 * r_max).powi(2),
        if p.open_seeds { r_min } else { 0.0 },
    );
    let coef = Spline::from_filtered(zs, Mode::Nearest);
    let (rows, cols) = (zs.h, zs.w);
    let opt = BasinOptions {
        min_top: 0.6 * p.k_sigma * sigma,
        ..Default::default()
    };

    // each seed independently (in parallel), then in seed order
    enum Out {
        Fail(String),
        Reject(Ring, String),
        Accept(Ring, (Vec<f64>, Vec<f64>)),
    }
    let outs: Vec<Out> = seeds
        .par_iter()
        .map(|sd| {
            let basin = Basin::new(
                zs,
                &coef,
                &labels,
                sd.label,
                sigma,
                r_min,
                r_max,
                p.n_rays,
                p.rim_rel_frac,
                opt,
            );
            let fit = match basin.refine(sd.x, sd.y) {
                Ok(f) => f,
                Err(why) => return Out::Fail(why.to_string()),
            };
            let mut ring = ring_from_fit(&fit, nm_per_px, sigma, cols, rows);
            let mut why = reject_reason(&ring, &fit, p, r_min, r_max, sigma);
            if why.is_empty() {
                if let Some(ch) = check {
                    why = ch(&mut ring, &fit);
                }
            }
            if why.is_empty() {
                Out::Accept(ring, fit.pts.clone())
            } else {
                Out::Reject(ring, why)
            }
        })
        .collect();
    let mut accepted: Vec<Ring> = vec![];
    let mut crest = vec![];
    let mut rejected: Vec<RejectedRing> = vec![];
    for (sd, o) in seeds.iter().zip(outs) {
        match o {
            Out::Fail(why) => rejected.push(RejectedRing {
                ring: None,
                x_px: sd.x,
                y_px: sd.y,
                reason: why,
            }),
            Out::Reject(g, why) => rejected.push(RejectedRing {
                ring: Some(g),
                x_px: sd.x,
                y_px: sd.y,
                reason: why,
            }),
            Out::Accept(g, pts) => {
                accepted.push(g);
                crest.push(pts);
            }
        }
    }
    let items: Vec<PfItem> = accepted
        .iter()
        .zip(crest)
        .map(|(g, pts)| pf_item(g, pts, nm_per_px))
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
            x_px: g.x_px,
            y_px: g.y_px,
            reason: why,
        });
    }
    let rings: Vec<Ring> = post.kept.iter().map(|&i| accepted[i].clone()).collect();
    CoreResult {
        rings,
        rejected,
        nm_per_px,
        sigma_nm: sigma,
        labels,
        warnings: post.warnings,
    }
}

/// The post-filter view of a ring (radii from the diameters as c.py's `rad` / `rad_out`).
pub fn pf_item(g: &Ring, crest: (Vec<f64>, Vec<f64>), nm_per_px: f64) -> PfItem {
    PfItem {
        x: g.x_px,
        y: g.y_px,
        r: g.d_center_nm / 2.0 / nm_per_px,
        r_out: g.d_outer_nm.unwrap_or(g.d_center_nm) / 2.0 / nm_per_px,
        score: g.score,
        rim_height_nm: g.rim_height_nm,
        crest,
    }
}

/// The ring measured by a basin fit (c.py `detect_rings` loop body).
pub fn ring_from_fit(fit: &BasinFit, nm_per_px: f64, sigma: f64, cols: usize, rows: usize) -> Ring {
    let r_out = fit.r_outer.unwrap_or(fit.r);
    Ring {
        x_px: fit.cx,
        y_px: fit.cy,
        x_nm: fit.cx * nm_per_px,
        y_nm: fit.cy * nm_per_px,
        d_center_nm: 2.0 * fit.r * nm_per_px,
        d_outer_nm: fit.r_outer.map(|v| 2.0 * v * nm_per_px),
        d_inner_nm: fit.r_inner.map(|v| 2.0 * v * nm_per_px),
        rim_height_nm: fit.rim - fit.bg,
        dip_nm: fit.rim - fit.center,
        axis_ratio: fit.axis_ratio,
        completeness: fit.completeness,
        resid_nm: fit.resid * nm_per_px,
        score: fit.completeness * fit.contrast.min(fit.rim_contrast).max(0.0) / sigma
            * (1.0 - fit.resid / fit.r).max(0.0),
        at_edge: at_edge(fit.cx, fit.cy, r_out, cols, rows),
        tri: fit.tri,
        rim_cv: fit.rim_cv,
        contrast_nm: fit.contrast,
        rim_contrast_nm: fit.rim_contrast,
        ..Default::default()
    }
}

/// `_reject_reason(g, fit, p, r_min, r_max, sigma)`: empty when the ring passes.
pub fn reject_reason(
    g: &Ring,
    fit: &BasinFit,
    p: &Params,
    r_min: f64,
    r_max: f64,
    sigma: f64,
) -> String {
    if fit.r < r_min * 0.95 || fit.r > r_max * 1.05 {
        return format!("直径が範囲外 ({} nm)", fmt_g(g.d_center_nm, 3));
    }
    if g.completeness < p.min_completeness {
        return format!("稜線が途切れている (completeness {:.2})", g.completeness);
    }
    if fit.resid > (p.max_resid_frac * fit.r).max(p.max_resid_floor_px) {
        return format!("円から外れる (残差 {:.2}·r)", fit.resid / fit.r);
    }
    if g.axis_ratio < p.min_axis_ratio {
        return format!("扁平 (軸比 {:.2})", g.axis_ratio);
    }
    if g.rim_height_nm <= 0.0 || g.dip_nm < p.min_dip_frac * g.rim_height_nm {
        return "中心がくぼんでいない".to_string();
    }
    if g.contrast_nm < p.k_sigma * sigma {
        return format!(
            "くぼみが浅い (環 − 中心 = 雑音の {:.1}σ)",
            g.contrast_nm / sigma
        );
    }
    let low = g.rim_contrast_nm.min(g.rim_height_nm);
    if low < 0.5 * p.k_sigma * sigma {
        return format!("リムが低い (雑音の {:.1}σ)", low / sigma);
    }
    if fit.tri > p.max_tri && g.completeness >= 0.75 {
        return format!("三角形(隙間) (3 回対称成分 {:.2})", fit.tri);
    }
    if fit.rim_cv > p.max_rim_cv {
        return format!("リムの高さが方向で大きく違う ({:.2})", fit.rim_cv);
    }
    String::new()
}
