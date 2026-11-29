//! Method H (port of `afmdb/ringmethods/h.py` `detect_rings_prepared`): method C's core on the fused image of
//! the front end, with extra evidence per candidate (the x derivative matches a torus: `grad_ncc`; the hole is
//! seen in both Trace and Retrace: `ring_contrast`), then blind tip estimation and the tip-deconvolved outer
//! diameter.

use super::c::{self, CoreResult, Ring};
use crate::core::basin::BasinFit;
use crate::core::evidence::{grad_ncc, ring_contrast};
use crate::core::tip::{deconvolve_rings, Deconv, TipRing};
use crate::front::{Dir, Front};
use crate::types::MethodResult;

/// Settings (`RingParams` of h.py, same defaults). Lengths in nm.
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
    /// half width of the tip window (rounded to 3..7 px)
    pub tip_half_nm: f64,
    /// depth limit of the points used for the parabola (apex radius) fit
    pub tip_fit_nm: f64,
    /// use Peak Force Error for the x derivative (front end)
    pub use_error: bool,
    /// lower bound of the NCC of the x derivative with a torus derivative
    pub min_grad_ncc: f64,
    /// lower bound of min/max of the Trace and Retrace hole contrasts
    pub min_tr_ratio: f64,
    /// mask and inpaint scan scars (front end)
    pub mask_scars: bool,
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
        }
    }
}

impl Params {
    /// The fields of `_detect_core` (shared with method C).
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

/// Full result of method H: the core result (rings with `grad_ncc`, Trace/Retrace contrasts and the
/// deconvolved diameters filled in) and the tip estimate.
#[derive(Clone, Debug)]
pub struct HResult {
    pub core: CoreResult,
    pub deconv: Option<Deconv>,
}

/// The per-candidate check of h.py / f.py `detect_rings_prepared` (`check(ring, fit)`): the x derivative of the
/// front end matches a torus (`grad_ncc` ≥ `min_grad_ncc`) and, with both scan directions, the hole is seen in
/// Trace and Retrace alike (min/max contrast ≥ `min_tr_ratio`). Fills `grad_ncc` and the two contrasts.
pub fn evidence_check(
    front: &Front,
    min_grad_ncc: f64,
    min_tr_ratio: f64,
) -> impl Fn(&mut Ring, &BasinFit) -> String + Sync + '_ {
    let gx = &front.gx;
    let per_dir = if front.dirs.len() == 2 {
        match (front.per_dir(Dir::Trace), front.per_dir(Dir::Retrace)) {
            (Some(t), Some(r)) => Some((t, r)),
            _ => None,
        }
    } else {
        None
    };
    move |ring: &mut Ring, fit: &BasinFit| -> String {
        let w = match fit.r_outer {
            Some(ro) if ro != 0.0 => (ro - fit.r) / 1.1774,
            _ => 0.35 * fit.r,
        };
        let w = w.max(0.7).min((0.5 * fit.r).max(0.7));
        let ncc = grad_ncc(gx, fit.cx, fit.cy, fit.r, w);
        ring.grad_ncc = Some(ncc);
        if let Some((t, r)) = per_dir {
            ring.contrast_trace_nm = Some(ring_contrast(t, fit.cx, fit.cy, fit.r));
            ring.contrast_retrace_nm = Some(ring_contrast(r, fit.cx, fit.cy, fit.r));
        }
        if ncc < min_grad_ncc {
            return format!("x 微分にリングの形が無い (相関 {ncc:.2})");
        }
        if per_dir.is_some() {
            let (a, b) = (
                ring.contrast_trace_nm.unwrap(),
                ring.contrast_retrace_nm.unwrap(),
            );
            if a.max(b) > 0.0 && a.min(b) < min_tr_ratio * a.max(b) {
                return format!("Trace と Retrace で食い違う (くぼみ {a:.2} / {b:.2} nm)");
            }
        }
        String::new()
    }
}

/// `h.detect_rings_prepared(pre, params)`.
pub fn detect_prepared(front: &Front, p: &Params) -> MethodResult {
    detect_prepared_full(front, p).core.to_method_result()
}

/// `h.detect_rings_prepared` with every field of the Python result.
pub fn detect_prepared_full(front: &Front, p: &Params) -> HResult {
    let f = front.nm_per_px;
    let check = evidence_check(front, p.min_grad_ncc, p.min_tr_ratio);
    let mut core = c::detect_core(&front.zs, front.sigma, f, &p.core(), Some(&check));
    let mut deconv = None;
    if p.deconv_tip && !core.rings.is_empty() {
        let tr: Vec<TipRing> = core
            .rings
            .iter()
            .map(|g| TipRing {
                x_px: g.x_px,
                y_px: g.y_px,
                d_center_nm: g.d_center_nm,
                d_outer_nm: g.d_outer_nm,
                rim_height_nm: g.rim_height_nm,
            })
            .collect();
        let d = deconvolve_rings(
            &front.zs,
            f,
            core.sigma_nm,
            &tr,
            p.tip_half_nm,
            p.tip_fit_nm,
        );
        for (g, &(dc, dout)) in core.rings.iter_mut().zip(&d.per_ring) {
            g.d_center_deconv_nm = dc;
            g.d_outer_deconv_nm = dout;
        }
        core.warnings.extend(d.warnings.iter().cloned());
        deconv = Some(d);
    }
    HResult { core, deconv }
}
