//! Method A (port of `afmdb/ringmethods/a.py`): matched filter "thin annulus − centre disk" over a range of radii,
//! then the rim ridge of each candidate is refined by radial rays and a robust circle fit.
//!
//! Steps of `detect_rings` (a.py):
//! 1. candidates: for each radius `r` (0.5 px steps) the response "mean of a thin ring − mean of the centre disk"
//!    by FFT convolution; the maximum over `r` per pixel; local maxima above `k_sigma`·σ;
//! 2. refinement (`_refine`): rays from the centre, first strong ridge per direction, robust circle fit, re-centre
//!    (at most 6 rounds, until the centre moves less than 0.1 px); then resample at the converged centre and
//!    measure residual, completeness, axis ratio, heights, outer and inner half-height radii;
//! 3. acceptance: individual reasons, duplicates, composites of small rings, rim height bounds.

use crate::core::preprocess::{preprocess as pre, SigmaKind};
use crate::core::rays::{argmin_abs, crossing, directions, parabolic_peak, Rays};
use crate::grid::{Grid, Mode};
use crate::linalg::{axis_ratio, robust_circle};
use crate::ndimage::fft::{flip, Convolver};
use crate::ndimage::rank::maximum_filter;
use crate::ndimage::spline::Spline;
use crate::stats::{arange, median, percentile, round_half_even};
use crate::types::{at_edge, Detection, MethodResult, Rejected};
use rayon::prelude::*;

/// Settings (`RingParams` of a.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    /// range of rim (centre-line) diameters
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    /// Gaussian σ of the preprocessing (0 = no smoothing)
    pub smooth_nm: f64,
    /// threshold of the candidate response (multiple of the noise σ); also the minimum dip
    pub k_sigma: f64,
    /// number of rays
    pub n_rays: usize,
    /// minimum fraction of directions with a ridge
    pub min_completeness: f64,
    /// maximum RMS residual of the circle fit / radius
    pub max_resid_frac: f64,
    /// floor of the residual limit [px]
    pub max_resid_floor_px: f64,
    /// minimum minor/major axis ratio of the ridge points
    pub min_axis_ratio: f64,
    /// minimum centre dip / rim height
    pub min_dip_frac: f64,
    /// maximum fraction of directions with another peak between the centre and the ridge
    pub max_inner_bump_frac: f64,
    /// upper bound of the rim height; `None` = 3 × median of the accepted rings (when there are ≥ 5)
    pub max_rim_height_nm: Option<f64>,
    /// lower bound of the rim height = median of the accepted rings × this (when there are ≥ 5)
    pub min_rim_height_frac: f64,
    /// masked row-by-row line flattening
    pub flatten_rows: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            k_sigma: 4.0,
            n_rays: 72,
            min_completeness: 0.65,
            max_resid_frac: 0.15,
            max_resid_floor_px: 0.5,
            min_axis_ratio: 0.6,
            min_dip_frac: 0.3,
            max_inner_bump_frac: 0.25,
            max_rim_height_nm: None,
            min_rim_height_frac: 0.3,
            flatten_rows: true,
        }
    }
}

/// `a.preprocess` → (smoothed image, σ).
pub fn preprocess(z: &Grid, nm_per_px: f64, p: &Params) -> (Grid, f64) {
    pre(
        z,
        nm_per_px,
        p.smooth_nm,
        p.flatten_rows,
        SigmaKind::NeighbourDiff,
    )
}

/// Python's `format(x, ".{p}g")`.
pub(crate) fn fmt_g(x: f64, p: usize) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    if x == 0.0 {
        return "0".into();
    }
    let p = p.max(1);
    // exponent after rounding to p significant digits
    let s = format!("{:.*e}", p - 1, x);
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |t: &str| -> String {
        if t.contains('.') {
            t.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            t.to_string()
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

/// `_ring_kernel(r)`: thin annulus (positive, sum 1) − centre disk (negative, sum 1). Sums to zero.
pub fn ring_kernel(r: f64) -> Grid {
    let h = (r + 2.5).ceil() as isize;
    let n = (2 * h + 1) as usize;
    let rho = |x: usize, y: usize| ((x as isize - h) as f64).hypot((y as isize - h) as f64);
    let ann = Grid::from_fn(n, n, |x, y| (-0.5 * ((rho(x, y) - r) / 0.6).powi(2)).exp());
    let sa: f64 = ann.data.iter().sum();
    let rc = (0.45 * r).max(0.75);
    let disk = Grid::from_fn(n, n, |x, y| if rho(x, y) <= rc { 1.0 } else { 0.0 });
    let sd: f64 = disk.data.iter().sum();
    ann.zip_map(&disk, |a, d| a / sa - d / sd)
}

/// A candidate of [`candidates`]: (x, y, r, response [nm]).
pub type Cand = (f64, f64, f64, f64);

/// `candidates(zs, r_min, r_max, thr)`: (x, y, r, response), strongest first.
pub fn candidates(zs: &Grid, r_min: f64, r_max: f64, thr: f64) -> Vec<Cand> {
    let mut radii = arange(r_min, r_max + 1e-9, 0.5);
    if radii.is_empty() {
        radii = vec![r_min];
    }
    let kernels: Vec<Grid> = radii.iter().map(|&r| flip(&ring_kernel(r))).collect();
    let kmax = kernels.iter().map(|k| k.w).max().unwrap();
    let conv = Convolver::new(zs, kmax, kmax);
    let resp: Vec<Grid> = kernels.par_iter().map(|k| conv.same(k)).collect();
    let mut best = Grid::filled(zs.w, zs.h, f64::NEG_INFINITY);
    let mut best_r = Grid::new(zs.w, zs.h);
    for (r, g) in radii.iter().zip(&resp) {
        for i in 0..best.data.len() {
            if g.data[i] > best.data[i] {
                best.data[i] = g.data[i];
                best_r.data[i] = *r;
            }
        }
    }
    let win = 3usize.max(round_half_even(2.0 * r_min) as usize | 1);
    let mx = maximum_filter(&best, win, Mode::Nearest);
    let mut out: Vec<Cand> = vec![];
    for y in 0..zs.h {
        for x in 0..zs.w {
            let i = y * zs.w + x;
            if best.data[i] == mx.data[i] && best.data[i] > thr {
                out.push((x as f64, y as f64, best_r.data[i], best.data[i]));
            }
        }
    }
    out.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
    out
}

/// `_Fit` of a.py (lengths in px).
#[derive(Clone, Debug)]
pub struct Fit {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    pub resid: f64,
    pub completeness: f64,
    pub axis_ratio: f64,
    /// median ridge height (absolute)
    pub rim: f64,
    /// height at the centre
    pub center: f64,
    /// outer background (median)
    pub bg: f64,
    pub r_outer: Option<f64>,
    pub r_inner: Option<f64>,
    pub inner_bump: f64,
}

struct Sampled {
    rays: Rays,
    center: f64,
    rad: Vec<f64>,
    hgt: Vec<f64>,
}

/// a.py `_sample`: the ridge per direction in `[r_lo, r_hi]`, `r_lo = max(0.5 r, 0.6 r_min, 0.75)`.
#[allow(clippy::too_many_arguments)]
fn sample(
    coef: &Spline,
    cx: f64,
    cy: f64,
    r: f64,
    r_min: f64,
    r_max: f64,
    sigma: f64,
    ct: &[f64],
    st: &[f64],
) -> Sampled {
    let n = ct.len();
    let r_lo = (0.5 * r).max(0.6 * r_min).max(0.75);
    let r_hi = (1.6 * r + 1.0).min(1.15 * r_max + 1.0);
    let r_far = r_hi + r.max(2.0) + 2.0;
    let dr = 0.25;
    let rays = Rays::sample(
        |x, y| coef.at(x, y),
        cx,
        cy,
        ct,
        st,
        arange(0.0, r_far + 1e-9, dr),
    );
    let rs = &rays.rs;
    let m = rs.len();
    let rc = (0.3 * r).max(0.5);
    let mut cvals = vec![];
    for i in 0..n {
        let row = rays.row(i);
        for j in 0..m {
            if rs[j] <= rc {
                cvals.push(row[j]);
            }
        }
    }
    let center = median(&cvals);
    let mut rad = vec![f64::NAN; n];
    let mut hgt = vec![f64::NAN; n];
    let win: Vec<usize> = (0..m).filter(|&j| rs[j] >= r_lo && rs[j] <= r_hi).collect();
    if win.is_empty() {
        return Sampled {
            rays,
            center,
            rad,
            hgt,
        };
    }
    let (j0, j1) = (win[0], *win.last().unwrap());
    let len = j1 - j0 + 1;
    let mut found: Vec<(usize, usize, f64, f64)> = vec![]; // (ray, k, dj, pk)
    for i in 0..n {
        let seg = &rays.row(i)[j0..=j1];
        let mut top = f64::NEG_INFINITY;
        let mut lm = vec![false; len];
        for k in 1..len.saturating_sub(1) {
            if seg[k] >= seg[k - 1] && seg[k] > seg[k + 1] {
                lm[k] = true;
                top = top.max(seg[k] - center);
            }
        }
        if let Some(k) = (1..len.saturating_sub(1)).find(|&k| lm[k] && seg[k] - center >= 0.5 * top)
        {
            let (dj, pk) = parabolic_peak(seg[k - 1], seg[k], seg[k + 1]);
            found.push((i, k, dj, pk));
        }
    }
    let rel: Vec<f64> = found.iter().map(|f| f.3 - center).collect();
    let mut lvl = 2.0 * sigma;
    if !rel.is_empty() {
        lvl = lvl.max(0.4 * percentile(&rel, 75.0));
    }
    for (f, &rv) in found.iter().zip(&rel) {
        if rv >= lvl {
            rad[f.0] = rs[j0 + f.1] + f.2 * dr;
            hgt[f.0] = f.3;
        }
    }
    Sampled {
        rays,
        center,
        rad,
        hgt,
    }
}

/// a.py `_refine`: (fit, "") or (None, reason).
#[allow(clippy::too_many_arguments)]
pub fn refine(
    coef: &Spline,
    x0: f64,
    y0: f64,
    r0: f64,
    r_min: f64,
    r_max: f64,
    sigma: f64,
    n_rays: usize,
) -> Result<Fit, &'static str> {
    let (_th, ct, st) = directions(n_rays);
    let min_pts = 6.max(n_rays / 3);
    let (mut cx, mut cy, mut r) = (x0, y0, r0);
    for _ in 0..6 {
        let s = sample(coef, cx, cy, r, r_min, r_max, sigma, &ct, &st);
        let (px, py): (Vec<f64>, Vec<f64>) = (0..n_rays)
            .filter(|&i| s.rad[i].is_finite())
            .map(|i| (cx + s.rad[i] * ct[i], cy + s.rad[i] * st[i]))
            .unzip();
        if px.len() < min_pts {
            return Err("稜線が少ない");
        }
        let (ncx, ncy, nr, _) = robust_circle(&px, &py);
        if !(ncx.is_finite() && ncy.is_finite() && nr.is_finite()) || nr <= 0.0 {
            return Err("円フィット失敗");
        }
        if (ncx - x0).hypot(ncy - y0) > r0.max(1.0) {
            return Err("中心が大きく動いた");
        }
        let moved = (ncx - cx).hypot(ncy - cy);
        cx = ncx;
        cy = ncy;
        r = nr;
        if moved < 0.1 {
            break;
        }
    }

    let s = sample(coef, cx, cy, r, r_min, r_max, sigma, &ct, &st);
    let rs = &s.rays.rs;
    let ok: Vec<usize> = (0..n_rays).filter(|&i| s.rad[i].is_finite()).collect();
    if ok.len() < min_pts {
        return Err("稜線が少ない");
    }
    let px: Vec<f64> = ok.iter().map(|&i| cx + s.rad[i] * ct[i]).collect();
    let py: Vec<f64> = ok.iter().map(|&i| cy + s.rad[i] * st[i]).collect();
    let res: Vec<f64> = px
        .iter()
        .zip(&py)
        .map(|(x, y)| (x - cx).hypot(y - cy) - r)
        .collect();
    let med = median(&res);
    let dev: Vec<f64> = res.iter().map(|v| (v - med).abs()).collect();
    let thr = (2.5 * 1.4826 * median(&dev)).max(0.35);
    let good: Vec<bool> = dev.iter().map(|&d| d <= thr).collect();
    let ng = good.iter().filter(|&&g| g).count();
    let resid = (res
        .iter()
        .zip(&good)
        .filter(|p| *p.1)
        .map(|p| p.0 * p.0)
        .sum::<f64>()
        / ng as f64)
        .sqrt();
    let completeness = ng as f64 / n_rays as f64;
    let (dx, dy): (Vec<f64>, Vec<f64>) = (0..ok.len())
        .filter(|&k| good[k])
        .map(|k| (px[k] - cx, py[k] - cy))
        .unzip();
    let ar = axis_ratio(&dx, &dy);

    let sel: Vec<usize> = (0..ok.len()).filter(|&k| good[k]).map(|k| ok[k]).collect();
    let (mut outer, mut inner, mut bgs, mut rim_h) = (vec![], vec![], vec![], vec![]);
    let mut n_bump = 0usize;
    for &i in &sel {
        let prof = s.rays.row(i);
        let (rr, hh) = (s.rad[i], s.hgt[i]);
        rim_h.push(hh);
        let jp = argmin_abs(rs, rr);
        let mut run = f64::NEG_INFINITY;
        let mut drop: f64 = 0.0;
        for &v in &prof[..=jp] {
            run = run.max(v);
            drop = drop.max(run - v);
        }
        if drop > (0.4 * (hh - s.center)).max(3.0 * sigma) {
            n_bump += 1;
        }
        let lim = rr + r.max(2.0) + 2.0;
        let far: Vec<usize> = (0..rs.len())
            .filter(|&j| rs[j] > rr && rs[j] <= lim)
            .collect();
        if let Some(&last) = far.last() {
            let b = far.iter().map(|&j| prof[j]).fold(f64::INFINITY, f64::min);
            bgs.push(b);
            if let Some(ro) = crossing(prof, rs, jp, last, 0.5 * (hh + b)) {
                outer.push(ro);
            }
        }
        if let Some(ri) = crossing(prof, rs, jp, 0, 0.5 * (hh + s.center)) {
            inner.push(ri);
        }
    }
    let n_good = ng.max(1) as f64;
    let r_outer = if outer.len() as f64 >= 0.5 * n_good {
        Some(median(&outer))
    } else {
        None
    };
    let r_inner = if inner.len() as f64 >= 0.5 * n_good {
        Some(median(&inner))
    } else {
        None
    };
    Ok(Fit {
        cx,
        cy,
        r,
        resid,
        completeness,
        axis_ratio: ar,
        rim: median(&rim_h),
        center: s.center,
        bg: if bgs.is_empty() {
            s.center
        } else {
            median(&bgs)
        },
        r_outer,
        r_inner,
        inner_bump: n_bump as f64 / sel.len().max(1) as f64,
    })
}

/// a.py `_reject_reason` ("" = accepted).
pub fn reject_reason(
    g: &Detection,
    fit: &Fit,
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
        return "中心がくぼんでいない".into();
    }
    if g.dip_nm < p.k_sigma * sigma {
        return format!("くぼみが浅い (雑音の {:.1}σ)", g.dip_nm / sigma);
    }
    if fit.inner_bump > p.max_inner_bump_frac {
        return format!("内側に別の稜線がある ({:.2})", fit.inner_bump);
    }
    String::new()
}

fn rej(g: &Detection, reason: String) -> Rejected {
    Rejected {
        ring: Some(g.clone()),
        x_px: g.x_px,
        y_px: g.y_px,
        reason,
    }
}

/// `a.detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)`.
pub fn detect(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> MethodResult {
    assert!(nm_per_px > 0.0, "nm_per_px が正でない");
    let mut warnings: Vec<String> = vec![];
    let sigma = sigma.max(1e-6);
    let r_min = (p.d_min_nm / 2.0 / nm_per_px).max(1.0);
    let r_max = (p.d_max_nm / 2.0 / nm_per_px).max(r_min);
    let cands = candidates(zs, r_min, r_max, p.k_sigma * sigma);
    let coef = Spline::from_filtered(zs, Mode::Nearest);
    let (cols, rows) = (zs.w, zs.h);

    // refine every candidate (independent → parallel, order kept)
    let fits: Vec<Result<(Detection, Fit), &'static str>> = cands
        .par_iter()
        .map(|&(x0, y0, r0, _resp)| {
            let fit = refine(&coef, x0, y0, r0, r_min, r_max, sigma, p.n_rays)?;
            let rim_height = fit.rim - fit.bg;
            let dip = fit.rim - fit.center;
            let r_out = fit.r_outer.unwrap_or(fit.r);
            let ring = Detection {
                x_px: fit.cx,
                y_px: fit.cy,
                d_center_nm: 2.0 * fit.r * nm_per_px,
                d_outer_nm: fit.r_outer.map(|v| 2.0 * v * nm_per_px),
                d_inner_nm: fit.r_inner.map(|v| 2.0 * v * nm_per_px),
                rim_height_nm: rim_height,
                dip_nm: dip,
                axis_ratio: fit.axis_ratio,
                completeness: fit.completeness,
                resid_nm: fit.resid * nm_per_px,
                // the smaller of dip and rim height (a false ring around a gap has only a large dip)
                score: fit.completeness * dip.min(rim_height).max(0.0) / sigma
                    * (1.0 - fit.resid / fit.r).max(0.0),
                at_edge: at_edge(fit.cx, fit.cy, r_out, cols, rows),
            };
            Ok((ring, fit))
        })
        .collect();

    let mut accepted: Vec<Detection> = vec![];
    let mut rejected: Vec<Rejected> = vec![];
    for (&(x0, y0, _, _), f) in cands.iter().zip(fits) {
        match f {
            Err(why) => rejected.push(Rejected {
                ring: None,
                x_px: x0,
                y_px: y0,
                reason: why.to_string(),
            }),
            Ok((ring, fit)) => {
                let why = reject_reason(&ring, &fit, p, r_min, r_max, sigma);
                if why.is_empty() {
                    accepted.push(ring);
                } else {
                    rejected.push(Rejected {
                        ring: Some(ring),
                        x_px: x0,
                        y_px: y0,
                        reason: why,
                    });
                }
            }
        }
    }

    // duplicates, by decreasing score: overlap = centre distance < 0.8·(r1 + r2)
    accepted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let rad = |g: &Detection| g.d_center_nm / 2.0 / nm_per_px;
    let mut kept: Vec<Detection> = vec![];
    for g in accepted {
        let rg = rad(&g);
        let dup = kept
            .iter()
            .any(|k| (g.x_px - k.x_px).hypot(g.y_px - k.y_px) < 0.8 * (rg + rad(k)));
        if dup {
            rejected.push(rej(&g, "重複".into()));
        } else {
            kept.push(g);
        }
    }

    // composites: ≥ 3 clearly smaller rings (r < 0.7 R) touching or cutting into the circle (d < R + 0.9 r)
    let radius: Vec<f64> = kept.iter().map(rad).collect();
    let composite: Vec<bool> = (0..kept.len())
        .map(|i| {
            let big = radius[i];
            let n_small = (0..kept.len())
                .filter(|&k| {
                    k != i
                        && radius[k] < 0.7 * big
                        && (kept[i].x_px - kept[k].x_px).hypot(kept[i].y_px - kept[k].y_px)
                            < big + 0.9 * radius[k]
                })
                .count();
            n_small >= 3
        })
        .collect();
    if composite.iter().any(|&c| c) {
        let mut rest = vec![];
        let mut comp = vec![];
        for (g, c) in kept.into_iter().zip(&composite) {
            if *c {
                comp.push(g);
            } else {
                rest.push(g);
            }
        }
        kept = rest;
        rejected.extend(comp.iter().map(|g| rej(g, "小さいリングの集まり".into())));
    }

    let mut hmax = p.max_rim_height_nm;
    if kept.len() >= 5 {
        let h_med = median(&kept.iter().map(|g| g.rim_height_nm).collect::<Vec<_>>());
        if hmax.is_none() {
            hmax = Some(3.0 * h_med);
        }
        let hmin = p.min_rim_height_frac * h_med;
        let (keep, low): (Vec<Detection>, Vec<Detection>) =
            kept.into_iter().partition(|g| g.rim_height_nm >= hmin);
        kept = keep;
        let msg = format!("リムが低すぎる (< {} nm、雑音とみなす)", fmt_g(hmin, 3));
        rejected.extend(low.iter().map(|g| rej(g, msg.clone())));
    }
    if let Some(hmax) = hmax {
        let (keep, high): (Vec<Detection>, Vec<Detection>) =
            kept.into_iter().partition(|g| g.rim_height_nm <= hmax);
        kept = keep;
        let msg = format!("リムが高すぎる (> {} nm、凝集塊とみなす)", fmt_g(hmax, 3));
        rejected.extend(high.iter().map(|g| rej(g, msg.clone())));
    }

    if !kept.is_empty() {
        let med_px = median(&kept.iter().map(|g| g.d_center_nm).collect::<Vec<_>>()) / nm_per_px;
        if med_px < 4.0 {
            warnings.push(format!(
                "リムの直径が {med_px:.1} px しかない: 画素が粗く直径の誤差が大きい"
            ));
        }
    }
    kept.sort_by(|a, b| (a.y_px, a.x_px).partial_cmp(&(b.y_px, b.x_px)).unwrap());
    MethodResult {
        rings: kept,
        rejected,
        sigma_nm: sigma,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_g_like_python() {
        assert_eq!(fmt_g(0.123456, 3), "0.123");
        assert_eq!(fmt_g(12.0, 3), "12");
        assert_eq!(fmt_g(1234.5, 3), "1.23e+03");
        assert_eq!(fmt_g(0.00001234, 3), "1.23e-05");
        assert_eq!(fmt_g(0.5, 2), "0.5");
        assert_eq!(fmt_g(99.96, 3), "100");
    }

    #[test]
    fn kernel_sums_to_zero() {
        let k = ring_kernel(4.0);
        assert_eq!(k.w, 15);
        assert!(k.data.iter().sum::<f64>().abs() < 1e-12);
    }
}
