#![allow(clippy::needless_range_loop)] // index loops mirror the numpy code they port
//! Ray sampling inside one watershed basin (c.py `_Basin`; shared by C, H, F, J; F's `near_top` and
//! `shoulders` are [`BasinOptions`]).

use super::rays::{argmin_abs, crossing, directions, parabolic_peak, Rays};
use crate::grid::{Grid, Labels, Mode};
use crate::linalg::{axis_ratio, harmonics, robust_circle};
use crate::ndimage::spline::{linear_at, Spline};
use crate::stats::{arange, median, percentile, rint, searchsorted};

/// Result of [`Basin::refine`] (c.py `_Fit`).
#[derive(Clone, Debug)]
pub struct BasinFit {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    pub resid: f64,
    pub completeness: f64,
    pub axis_ratio: f64,
    pub rim: f64,
    pub center: f64,
    pub bg: f64,
    pub r_outer: Option<f64>,
    pub r_inner: Option<f64>,
    pub tri: f64,
    pub rim_cv: f64,
    /// valid ridge points (x, y)
    pub pts: (Vec<f64>, Vec<f64>),
    pub contrast: f64,
    pub rim_contrast: f64,
}

pub struct BasinSample {
    pub rays: Rays,
    pub center: f64,
    pub rad: Vec<f64>,
    pub hgt: Vec<f64>,
    /// first sample index outside the basin per ray (`rs.len()` if none)
    pub bidx: Vec<usize>,
}

/// Options that differ between the methods that use the basin sampler.
#[derive(Clone, Copy, Debug, Default)]
pub struct BasinOptions {
    /// lower bound of the direction-averaged profile peak above the centre (`min_top`)
    pub min_top: f64,
    /// f.py `near_top`: take each ray's reference peak height only near the expected radius (≤ 1.3·r + 1), so
    /// higher bumps beyond the ridge (on an island) do not make the true ridge look like a low peak
    pub near_top: bool,
    /// f.py `shoulders`: in rays without a peak, take the "shoulder" (where the slope drops) as the ridge
    pub shoulders: bool,
}

pub struct Basin<'a> {
    pub z: &'a Grid,
    pub coef: &'a Spline,
    pub labels: &'a Labels,
    pub own: u32,
    pub sigma: f64,
    pub r_min: f64,
    pub r_max: f64,
    pub th: Vec<f64>,
    pub ct: Vec<f64>,
    pub st: Vec<f64>,
    pub rim_rel_frac: f64,
    pub opt: BasinOptions,
}

impl<'a> Basin<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        z: &'a Grid,
        coef: &'a Spline,
        labels: &'a Labels,
        own: u32,
        sigma: f64,
        r_min: f64,
        r_max: f64,
        n_rays: usize,
        rim_rel_frac: f64,
        opt: BasinOptions,
    ) -> Self {
        let (th, ct, st) = directions(n_rays);
        Self {
            z,
            coef,
            labels,
            own,
            sigma,
            r_min,
            r_max,
            th,
            ct,
            st,
            rim_rel_frac,
            opt,
        }
    }

    /// Rays from `(cx, cy)`; ridge per direction (radius, height) or NaN. `exact` = cubic spline, else bilinear.
    pub fn sample(&self, cx: f64, cy: f64, r: Option<f64>, exact: bool) -> BasinSample {
        let (rows, cols) = (self.labels.h, self.labels.w);
        let (r_lo, r_hi, r_c) = match r {
            None => (0.6, 1.3 * self.r_max + 1.0, 0.5),
            Some(r) => (
                (0.5 * r).max(0.6),
                (1.6 * r + 1.0).min(1.3 * self.r_max + 1.0),
                (0.3 * r).max(0.5),
            ),
        };
        let r_scale = r.unwrap_or(self.r_max);
        let r_far = r_hi + r_scale.max(2.0) + 2.0;
        let dr = 0.25;
        let rs = arange(0.0, r_far + 1e-9, dr);
        let rays = if exact {
            Rays::sample(|x, y| self.coef.at(x, y), cx, cy, &self.ct, &self.st, rs)
        } else {
            Rays::sample(
                |x, y| linear_at(self.z, x, y, Mode::Nearest),
                cx,
                cy,
                &self.ct,
                &self.st,
                rs,
            )
        };
        let rs = &rays.rs;
        let m = rs.len();
        let n = self.th.len();
        let mut bidx = vec![m; n];
        for i in 0..n {
            for (j, &rr) in rs.iter().enumerate().skip(1) {
                let x = cx + rr * self.ct[i];
                let y = cy + rr * self.st[i];
                let xi = (rint(x) as isize).clamp(0, cols as isize - 1) as usize;
                let yi = (rint(y) as isize).clamp(0, rows as isize - 1) as usize;
                let inside = self.labels.get(xi, yi) == self.own
                    && x > -0.5
                    && x < cols as f64 - 0.5
                    && y > -0.5
                    && y < rows as f64 - 0.5;
                if !inside {
                    bidx[i] = j;
                    break;
                }
            }
        }
        let mut cv = vec![];
        for i in 0..n {
            let row = rays.row(i);
            for j in 0..m {
                if rs[j] <= r_c {
                    cv.push(row[j]);
                }
            }
        }
        let center = median(&cv);
        let j_lo = searchsorted(rs, r_lo);
        let j_hi_cap = searchsorted(rs, r_hi);
        let ext = rint(1.25 / dr) as usize;
        // f.py near_top: the reference peak of each ray only up to this index (all peaks otherwise)
        let j_near = match r {
            Some(r) if self.opt.near_top => searchsorted(rs, 1.3 * r + 1.0).max(j_lo + 1),
            _ => usize::MAX,
        };
        let mut found: Vec<(usize, usize, f64, f64)> = vec![]; // ray, j, dj, pk
        for i in 0..n {
            let row = rays.row(i);
            let j_hi = (bidx[i] + ext).min(j_hi_cap).min(m.saturating_sub(2));
            let mut top = f64::NEG_INFINITY;
            let mut top_far = f64::NEG_INFINITY; // f.py near_top: the peaks beyond j_near
            let is_lmax =
                |j: usize| j >= 1 && j + 1 < m && row[j] >= row[j - 1] && row[j] > row[j + 1];
            for j in j_lo.max(1)..=j_hi {
                if j + 1 < m && is_lmax(j) {
                    if j <= j_near {
                        top = top.max(row[j] - center);
                    } else {
                        top_far = top_far.max(row[j] - center);
                    }
                }
            }
            if !top.is_finite() {
                // no peak near the expected radius → the highest peak anywhere
                top = top_far;
            }
            let pick = (j_lo.max(1)..=j_hi)
                .find(|&j| j + 1 < m && is_lmax(j) && row[j] - center >= 0.5 * top);
            if let Some(j) = pick {
                let (dj, pk) = parabolic_peak(row[j - 1], row[j], row[j + 1]);
                found.push((i, j, dj, pk));
            }
        }
        let mut rad = vec![f64::NAN; n];
        let mut hgt = vec![f64::NAN; n];
        // not a step: within max(2 px, ridge radius) beyond the ridge nothing clearly higher
        let rel: Vec<f64> = found.iter().map(|f| f.3 - center).collect();
        let mut lvl = 2.0 * self.sigma;
        if !rel.is_empty() {
            lvl = lvl.max(self.rim_rel_frac * percentile(&rel, 75.0));
        }
        for (f, &rv) in found.iter().zip(&rel) {
            let (i, j, dj, pk) = *f;
            let row = rays.row(i);
            let span = rint(rs[j].max(2.0) / dr) as usize;
            let mut segmax = f64::NEG_INFINITY;
            for o in 0..=span {
                if j + o < m {
                    segmax = segmax.max(row[j + o]);
                }
            }
            let rise = segmax - pk;
            if rv >= lvl && rise <= self.sigma.max(0.25 * rv) {
                rad[i] = rs[j] + dj * dr;
                hgt[i] = pk;
            }
        }
        if let (true, Some(r)) = (self.opt.shoulders, r) {
            // f.py shoulders: a rim swallowed by an island slope (uphill beyond the ridge, no peak) → the first
            // local minimum of the slope after the steepest inner slope where it drops below 0.35× that slope
            // (only within ± 0.4·r of the expected radius)
            let lo_j = searchsorted(rs, (0.4 * r).max(0.5));
            let hi_cap = searchsorted(rs, 1.4 * r + 0.5);
            for i in 0..n {
                if rad[i].is_finite() {
                    continue;
                }
                let row = rays.row(i);
                let d: Vec<f64> = (0..m - 1).map(|j| row[j + 1] - row[j]).collect();
                let hi_j = (bidx[i] + ext)
                    .min(j_hi_cap)
                    .min(m.saturating_sub(2))
                    .min(hi_cap);
                let win = |j: usize| j >= lo_j && j <= hi_j;
                let mut j1 = 0;
                let mut best = f64::NEG_INFINITY;
                for (j, &v) in d.iter().enumerate() {
                    if win(j) && v > best {
                        best = v;
                        j1 = j;
                    }
                }
                let d1 = d[j1];
                let js = (1..d.len().saturating_sub(1)).find(|&j| {
                    d[j] < d[j - 1] && d[j] <= d[j + 1] && win(j) && j > j1 && d[j] < 0.35 * d1
                });
                let Some(js) = js else { continue };
                if d1 <= 0.0 {
                    continue;
                }
                let js = js.min(m - 1);
                let rr = rs[js] + 0.5 * dr;
                let hh = row[js];
                if hh - center >= lvl && (rr - r).abs() <= 0.4 * r + 0.5 {
                    rad[i] = rr;
                    hgt[i] = hh;
                }
            }
        }
        BasinSample {
            rays,
            center,
            rad,
            hgt,
            bidx,
        }
    }

    /// First clear peak of the direction-averaged profile (each ray up to the basin edge + 1.25 px).
    pub fn initial_radius(&self, cx: f64, cy: f64) -> Option<f64> {
        let s = self.sample(cx, cy, None, false);
        let rs = &s.rays.rs;
        let m = rs.len();
        let n = s.rays.n;
        let dr = rs[1] - rs[0];
        let ext = rint(1.25 / dr) as usize;
        let mut sum = vec![0.0; m];
        let mut cnt = vec![0usize; m];
        for i in 0..n {
            let lim = (s.bidx[i] + ext).min(m - 1);
            let row = s.rays.row(i);
            for j in 0..=lim {
                sum[j] += row[j];
                cnt[j] += 1;
            }
        }
        let rel: Vec<f64> = (0..m)
            .map(|j| {
                if cnt[j] as f64 >= 0.5 * n as f64 {
                    sum[j] / cnt[j].max(1) as f64 - s.center
                } else {
                    f64::NAN
                }
            })
            .collect();
        let j_lo = searchsorted(rs, 0.6);
        let j_hi = searchsorted(rs, 1.3 * self.r_max + 1.0);
        let mut cands = vec![];
        for j in j_lo.max(1)..j_hi.min(m - 1) {
            if rel[j].is_finite()
                && rel[j] >= rel[j - 1]
                && (!rel[j + 1].is_finite() || rel[j] > rel[j + 1])
            {
                cands.push(j);
            }
        }
        if cands.is_empty() {
            return None;
        }
        let top = cands
            .iter()
            .map(|&j| rel[j])
            .fold(f64::NEG_INFINITY, f64::max);
        if top < (2.0 * self.sigma).max(self.opt.min_top) {
            return None;
        }
        let best = *cands.iter().find(|&&j| rel[j] >= 0.5 * top)?;
        Some(rs[best].max(0.6))
    }

    /// Refine the centre from `(x0, y0)` and measure the ring (c.py `_Basin.refine`).
    pub fn refine(&self, x0: f64, y0: f64) -> Result<BasinFit, &'static str> {
        let n = self.th.len();
        let min_pts = 6.max(n / 3);
        let (mut cx, mut cy) = (x0, y0);
        let mut r = match self.initial_radius(cx, cy) {
            Some(r) => r,
            None => return Err("くぼみが浅い(方向平均のリムが低い)"),
        };
        for it in 0..6 {
            let s = self.sample(cx, cy, Some(r), false);
            let (px, py): (Vec<f64>, Vec<f64>) = (0..n)
                .filter(|&i| s.rad[i].is_finite())
                .map(|i| (cx + s.rad[i] * self.ct[i], cy + s.rad[i] * self.st[i]))
                .unzip();
            if px.len() < min_pts {
                return Err("稜線が少ない(リムに囲まれていない)");
            }
            let (ncx, ncy, nr, _) = robust_circle(&px, &py);
            if !(ncx.is_finite() && ncy.is_finite() && nr.is_finite()) || nr <= 0.0 {
                return Err("円フィット失敗");
            }
            if (ncx - x0).hypot(ncy - y0) > (0.8 * nr).max(1.5) {
                return Err("中心が穴から大きく動いた");
            }
            let moved = (ncx - cx).hypot(ncy - cy);
            cx = ncx;
            cy = ncy;
            r = nr;
            if moved < 0.1 && it >= 1 {
                break;
            }
        }
        let s = self.sample(cx, cy, Some(r), true);
        self.measure_final(cx, cy, r, &s, min_pts)
    }

    /// The final measurement of `refine` on an exact sample.
    pub fn measure_final(
        &self,
        cx: f64,
        cy: f64,
        r: f64,
        s: &BasinSample,
        min_pts: usize,
    ) -> Result<BasinFit, &'static str> {
        let n = self.th.len();
        let rs = &s.rays.rs;
        let ok: Vec<usize> = (0..n).filter(|&i| s.rad[i].is_finite()).collect();
        if ok.len() < min_pts {
            return Err("稜線が少ない(リムに囲まれていない)");
        }
        let px: Vec<f64> = ok.iter().map(|&i| cx + s.rad[i] * self.ct[i]).collect();
        let py: Vec<f64> = ok.iter().map(|&i| cy + s.rad[i] * self.st[i]).collect();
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
            / ng.max(1) as f64)
            .sqrt();
        let completeness = ng as f64 / n as f64;
        let (dx, dy): (Vec<f64>, Vec<f64>) = (0..ok.len())
            .filter(|&k| good[k])
            .map(|k| (px[k] - cx, py[k] - cy))
            .unzip();
        let ar = axis_ratio(&dx, &dy);
        let th_ok: Vec<f64> = ok.iter().map(|&i| self.th[i]).collect();
        let rad_ok: Vec<f64> = ok.iter().map(|&i| s.rad[i]).collect();
        let tri = if ok.len() >= 8 {
            harmonics(&th_ok, &rad_ok, 3)[3] / r
        } else {
            1.0
        };
        let hrel: Vec<f64> = ok.iter().map(|&i| s.hgt[i] - s.center).collect();
        let hh = if ok.len() >= 8 {
            harmonics(&th_ok, &hrel, 3)
        } else {
            vec![1.0; 4]
        };
        let rim_cv = if hh[0] > 0.0 {
            (hh[1] * hh[1] + hh[2] * hh[2] + hh[3] * hh[3]).sqrt() / hh[0]
        } else {
            9.9
        };

        let sel: Vec<usize> = (0..ok.len()).filter(|&k| good[k]).map(|k| ok[k]).collect();
        let mut outer = vec![];
        let mut inner = vec![];
        let mut bgs = vec![];
        let mut rim_h = vec![];
        for &i in &sel {
            let prof = s.rays.row(i);
            let (rr, hv) = (s.rad[i], s.hgt[i]);
            rim_h.push(hv);
            let jp = argmin_abs(rs, rr);
            let lim = rr + r.max(2.0) + 2.0;
            let far: Vec<usize> = (0..rs.len())
                .filter(|&j| rs[j] > rr && rs[j] <= lim)
                .collect();
            if let Some(&last) = far.last() {
                let b = far.iter().map(|&j| prof[j]).fold(f64::INFINITY, f64::min);
                bgs.push(b);
                if let Some(ro) = crossing(prof, rs, jp, last, 0.5 * (hv + b)) {
                    outer.push(ro);
                }
            }
            if let Some(ri) = crossing(prof, rs, jp, 0, 0.5 * (hv + s.center)) {
                inner.push(ri);
            }
        }
        let dr = rs[1] - rs[0];
        let jr = (r / dr).min(rs.len() as f64 - 2.0);
        let j0 = jr as usize;
        let t = jr - j0 as f64;
        let mut ann_sum = 0.0;
        let mut far_min_sum = 0.0;
        let far_all: Vec<usize> = (0..rs.len())
            .filter(|&j| rs[j] > r && rs[j] <= r + r.max(2.0) + 2.0)
            .collect();
        for i in 0..n {
            let row = s.rays.row(i);
            ann_sum += (1.0 - t) * row[j0] + t * row[j0 + 1];
            if !far_all.is_empty() {
                far_min_sum += far_all
                    .iter()
                    .map(|&j| row[j])
                    .fold(f64::INFINITY, f64::min);
            }
        }
        let ann = ann_sum / n as f64;
        let contrast = ann - s.center;
        let rim_contrast = if far_all.is_empty() {
            contrast
        } else {
            ann - far_min_sum / n as f64
        };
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
        let gx: Vec<f64> = (0..ok.len()).filter(|&k| good[k]).map(|k| px[k]).collect();
        let gy: Vec<f64> = (0..ok.len()).filter(|&k| good[k]).map(|k| py[k]).collect();
        Ok(BasinFit {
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
            tri,
            rim_cv,
            pts: (gx, gy),
            contrast,
            rim_contrast,
        })
    }
}
