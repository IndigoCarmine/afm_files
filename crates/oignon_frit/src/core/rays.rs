//! Radial rays from a centre: ridge per direction and a circle through the ridge points
//! (d.py `_sample` / `measure`, reused by ring tune's centre fit).

use crate::linalg::{axis_ratio, robust_circle};
use crate::ndimage::spline::Spline;
use crate::stats::{arange, linspace, median, percentile};

/// Profiles along `n` rays: `p[i * rs.len() + j]` = image at `centre + rs[j]·(ct[i], st[i])`.
pub struct Rays {
    pub rs: Vec<f64>,
    pub n: usize,
    pub p: Vec<f64>,
}

impl Rays {
    pub fn sample(
        f: impl Fn(f64, f64) -> f64,
        cx: f64,
        cy: f64,
        ct: &[f64],
        st: &[f64],
        rs: Vec<f64>,
    ) -> Self {
        let n = ct.len();
        let m = rs.len();
        let mut p = Vec::with_capacity(n * m);
        for i in 0..n {
            for &r in &rs {
                p.push(f(cx + r * ct[i], cy + r * st[i]));
            }
        }
        Self { rs, n, p }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        let m = self.rs.len();
        &self.p[i * m..(i + 1) * m]
    }
}

/// Unit vectors of `n` evenly spaced directions (`linspace(0, 2π, n, endpoint=False)`).
pub fn directions(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let th = linspace(0.0, std::f64::consts::TAU, n, false);
    let ct = th.iter().map(|t| t.cos()).collect();
    let st = th.iter().map(|t| t.sin()).collect();
    (th, ct, st)
}

/// First position along `prof` from `start` towards `stop` where it drops to `level` or below (linear
/// interpolation in `rs`). afmdb's `_crossing`.
pub fn crossing(prof: &[f64], rs: &[f64], start: usize, stop: usize, level: f64) -> Option<f64> {
    if start == stop {
        return None;
    }
    let up = stop > start;
    let mut j = start;
    while j != stop {
        let k = if up { j + 1 } else { j - 1 };
        if prof[k] <= level {
            let (p0, p1) = (prof[j], prof[k]);
            let t = if p0 != p1 {
                (p0 - level) / (p0 - p1)
            } else {
                0.0
            };
            return Some(rs[j] + t * (rs[k] - rs[j]));
        }
        j = k;
    }
    None
}

/// Parabolic sub-sample offset of a local maximum at `c` with neighbours `m`, `p` (clipped to ±0.5) and the
/// interpolated peak height.
#[inline]
pub fn parabolic_peak(m: f64, c: f64, p: f64) -> (f64, f64) {
    let den = m - 2.0 * c + p;
    let mut dj = if den < 0.0 { 0.5 * (m - p) / den } else { 0.0 };
    if !dj.is_finite() {
        dj = 0.0;
    }
    let dj = dj.clamp(-0.5, 0.5);
    (dj, c - 0.25 * (m - p) * dj)
}

/// Result of [`measure`] (lengths in px, heights in the image unit).
#[derive(Clone, Debug)]
pub struct RayFit {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    pub resid: f64,
    pub completeness: f64,
    pub axis_ratio: f64,
    /// median ridge height (absolute)
    pub rim: f64,
    /// median height near the centre
    pub center: f64,
    /// median outer background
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

/// d.py `_sample`.
#[allow(clippy::too_many_arguments)]
fn sample_d(
    coef: &Spline,
    cx: f64,
    cy: f64,
    r: f64,
    r_hi: f64,
    sigma: f64,
    ct: &[f64],
    st: &[f64],
) -> Sampled {
    let n = ct.len();
    let r_lo = (0.35 * r).max(0.75);
    let r_far = r_hi + r.max(2.0) + 2.0;
    let dr = 0.25;
    let rs = arange(0.0, r_far + 1e-9, dr);
    let rays = Rays::sample(|x, y| coef.at(x, y), cx, cy, ct, st, rs);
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
    let win: Vec<usize> = (0..m).filter(|&j| rs[j] >= r_lo && rs[j] <= r_hi).collect();
    let mut rad = vec![f64::NAN; n];
    let mut hgt = vec![f64::NAN; n];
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
    let mut found: Vec<(usize, f64, f64)> = vec![]; // (ray, dj + index, pk)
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
        let pick = (1..len.saturating_sub(1))
            .find(|&k| lm[k] && seg[k] - center >= 0.5 * top && seg[k] - center > 0.0);
        if let Some(k) = pick {
            let (dj, pk) = parabolic_peak(seg[k - 1], seg[k], seg[k + 1]);
            found.push((i, (j0 + k) as f64 + dj, pk));
        }
    }
    let rel: Vec<f64> = found.iter().map(|f| f.2 - center).collect();
    let mut lvl = 2.0 * sigma;
    if !rel.is_empty() {
        lvl = lvl.max(0.4 * percentile(&rel, 75.0));
    }
    for (f, &rv) in found.iter().zip(&rel) {
        if rv >= lvl {
            rad[f.0] = f.1 * dr;
            hgt[f.0] = f.2;
        }
    }
    Sampled {
        rays,
        center,
        rad,
        hgt,
    }
}

/// d.py `measure`: fit a circle to the rim ridge around `(x0, y0)`; `r0` is the starting radius.
/// `coef` is the spline of the image; `r_max`, `r0` in px.
pub fn measure(
    coef: &Spline,
    x0: f64,
    y0: f64,
    r0: f64,
    r_max: f64,
    sigma: f64,
    n_rays: usize,
) -> Result<RayFit, &'static str> {
    let (_th, ct, st) = directions(n_rays);
    let min_pts = 6.max(n_rays / 3);
    let (mut cx, mut cy, mut r) = (x0, y0, r0);
    for _ in 0..8 {
        let r_hi = (1.6 * r + 1.0).min(1.15 * r_max + 1.0);
        let s = sample_d(coef, cx, cy, r, r_hi, sigma, &ct, &st);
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
        if (ncx - x0).hypot(ncy - y0) > r0.max(0.75 * nr).max(1.5) {
            return Err("中心が大きく動いた");
        }
        let moved = (ncx - cx).hypot(ncy - cy);
        cx = ncx;
        cy = ncy;
        r = nr;
        if moved < 0.05 {
            break;
        }
    }
    let r_hi = (1.6 * r + 1.0).min(1.15 * r_max + 1.0);
    let s = sample_d(coef, cx, cy, r, r_hi, sigma, &ct, &st);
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
        / ng.max(1) as f64)
        .sqrt();
    let completeness = ng as f64 / n_rays as f64;
    let (dx, dy): (Vec<f64>, Vec<f64>) = (0..ok.len())
        .filter(|&k| good[k])
        .map(|k| (px[k] - cx, py[k] - cy))
        .unzip();
    let ar = axis_ratio(&dx, &dy);

    let sel: Vec<usize> = (0..ok.len()).filter(|&k| good[k]).map(|k| ok[k]).collect();
    let mut outer = vec![];
    let mut inner = vec![];
    let mut bgs = vec![];
    let mut rim_h = vec![];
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
    Ok(RayFit {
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

/// `np.argmin(np.abs(rs - v))` (first index on ties).
pub fn argmin_abs(rs: &[f64], v: f64) -> usize {
    let mut best = 0;
    let mut bd = f64::INFINITY;
    for (j, &x) in rs.iter().enumerate() {
        let d = (x - v).abs();
        if d < bd {
            bd = d;
            best = j;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{Grid, Mode};

    /// A ring with a Gaussian rim of radius `r` at `(cx, cy)`.
    pub fn ring_image(w: usize, h: usize, cx: f64, cy: f64, r: f64) -> Grid {
        Grid::from_fn(w, h, |x, y| {
            let rho = (x as f64 - cx).hypot(y as f64 - cy);
            2.0 * (-(rho - r).powi(2) / (2.0 * 1.2f64.powi(2))).exp()
        })
    }

    #[test]
    fn measure_finds_the_ring() {
        let g = ring_image(48, 48, 23.3, 24.6, 8.0);
        let s = Spline::from_filtered(&g, Mode::Nearest);
        let f = measure(&s, 25.0, 23.0, 7.0, 15.0, 0.01, 48).unwrap();
        assert!(
            (f.cx - 23.3).abs() < 0.05 && (f.cy - 24.6).abs() < 0.05,
            "{f:?}"
        );
        assert!((f.r - 8.0).abs() < 0.1, "{f:?}");
        assert!(f.completeness > 0.95);
        assert!(f.r_outer.unwrap() > 8.5);
    }
}
