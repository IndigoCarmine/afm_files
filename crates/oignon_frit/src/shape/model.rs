//! The image-level torus model of method S (`_torus`, `_Patch`, `fit_image`, `_resid_corr` of ring_shape.py).

use super::lsq::least_squares;
use super::ShapeParams;
use crate::grid::Grid;
use crate::linalg::pinv;
use nalgebra::DMatrix;

/// One ring's fit in pixel units (`ShapeFit` of ring_shape.py).
#[derive(Clone, Debug)]
pub struct Torus {
    pub x: f64,
    pub y: f64,
    pub r0: f64,
    /// (a_n, b_n), n = 2..N [px]
    pub coef: Vec<(f64, f64)>,
    pub h: f64,
    pub w: f64,
    pub s: f64,
    /// c1, s1, c2, s2
    pub hh: [f64; 4],
    /// b0, bx, by
    pub bg: [f64; 3],
    /// covariance of the coefficients, row-major 2(N−1) × 2(N−1) [px²]
    pub cov: Option<Vec<f64>>,
    pub resid: f64,
    pub n_data: usize,
    pub corr: f64,
    pub rss: f64,
    pub ok: bool,
}

impl Torus {
    pub fn circle(x: f64, y: f64, r0: f64, w: f64) -> Self {
        Torus {
            x,
            y,
            r0,
            coef: vec![],
            h: 1.0,
            w,
            s: 0.0,
            hh: [0.0; 4],
            bg: [0.0; 3],
            cov: None,
            resid: 0.0,
            n_data: 0,
            corr: 1.0,
            rss: 0.0,
            ok: true,
        }
    }

    /// Fitted order N (1 = circle).
    pub fn order(&self) -> usize {
        self.coef.len() + 1
    }

    pub fn w_out(&self) -> f64 {
        self.w * (1.0 + self.s)
    }

    fn padded(&self, n: usize) -> Vec<(f64, f64)> {
        let mut c = vec![(0.0, 0.0); n.saturating_sub(1)];
        for (k, v) in self.coef.iter().take(c.len()).enumerate() {
            c[k] = *v;
        }
        c
    }
}

/// Torus heights at the sample points `(xs[c], ys[r])` (row-major `ys.len() × xs.len()`), and with `jac` the
/// derivative columns: x, y, r0, (a_n, b_n)…, h, w, [s if `skew`], height harmonics (2·nh).
pub fn torus(
    f: &Torus,
    xs: &[f64],
    ys: &[f64],
    nh: usize,
    skew: bool,
    jac: bool,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let ns = xs.len() * ys.len();
    let nc = f.coef.len();
    let ncols = 3 + 2 * nc + 2 + skew as usize + 2 * nh;
    let mut t = Vec::with_capacity(ns);
    let mut cols: Vec<Vec<f64>> = if jac {
        (0..ncols).map(|_| Vec::with_capacity(ns)).collect()
    } else {
        vec![]
    };
    let mut cn = vec![0.0; nc];
    let mut sn = vec![0.0; nc];
    for &yv in ys {
        for &xv in xs {
            let dx = xv - f.x;
            let dy = yv - f.y;
            let rho = dx.hypot(dy).max(1e-6);
            let phi = dy.atan2(dx);
            let (s1, c1) = phi.sin_cos();
            let mut r = f.r0;
            let mut rp = 0.0;
            for (k, &(a, b)) in f.coef.iter().enumerate() {
                let n = (k + 2) as f64;
                let (s_, c_) = (n * phi).sin_cos();
                cn[k] = c_;
                sn[k] = s_;
                r += a * c_ + b * s_;
                rp += n * (-a * s_ + b * c_);
            }
            let (s2, c2) = if nh >= 2 {
                (2.0 * phi).sin_cos()
            } else {
                (0.0, 0.0)
            };
            let hh = &f.hh;
            let mut hrel = 1.0;
            let mut hp = 0.0;
            if nh >= 1 {
                hrel += hh[0] * c1 + hh[1] * s1;
                hp += -hh[0] * s1 + hh[1] * c1;
            }
            if nh >= 2 {
                hrel += hh[2] * c2 + hh[3] * s2;
                hp += -2.0 * hh[2] * s2 + 2.0 * hh[3] * c2;
            }
            let u = rho - r;
            let sgn = if u < 0.0 { -1.0 } else { 1.0 };
            let ww = f.w * (1.0 + sgn * f.s);
            let g = (-u * u / (2.0 * ww * ww)).exp();
            let tv = f.h * hrel * g;
            t.push(tv);
            if !jac {
                continue;
            }
            let dtdu = -tv * u / (ww * ww);
            let dphix = dy / (rho * rho);
            let dphiy = -dx / (rho * rho);
            let drx = -dx / rho;
            let dry = -dy / rho;
            let hg = f.h * g;
            let mut k = 0;
            let mut push = |v: f64| {
                cols[k].push(v);
                k += 1;
            };
            push(dtdu * (drx - rp * dphix) + hg * hp * dphix);
            push(dtdu * (dry - rp * dphiy) + hg * hp * dphiy);
            push(-dtdu);
            for j in 0..nc {
                push(-dtdu * cn[j]);
                push(-dtdu * sn[j]);
            }
            push(hrel * g);
            let q = tv * u * u / (ww * ww * ww);
            push(q * (1.0 + sgn * f.s));
            if skew {
                push(q * sgn * f.w);
            }
            if nh >= 1 {
                push(hg * c1);
                push(hg * s1);
            }
            if nh >= 2 {
                push(hg * c2);
                push(hg * s2);
            }
        }
    }
    (t, cols)
}

/// The window of one ring: the pixels within `rad` of the centre and the `os`-times oversampled grid
/// (padded by 3·psf for the blur).
pub struct Patch {
    pub i0: usize,
    pub j0: usize,
    pub hh: usize,
    pub ww: usize,
    pub mask: Vec<bool>,
    pub inside_frac: f64,
    pub z: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub os: usize,
    pub psf: f64,
    /// sample coordinates: columns `xs`, rows `ys`
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    /// blur + pixel mean as banded operators (rows, columns): (first sample index, weights) per pixel
    ky: Vec<(usize, Vec<f64>)>,
    kx: Vec<(usize, Vec<f64>)>,
}

/// `gaussian_filter(·, sigma, mode="nearest")` along one axis of `n_os = n·os` samples followed by the mean of
/// each block of `os`, as one banded operator per output pixel.
fn blur_mean_operator(n: usize, os: usize, sigma: f64) -> Vec<(usize, Vec<f64>)> {
    let n_os = n * os;
    let radius = crate::ndimage::gaussian::gaussian_radius(sigma);
    let k = crate::ndimage::gaussian::gaussian_kernel1d(sigma, 0, radius);
    let r = radius as isize;
    (0..n)
        .map(|px| {
            let mut dense = vec![0.0; n_os];
            for p in 0..os {
                let i = (px * os + p) as isize;
                for (t, &kv) in k.iter().enumerate() {
                    let src = (i - (t as isize - r)).clamp(0, n_os as isize - 1) as usize;
                    dense[src] += kv / os as f64;
                }
            }
            let first = dense.iter().position(|&v| v != 0.0).unwrap_or(0);
            let last = dense.iter().rposition(|&v| v != 0.0).unwrap_or(0);
            (first, dense[first..=last].to_vec())
        })
        .collect()
}

impl Patch {
    pub fn new(z: &Grid, cx: f64, cy: f64, rad: f64, os: usize, psf: f64) -> Self {
        let (hgt, wid) = (z.h as i64, z.w as i64);
        let pad = if psf > 0.0 {
            (3.0 * psf).ceil() as i64
        } else {
            0
        };
        let rr = rad.ceil() as i64 + pad;
        let (fy, fx) = (cy.floor() as i64, cx.floor() as i64);
        let (i0, i1) = ((fy - rr).max(0), (fy + rr + 2).min(hgt));
        let (j0, j1) = ((fx - rr).max(0), (fx + rr + 2).min(wid));
        let hh = (i1 - i0).max(0) as usize;
        let ww = (j1 - j0).max(0) as usize;
        let (i0, j0) = (i0.max(0) as usize, j0.max(0) as usize);
        let mut mask = vec![false; hh * ww];
        let (mut zv, mut xv, mut yv) = (vec![], vec![], vec![]);
        for a in 0..hh {
            for b in 0..ww {
                let (ii, jj) = ((i0 + a) as f64, (j0 + b) as f64);
                if (jj - cx).hypot(ii - cy) <= rad {
                    mask[a * ww + b] = true;
                    zv.push(z.get(j0 + b, i0 + a));
                    xv.push(jj);
                    yv.push(ii);
                }
            }
        }
        let circ = std::f64::consts::PI * rad * rad;
        let inside_frac = zv.len() as f64 / circ.max(1.0);
        let off: Vec<f64> = (0..os)
            .map(|k| (k as f64 + 0.5) / os as f64 - 0.5)
            .collect();
        let mut xs = Vec::with_capacity(ww * os);
        for b in 0..ww {
            for &o in &off {
                xs.push((j0 + b) as f64 + o);
            }
        }
        let mut ys = Vec::with_capacity(hh * os);
        for a in 0..hh {
            for &o in &off {
                ys.push((i0 + a) as f64 + o);
            }
        }
        let (ky, kx) = if psf > 0.0 && hh > 0 && ww > 0 {
            (
                blur_mean_operator(hh, os, psf * os as f64),
                blur_mean_operator(ww, os, psf * os as f64),
            )
        } else {
            (vec![], vec![])
        };
        Patch {
            i0,
            j0,
            hh,
            ww,
            mask,
            inside_frac,
            z: zv,
            x: xv,
            y: yv,
            os,
            psf,
            xs,
            ys,
            ky,
            kx,
        }
    }

    /// Sample grid → window pixels (blur → pixel mean → inside the circle).
    pub fn reduce(&self, a: &[f64]) -> Vec<f64> {
        let (sw, os) = (self.ww * self.os, self.os);
        let mut out = Vec::with_capacity(self.z.len());
        if self.psf > 0.0 {
            // rows: t[r][v] = Σ_u ky[r][u] a[u][v]; columns only for the pixels inside the circle
            let mut t = vec![0.0; sw];
            for r in 0..self.hh {
                if !self.mask[r * self.ww..(r + 1) * self.ww].iter().any(|&m| m) {
                    continue;
                }
                t.iter_mut().for_each(|v| *v = 0.0);
                let (u0, wy) = &self.ky[r];
                for (k, &w) in wy.iter().enumerate() {
                    let row = &a[(u0 + k) * sw..(u0 + k + 1) * sw];
                    for (tv, &av) in t.iter_mut().zip(row) {
                        *tv += w * av;
                    }
                }
                for c in 0..self.ww {
                    if !self.mask[r * self.ww + c] {
                        continue;
                    }
                    let (v0, wx) = &self.kx[c];
                    out.push(
                        wx.iter()
                            .zip(&t[*v0..v0 + wx.len()])
                            .map(|(w, v)| w * v)
                            .sum(),
                    );
                }
            }
            return out;
        }
        let norm = 1.0 / (os * os) as f64;
        for r in 0..self.hh {
            for c in 0..self.ww {
                if !self.mask[r * self.ww + c] {
                    continue;
                }
                let mut s = 0.0;
                for p in 0..os {
                    let row = &a[(r * os + p) * sw + c * os..(r * os + p) * sw + c * os + os];
                    for v in row {
                        s += v;
                    }
                }
                out.push(s * norm);
            }
        }
        out
    }
}

fn pack(f: &Torus, nh: usize, skew: bool) -> Vec<f64> {
    let mut v = vec![f.x, f.y, f.r0];
    for &(a, b) in &f.coef {
        v.push(a);
        v.push(b);
    }
    v.push(f.h);
    v.push(f.w);
    if skew {
        v.push(f.s);
    }
    v.extend_from_slice(&f.hh[..2 * nh]);
    v.extend_from_slice(&f.bg);
    v
}

fn unpack(v: &[f64], n: usize, nh: usize, skew: bool, base: &Torus) -> Torus {
    let mut k = 3 + 2 * (n - 1);
    let coef = (0..n - 1).map(|j| (v[3 + 2 * j], v[4 + 2 * j])).collect();
    let (h, w) = (v[k], v[k + 1]);
    k += 2;
    let mut s = 0.0;
    if skew {
        s = v[k];
        k += 1;
    }
    let mut hh = [0.0; 4];
    hh[..2 * nh].copy_from_slice(&v[k..k + 2 * nh]);
    k += 2 * nh;
    let bg = [v[k], v[k + 1], v[k + 2]];
    Torus {
        x: v[0],
        y: v[1],
        r0: v[2],
        coef,
        h,
        w,
        s,
        hh,
        bg,
        ..base.clone()
    }
}

/// Fit the model to the window pixels (`fit_image`). `nb` = the neighbour layer on the sample grid,
/// `reference` = the detection circle (x, y, r) [px] that bounds centre, r0 and coefficients.
pub fn fit_image(
    pt: &Patch,
    init: &Torus,
    n: usize,
    nb: Option<&[f64]>,
    sigma: f64,
    p: &ShapeParams,
    reference: (f64, f64, f64),
) -> Torus {
    let nh = p.height_harmonics.min(2);
    let skew = p.skew;
    let base = Torus {
        coef: init.padded(n),
        ..init.clone()
    };
    let mut v0 = pack(&base, nh, skew);
    let nv = v0.len();
    let nc = 2 * (n - 1);
    let npx = pt.z.len();
    let cx = pt.x.iter().sum::<f64>() / npx as f64;
    let cy = pt.y.iter().sum::<f64>() / npx as f64;
    let sc = base.r0.max(1.0);
    let i_h = 3 + nc;
    let i_bg = nv - 3;
    let prior_idx: Vec<usize> = (3..3 + nc).collect();
    let hh_idx: Vec<usize> = (i_h + 2 + skew as usize..i_bg).collect();
    let sig = sigma.max(1e-6);
    let np = prior_idx.len() + hh_idx.len();
    let px: Vec<f64> = pt.x.iter().map(|&x| (x - cx) / sc).collect();
    let py: Vec<f64> = pt.y.iter().map(|&y| (y - cy) / sc).collect();

    let model = |v: &[f64], jac: bool| -> (Vec<f64>, Option<DMatrix<f64>>) {
        let f = unpack(v, n, nh, skew, &base);
        let (t, cols) = torus(&f, &pt.xs, &pt.ys, nh, skew, jac);
        let (mm, on): (Vec<f64>, Option<Vec<bool>>) = match nb {
            Some(l) => {
                let on: Vec<bool> = t.iter().zip(l).map(|(a, b)| a >= b).collect();
                (
                    t.iter()
                        .zip(l)
                        .zip(&on)
                        .map(|((&a, &b), &o)| if o { a } else { b })
                        .collect(),
                    Some(on),
                )
            }
            None => (t, None),
        };
        let mut m = pt.reduce(&mm);
        for i in 0..npx {
            m[i] += f.bg[0] + f.bg[1] * px[i] + f.bg[2] * py[i];
        }
        if !jac {
            return (m, None);
        }
        let mut j = DMatrix::<f64>::zeros(npx + np, nv);
        for (k, c) in cols.iter().enumerate() {
            let col = match &on {
                Some(on) => pt.reduce(
                    &c.iter()
                        .zip(on)
                        .map(|(&a, &o)| if o { a } else { 0.0 })
                        .collect::<Vec<_>>(),
                ),
                None => pt.reduce(c),
            };
            for i in 0..npx {
                j[(i, k)] = col[i];
            }
        }
        for i in 0..npx {
            j[(i, i_bg)] = 1.0;
            j[(i, i_bg + 1)] = px[i];
            j[(i, i_bg + 2)] = py[i];
        }
        for (r, &k) in prior_idx.iter().enumerate() {
            j[(npx + r, k)] = sig / (p.ridge * sc);
        }
        for (r, &k) in hh_idx.iter().enumerate() {
            j[(npx + prior_idx.len() + r, k)] = sig;
        }
        (m, Some(j))
    };
    let fun = |v: &[f64]| -> Vec<f64> {
        let (m, _) = model(v, false);
        let mut r: Vec<f64> = m.iter().zip(&pt.z).map(|(a, b)| a - b).collect();
        for &k in &prior_idx {
            r.push(sig * v[k] / (p.ridge * sc));
        }
        for &k in &hh_idx {
            r.push(sig * v[k]);
        }
        r
    };
    let jacf = |v: &[f64]| model(v, true).1.unwrap();

    let mut lo = vec![f64::NEG_INFINITY; nv];
    let mut hi = vec![f64::INFINITY; nv];
    let (rx, ry, rr) = reference;
    let rr = rr.max(1.0);
    lo[0] = rx - p.max_shift * rr;
    hi[0] = rx + p.max_shift * rr;
    lo[1] = ry - p.max_shift * rr;
    hi[1] = ry + p.max_shift * rr;
    lo[2] = (p.r_range.0 * rr).max(0.6);
    hi[2] = p.r_range.1 * rr;
    for k in 3..3 + nc {
        lo[k] = -p.max_coef * rr;
        hi[k] = p.max_coef * rr;
    }
    lo[i_h] = 1e-3;
    lo[i_h + 1] = 0.3;
    hi[i_h + 1] = (p.max_w_frac * rr).max(1.5);
    if skew {
        lo[i_h + 2] = -0.6;
        hi[i_h + 2] = 0.6;
    }
    for &k in &hh_idx {
        lo[k] = -0.95;
        hi[k] = 0.95;
    }
    for k in 0..nv {
        v0[k] = v0[k].max(lo[k] + 1e-9).min(hi[k] - 1e-9);
    }
    let fail = Torus {
        ok: false,
        ..base.clone()
    };
    let fsc = 2.5 * sig;
    let Some(r) = least_squares(fun, jacf, &v0, &lo, &hi, fsc, p.max_nfev) else {
        return fail;
    };
    let x = r.x;
    let f = unpack(&x, n, nh, skew, &base);
    let (m, jm) = model(&x, true);
    let jm = jm.unwrap();
    let res: Vec<f64> = m.iter().zip(&pt.z).map(|(a, b)| a - b).collect();
    // covariance with the robust (soft L1) weights on the Jacobian, plus the prior rows
    let u: Vec<f64> = res.iter().map(|&e| (e / fsc).powi(2)).collect();
    let wr: Vec<f64> = u.iter().map(|&u| 1.0 / (1.0 + u).sqrt()).collect();
    let mut a = vec![0.0; nv * nv];
    for i in 0..npx + np {
        let wi = if i < npx { wr[i] } else { 1.0 };
        for k in 0..nv {
            let jk = jm[(i, k)];
            if jk == 0.0 {
                continue;
            }
            for l in 0..nv {
                a[k * nv + l] += wi * jk * jm[(i, l)];
            }
        }
    }
    let s2 = wr.iter().zip(&res).map(|(w, e)| w * e * e).sum::<f64>()
        / (npx as f64 - nv as f64).max(1.0);
    let pa = pinv(&a, nv);
    let corr = resid_corr(pt, &res);
    let cov = if pa.iter().all(|v| v.is_finite()) {
        let mut c = Vec::with_capacity(nc * nc);
        for k in 3..3 + nc {
            for l in 3..3 + nc {
                c.push(pa[k * nv + l] * s2 * corr);
            }
        }
        Some(c)
    } else {
        None
    };
    let rss = 2.0 * fsc * fsc * u.iter().map(|&u| (1.0 + u).sqrt() - 1.0).sum::<f64>();
    let stuck = (0..3).any(|k| (x[k] - lo[k]).min(hi[k] - x[k]) < 1e-3 * (hi[k] - lo[k]));
    let ok = x.iter().all(|v| v.is_finite()) && f.r0 > 0.6 && !stuck && f.h > 2.0 * sig;
    let resid = (res.iter().map(|e| e * e).sum::<f64>() / npx as f64).sqrt();
    Torus {
        cov,
        resid,
        n_data: npx,
        rss,
        corr,
        ok,
        ..f
    }
}

/// Variance factor Π (1 + ρ)/(1 − ρ) from the lag-1 correlation of the residuals along x and y (ρ in 0..0.8).
pub fn resid_corr(pt: &Patch, res: &[f64]) -> f64 {
    let (hh, ww) = (pt.hh, pt.ww);
    let mean = res.iter().sum::<f64>() / res.len().max(1) as f64;
    let mut a = vec![0.0; hh * ww];
    let mut k = 0;
    for (i, &m) in pt.mask.iter().enumerate() {
        if m {
            a[i] = res[k] - mean;
            k += 1;
        }
    }
    let mut out = 1.0;
    for (dr, dc) in [(0usize, 1usize), (1, 0)] {
        let (mut cnt, mut s01, mut s00, mut s11) = (0usize, 0.0, 0.0, 0.0);
        for r in 0..hh.saturating_sub(dr) {
            for c in 0..ww.saturating_sub(dc) {
                let (i0, i1) = (r * ww + c, (r + dr) * ww + c + dc);
                if pt.mask[i0] && pt.mask[i1] {
                    cnt += 1;
                    s01 += a[i0] * a[i1];
                    s00 += a[i0] * a[i0];
                    s11 += a[i1] * a[i1];
                }
            }
        }
        if cnt < 10 {
            continue;
        }
        let rho = (s01 / (s00 * s11).sqrt().max(1e-12)).clamp(0.0, 0.8);
        out *= (1.0 + rho) / (1.0 - rho);
    }
    out
}

#[cfg(test)]
mod blur_tests {
    use super::*;
    use crate::grid::Mode;
    use crate::ndimage::gaussian::gaussian_filter;

    /// The banded blur + pixel-mean operator equals `gaussian_filter(nearest)` followed by the block mean.
    #[test]
    fn banded_reduce_equals_blur_then_mean() {
        let z = Grid::from_fn(40, 40, |x, y| ((x * 7 + y * 3) % 11) as f64);
        let (os, psf) = (2usize, 1.7);
        let pt = Patch::new(&z, 19.3, 20.6, 9.0, os, psf);
        let (sw, sh) = (pt.ww * os, pt.hh * os);
        let a: Vec<f64> = (0..sw * sh)
            .map(|i| ((i * 37) % 101) as f64 * 0.01 - 0.3)
            .collect();
        let got = pt.reduce(&a);
        let b = gaussian_filter(&Grid::from_vec(sw, sh, a), psf * os as f64, Mode::Nearest);
        let mut want = vec![];
        for r in 0..pt.hh {
            for c in 0..pt.ww {
                if pt.mask[r * pt.ww + c] {
                    let mut s = 0.0;
                    for p in 0..os {
                        for q in 0..os {
                            s += b.get(c * os + q, r * os + p);
                        }
                    }
                    want.push(s / (os * os) as f64);
                }
            }
        }
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{g} vs {w}");
        }
    }
}
