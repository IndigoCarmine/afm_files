//! Torus fits and the measures taken from them (`b.py _patch`, `_fit_torus`, `_fit_blob`, `_fit_ellipse`,
//! `_completeness`, `_inner_ridge`, `_data_dip`).

use super::model::{blob, blob_jac, ellipse, ellipse_jac, torus, torus_jac, KAPPA_HI, KAPPA_LO};
use super::Params;
use crate::grid::{Grid, Mask};
use crate::linalg::pinv;
use crate::optim::{least_squares, robust_lm, Loss, LsqOptions, XScale};
use crate::stats::{linspace, percentile, rint};

/// Upper bound of the angular modulation a, b.
pub const MOD_MAX: f64 = 0.9;

/// A successful torus fit (`_Fit` with `ok = True`). Coordinates in nm, absolute.
#[derive(Clone, Debug)]
pub struct Fit {
    /// [b0, bx, by, h, cx, cy, R, w, a, b, κ] (plane in absolute coordinates)
    pub p: [f64; 11],
    pub r_err: f64,
    pub ssr: f64,
    pub sst: f64,
    pub n: usize,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    /// pixels where the fit quality is measured (ρ ≤ R + max(2w, 1 px))
    pub core: Vec<bool>,
}

/// A fixed neighbour ring (cx, cy, R, w) in nm.
pub type Neighbour = (f64, f64, f64, f64);

/// `_patch`: pixels (nm) of `flat` within `rad` of (cx, cy).
fn patch(
    flat: &Grid,
    cx: f64,
    cy: f64,
    rad: f64,
    sx: f64,
    sy: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (cols, rows) = (flat.w as i64, flat.h as i64);
    let c0 = 0i64.max(((cx - rad) / sx).floor() as i64);
    let c1 = cols.min(((cx + rad) / sx).ceil() as i64 + 1);
    let r0 = 0i64.max(((cy - rad) / sy).floor() as i64);
    let r1 = rows.min(((cy + rad) / sy).ceil() as i64 + 1);
    let (mut x, mut y, mut z) = (vec![], vec![], vec![]);
    for yy in r0..r1 {
        for xx in c0..c1 {
            let (xn, yn) = (xx as f64 * sx, yy as f64 * sy);
            if (xn - cx).powi(2) + (yn - cy).powi(2) <= rad * rad {
                x.push(xn);
                y.push(yn);
                z.push(flat.get(xx as usize, yy as usize));
            }
        }
    }
    (x, y, z)
}

/// `_fit_torus(flat, cx, cy, R0, w0, sigma, sx, sy, p, neighbours, exact)`; `Err(reason)` when it fails.
///
/// `exact = true`: the bounded TRF least squares (scipy's `least_squares`, soft_l1, `x_scale="jac"`,
/// `max_nfev=100`, `ftol=xtol=1e-6`); else the quick [`robust_lm`] (25 iterations, ftol 1e-3).
#[allow(clippy::too_many_arguments)]
pub fn fit_torus(
    flat: &Grid,
    cx: f64,
    cy: f64,
    r0: f64,
    w0: f64,
    sigma: f64,
    sx: f64,
    sy: f64,
    p: &Params,
    neighbours: &[Neighbour],
    exact: bool,
) -> Result<Fit, String> {
    let px = (sx * sy).sqrt();
    let rad = r0 + (2.5 * w0).max(0.4 * r0).max(1.5 * px) + 0.5 * px;
    let (mut x, mut y, mut z) = patch(flat, cx, cy, rad, sx, sy);
    if !neighbours.is_empty() {
        let own: Vec<f64> = x
            .iter()
            .zip(&y)
            .map(|(&a, &b)| ((a - cx).hypot(b - cy) - r0).abs())
            .collect();
        let mut keep = vec![true; x.len()];
        for &(ncx, ncy, nr, nw) in neighbours {
            for i in 0..x.len() {
                let rn = (x[i] - ncx).hypot(y[i] - ncy);
                let other = (rn - nr).abs();
                let near = other < own[i] + 0.5 * nw && other < 2.5 * nw;
                let inside = rn < nr - 2.5 * nw && own[i] > 0.5 * r0;
                keep[i] = keep[i] && !(near || inside);
            }
        }
        let sel = |v: Vec<f64>| {
            v.into_iter()
                .zip(&keep)
                .filter(|(_, &k)| k)
                .map(|(a, _)| a)
                .collect::<Vec<_>>()
        };
        x = sel(x);
        y = sel(y);
        z = sel(z);
    }
    if z.len() < 15 {
        return Err("パッチが小さい".into());
    }
    let xr: Vec<f64> = x.iter().map(|v| v - cx).collect();
    let yr: Vec<f64> = y.iter().map(|v| v - cy).collect();
    let base = percentile(&z, 20.0);
    let lim = w0.max(px);
    let rim: Vec<f64> = (0..z.len())
        .filter(|&i| (xr[i].hypot(yr[i]) - r0).abs() <= lim)
        .map(|i| z[i])
        .collect();
    let h0 = (if rim.is_empty() {
        0.0
    } else {
        percentile(&rim, 75.0) - base
    })
    .max(3.0 * sigma)
    .max(1e-3);
    let dr = (1.5 * px).max(0.3 * r0);
    let r_lo = (0.4 * p.d_min_nm / 2.0).max(r0 - dr);
    let r_hi = (1.3 * p.d_max_nm / 2.0).min(r0 + dr).max(r_lo * 1.1);
    let r0c = r0.max(r_lo * 1.01).min(r_hi * 0.99);
    let (w_lo, w_hi) = (0.3 * px, (1.5 * px).max(0.4 * r0c));
    let w0c = w0.max(w_lo * 1.01).min(w_hi * 0.99);
    let dc = 0.5 * r0c + px;
    let inf = f64::INFINITY;
    let p0 = [base, 0.0, 0.0, h0, 0.0, 0.0, r0c, w0c, 0.0, 0.0, 0.0];
    let lo = vec![
        -inf, -inf, -inf, 0.0, -dc, -dc, r_lo, w_lo, -MOD_MAX, -MOD_MAX, KAPPA_LO,
    ];
    let hi = vec![
        inf,
        inf,
        inf,
        50f64.max(20.0 * h0),
        dc,
        dc,
        r_hi,
        w_hi,
        MOD_MAX,
        MOD_MAX,
        KAPPA_HI,
    ];
    let fs = (2.0 * sigma).max(1e-3);
    let fun = |q: &[f64]| -> Vec<f64> {
        torus(q, &xr, &yr)
            .iter()
            .zip(&z)
            .map(|(m, d)| m - d)
            .collect()
    };
    let jac = |q: &[f64]| torus_jac(q, &xr, &yr);
    let qv: Vec<f64> = if exact {
        let opts = LsqOptions {
            lb: lo,
            ub: hi,
            loss: Loss::SoftL1,
            f_scale: fs,
            x_scale: XScale::Jac,
            max_nfev: Some(100),
            ftol: 1e-6,
            xtol: 1e-6,
            ..Default::default()
        };
        match least_squares(fun, jac, &p0, &opts) {
            Ok(r) => r.x,
            Err(e) => return Err(format!("当てはめ失敗: {e}")),
        }
    } else {
        let r = robust_lm(fun, jac, &p0, &lo, &hi, fs, 25, 1e-3);
        if r.status < 0 {
            return Err("当てはめが収束しない".into());
        }
        r.x
    };
    let mut q = [0.0; 11];
    q.copy_from_slice(&qv);
    let model = torus(&q, &xr, &yr);
    let lim = q[6] + (2.0 * q[7]).max(px);
    let core: Vec<bool> = (0..xr.len())
        .map(|i| (xr[i] - q[4]).hypot(yr[i] - q[5]) <= lim)
        .collect();
    let n = core.iter().filter(|&&c| c).count();
    if n < 8 {
        return Err("芯の画素が足りない".into());
    }
    let mut ssr = 0.0;
    let mut zsum = 0.0;
    for i in 0..z.len() {
        if core[i] {
            let r = model[i] - z[i];
            ssr += r * r;
            zsum += z[i];
        }
    }
    let zm = zsum / n as f64;
    let sst: f64 = (0..z.len())
        .filter(|&i| core[i])
        .map(|i| (z[i] - zm).powi(2))
        .sum();
    // standard error of R: cov = s²·(JᵀJ)⁺
    let j = torus_jac(&q, &xr, &yr);
    let jtj = j.transpose() * &j;
    let mut a = vec![0.0; 121];
    for r in 0..11 {
        for c in 0..11 {
            a[r * 11 + c] = jtj[(r, c)];
        }
    }
    let cov66 = pinv(&a, 11)[6 * 11 + 6] * ssr / (n as f64 - 11.0).max(1.0);
    let r_err = cov66.max(0.0).sqrt();
    q[4] += cx;
    q[5] += cy;
    q[0] -= q[1] * cx + q[2] * cy;
    Ok(Fit {
        p: q,
        r_err,
        ssr,
        sst,
        n,
        x,
        y,
        z,
        core,
    })
}

/// `_fit_blob(f, sigma)`: SSR (core pixels) of a solid Gaussian particle fitted to the same patch.
pub fn fit_blob(f: &Fit, sigma: f64) -> f64 {
    let (bx, by, h, cx, cy, r, w) = (f.p[1], f.p[2], f.p[3], f.p[4], f.p[5], f.p[6], f.p[7]);
    let xr: Vec<f64> = f.x.iter().map(|v| v - cx).collect();
    let yr: Vec<f64> = f.y.iter().map(|v| v - cy).collect();
    let s0 = (r * 0.7 + w).max(w);
    let inf = f64::INFINITY;
    let lo = [
        -inf,
        -inf,
        -inf,
        0.0,
        -r - w,
        -r - w,
        0.3 * w,
        -MOD_MAX,
        -MOD_MAX,
    ];
    let hi = [
        inf,
        inf,
        inf,
        inf,
        r + w,
        r + w,
        3.0 * (r + w),
        MOD_MAX,
        MOD_MAX,
    ];
    let mut p0 = [
        percentile(&f.z, 20.0),
        bx,
        by,
        h.max(1e-3),
        0.0,
        0.0,
        s0,
        0.0,
        0.0,
    ];
    for i in 0..9 {
        p0[i] = p0[i].max(lo[i] + 1e-9).min(hi[i] - 1e-9);
    }
    let z = &f.z;
    let res = robust_lm(
        |q: &[f64]| {
            blob(q, &xr, &yr)
                .iter()
                .zip(z)
                .map(|(m, d)| m - d)
                .collect()
        },
        |q: &[f64]| blob_jac(q, &xr, &yr),
        &p0,
        &lo,
        &hi,
        (2.0 * sigma).max(1e-3),
        30,
        1e-4,
    );
    let m = blob(&res.x, &xr, &yr);
    (0..z.len())
        .filter(|&i| f.core[i])
        .map(|i| (m[i] - z[i]).powi(2))
        .sum()
}

/// `_fit_ellipse(f, sigma)` → (axis ratio, major-axis angle in degrees).
pub fn fit_ellipse(f: &Fit, sigma: f64) -> (f64, f64) {
    let (b0, bx, by, h, cx, cy, r, w, ma, mb) = (
        f.p[0], f.p[1], f.p[2], f.p[3], f.p[4], f.p[5], f.p[6], f.p[7], f.p[8], f.p[9],
    );
    let xr: Vec<f64> = f.x.iter().map(|v| v - cx).collect();
    let yr: Vec<f64> = f.y.iter().map(|v| v - cy).collect();
    let b0r = b0 + bx * cx + by * cy;
    let th0 = std::f64::consts::PI / 8.0;
    let pi = std::f64::consts::PI;
    let inf = f64::INFINITY;
    let lo = vec![
        -inf,
        -inf,
        -inf,
        0.0,
        -r / 2.0,
        -r / 2.0,
        0.5 * r,
        0.5 * w,
        -0.5,
        -pi,
        -MOD_MAX,
        -MOD_MAX,
    ];
    let hi = vec![
        inf,
        inf,
        inf,
        inf,
        r / 2.0,
        r / 2.0,
        1.5 * r,
        2.0 * w,
        0.5,
        pi,
        MOD_MAX,
        MOD_MAX,
    ];
    let mut p0 = [b0r, bx, by, h, 0.0, 0.0, r, w, 0.05, th0, ma, mb];
    for i in 0..12 {
        p0[i] = p0[i].max(lo[i] + 1e-9).min(hi[i] - 1e-9);
    }
    let z = &f.z;
    let opts = LsqOptions {
        lb: lo,
        ub: hi,
        loss: Loss::SoftL1,
        f_scale: (2.0 * sigma).max(1e-3),
        x_scale: XScale::Jac,
        max_nfev: Some(60),
        ftol: 1e-4,
        xtol: 1e-4,
        ..Default::default()
    };
    let res = least_squares(
        |q: &[f64]| {
            ellipse(q, &xr, &yr)
                .iter()
                .zip(z)
                .map(|(m, d)| m - d)
                .collect()
        },
        |q: &[f64]| ellipse_jac(q, &xr, &yr),
        &p0,
        &opts,
    );
    let Ok(best) = res else {
        return (1.0, 0.0);
    };
    let (eps, th) = (best.x[8], best.x[9]);
    let ratio = (-2.0 * eps.abs()).exp();
    let ang = if eps >= 0.0 { th } else { th + pi / 2.0 }.to_degrees();
    let ang = (ang + 90.0).rem_euclid(180.0) - 90.0;
    (ratio, ang)
}

/// `_completeness(f, ridge_bin, sx, sy, n_sec)`: fraction of angular sectors with rim support (a ridge pixel
/// on the circle R ± max(w, 0.75 px), and a mean height on R ± max(w/2, 0.71 px) above h·max(m(φ), 0.4)/2).
pub fn completeness(f: &Fit, ridge_bin: &Mask, sx: f64, sy: f64, n_sec: usize) -> f64 {
    let (b0, bx, by, h, cx, cy, r, w, ma, mb) = (
        f.p[0], f.p[1], f.p[2], f.p[3], f.p[4], f.p[5], f.p[6], f.p[7], f.p[8], f.p[9],
    );
    let px = (sx * sy).sqrt();
    let tol = w.max(0.75 * px);
    let tol2 = (0.5 * w).max(0.71 * px);
    let (rows, cols) = (ridge_bin.h as i64, ridge_bin.w as i64);
    let tau = 2.0 * std::f64::consts::PI;
    let width = tau / n_sec as f64;
    let sub = linspace(0.0, width, 5, false);
    let rads = linspace(r - tol, r + tol, 5, true);
    let mut has_ridge = vec![false; n_sec];
    let mut in_image = vec![false; n_sec];
    for s in 0..n_sec {
        for &o in &sub {
            let a = s as f64 * width + o;
            for &rr in &rads {
                let ci = rint((cx + rr * a.cos()) / sx) as i64;
                let ri = rint((cy + rr * a.sin()) / sy) as i64;
                if ci >= 0 && ci < cols && ri >= 0 && ri < rows {
                    in_image[s] = true;
                    if ridge_bin.get(ci as usize, ri as usize) {
                        has_ridge[s] = true;
                    }
                }
            }
        }
    }
    let mut cnt = vec![0usize; n_sec];
    let mut sm = vec![0.0; n_sec];
    for i in 0..f.x.len() {
        let rr = (f.x[i] - cx).hypot(f.y[i] - cy);
        if (rr - r).abs() <= tol2 {
            let ang = (f.y[i] - cy).atan2(f.x[i] - cx).rem_euclid(tau);
            let sec = ((ang / width) as usize).min(n_sec - 1);
            cnt[sec] += 1;
            sm[sec] += f.z[i] - (b0 + bx * f.x[i] + by * f.y[i]);
        }
    }
    let mut ok = 0;
    let mut total = 0;
    for s in 0..n_sec {
        let mean = if cnt[s] > 0 {
            sm[s] / cnt[s] as f64
        } else {
            f64::NEG_INFINITY
        };
        let phi = (s as f64 + 0.5) * width;
        let hm = h * (1.0 + ma * phi.cos() + mb * phi.sin()).max(0.4);
        if in_image[s] {
            total += 1;
            if has_ridge[s] && mean >= hm / 2.0 {
                ok += 1;
            }
        }
    }
    if total > 0 {
        ok as f64 / total as f64
    } else {
        0.0
    }
}

/// `_inner_ridge(cx, cy, r_in, ridge_bin, sx, sy)`: fraction of the pixels inside the circle that are ridge.
pub fn inner_ridge(cx: f64, cy: f64, r_in: f64, ridge_bin: &Mask, sx: f64, sy: f64) -> f64 {
    if r_in <= 0.0 {
        return 0.0;
    }
    let (rows, cols) = (ridge_bin.h as i64, ridge_bin.w as i64);
    let c0 = 0i64.max(((cx - r_in) / sx) as i64);
    let c1 = cols.min(((cx + r_in) / sx) as i64 + 2);
    let r0 = 0i64.max(((cy - r_in) / sy) as i64);
    let r1 = rows.min(((cy + r_in) / sy) as i64 + 2);
    if c1 <= c0 || r1 <= r0 {
        return 0.0;
    }
    let (mut n, mut hit) = (0usize, 0usize);
    for yy in r0..r1 {
        for xx in c0..c1 {
            if (xx as f64 * sx - cx).powi(2) + (yy as f64 * sy - cy).powi(2) < r_in * r_in {
                n += 1;
                hit += ridge_bin.get(xx as usize, yy as usize) as usize;
            }
        }
    }
    if n < 1 {
        0.0
    } else {
        hit as f64 / n as f64
    }
}

/// `_data_dip(f, px)` → (mean of the rim − mean of the centre, number of centre pixels), plane removed.
pub fn data_dip(f: &Fit, px: f64) -> (f64, usize) {
    let (b0, bx, by, cx, cy, r, w) = (f.p[0], f.p[1], f.p[2], f.p[4], f.p[5], f.p[6], f.p[7]);
    let (mut rs, mut rn, mut cs, mut cn) = (0.0, 0usize, 0.0, 0usize);
    let rim_tol = (0.5 * w).max(0.5 * px);
    let cen_r = (0.35 * r).max(0.75 * px);
    for i in 0..f.x.len() {
        let rr = (f.x[i] - cx).hypot(f.y[i] - cy);
        let zz = f.z[i] - (b0 + bx * f.x[i] + by * f.y[i]);
        if (rr - r).abs() <= rim_tol {
            rs += zz;
            rn += 1;
        }
        if rr <= cen_r {
            cs += zz;
            cn += 1;
        }
    }
    if rn == 0 || cn == 0 {
        return (0.0, 0);
    }
    (rs / rn as f64 - cs / cn as f64, cn)
}
