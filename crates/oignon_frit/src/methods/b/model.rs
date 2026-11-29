//! The models fitted by method B and their Jacobians (`b.py _mod`, `_torus`, `_torus_jac`, `_blob`, `_blob_jac`,
//! `_ellipse`, `_ellipse_jac`). Coordinates are relative to the candidate centre (nm).
//!
//! All have the form "plane + h·m(φ)·G": `m(φ) = 1 + a·cosφ + b·sinφ` is the first-order angular modulation of the
//! rim height (crescent-shaped rings).

use nalgebra::DMatrix;

/// `_mod(dx, dy, a, b)` → (m, cosφ, sinφ, ∂m/∂cx, ∂m/∂cy).
#[inline]
fn modul(dx: f64, dy: f64, a: f64, b: f64) -> (f64, f64, f64, f64, f64) {
    let rho2 = (dx * dx + dy * dy).max(1e-18);
    let rho = rho2.sqrt();
    let (c, s) = (dx / rho, dy / rho);
    let m = 1.0 + a * c + b * s;
    let dm = -a * s + b * c;
    (m, c, s, dm * dy / rho2, -dm * dx / rho2)
}

/// Range of the hole-floor step κ (in units of h).
pub const KAPPA_LO: f64 = -1.0;
pub const KAPPA_HI: f64 = 0.3;

#[inline]
fn sigm(t: f64) -> f64 {
    1.0 / (1.0 + (t / 0.6).clamp(-50.0, 50.0).exp())
}

/// `_torus`: p = [b0, bx, by, h, cx, cy, R, w, a, b, κ];
/// `z = b0 + bx·x + by·y + h·(m(φ)·exp(−(ρ−R)²/2w²) + κ·S(ρ))`, `S = 1/(1 + exp((ρ−R)/0.6w))`.
pub fn torus(p: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
    let (b0, bx, by, h, cx, cy, r, w, ma, mb, kap) = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
    );
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let (dx, dy) = (xi - cx, yi - cy);
            let rho = (dx * dx + dy * dy).sqrt();
            let t = (rho - r) / w;
            let g = (-0.5 * t * t).exp();
            let sg = sigm(t);
            let m = modul(dx, dy, ma, mb).0;
            b0 + bx * xi + by * yi + h * (m * g + kap * sg)
        })
        .collect()
}

pub fn torus_jac(p: &[f64], x: &[f64], y: &[f64]) -> DMatrix<f64> {
    let (h, cx, cy, r, w, ma, mb, kap) = (p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]);
    let n = x.len();
    let mut j = DMatrix::<f64>::zeros(n, 11);
    for i in 0..n {
        let (dx, dy) = (x[i] - cx, y[i] - cy);
        let rho = (dx * dx + dy * dy).sqrt();
        let rs = rho.max(1e-9);
        let t = (rho - r) / w;
        let g = (-0.5 * t * t).exp();
        let sg = sigm(t);
        let ds = -sg * (1.0 - sg) / (0.6 * w);
        let (m, c, s, dmx, dmy) = modul(dx, dy, ma, mb);
        let hg = h * g;
        let hmg = hg * m;
        j[(i, 0)] = 1.0;
        j[(i, 1)] = x[i];
        j[(i, 2)] = y[i];
        j[(i, 3)] = m * g + kap * sg;
        j[(i, 4)] = hmg * t / w * dx / rs + hg * dmx - h * kap * ds * dx / rs;
        j[(i, 5)] = hmg * t / w * dy / rs + hg * dmy - h * kap * ds * dy / rs;
        j[(i, 6)] = hmg * t / w - h * kap * ds;
        j[(i, 7)] = hmg * t * t / w - h * kap * ds * t;
        j[(i, 8)] = hg * c;
        j[(i, 9)] = hg * s;
        j[(i, 10)] = h * sg;
    }
    j
}

/// `_blob`: solid Gaussian particle, p = [b0, bx, by, h, cx, cy, s, a, b].
pub fn blob(p: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
    let (b0, bx, by, h, cx, cy, sg, ma, mb) =
        (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let (dx, dy) = (xi - cx, yi - cy);
            let m = modul(dx, dy, ma, mb).0;
            b0 + bx * xi + by * yi + h * m * (-0.5 * (dx * dx + dy * dy) / (sg * sg)).exp()
        })
        .collect()
}

pub fn blob_jac(p: &[f64], x: &[f64], y: &[f64]) -> DMatrix<f64> {
    let (h, cx, cy, sg, ma, mb) = (p[3], p[4], p[5], p[6], p[7], p[8]);
    let n = x.len();
    let mut j = DMatrix::<f64>::zeros(n, 9);
    for i in 0..n {
        let (dx, dy) = (x[i] - cx, y[i] - cy);
        let g = (-0.5 * (dx * dx + dy * dy) / (sg * sg)).exp();
        let (m, c, s, dmx, dmy) = modul(dx, dy, ma, mb);
        let hg = h * g;
        let hmg = hg * m;
        j[(i, 0)] = 1.0;
        j[(i, 1)] = x[i];
        j[(i, 2)] = y[i];
        j[(i, 3)] = m * g;
        j[(i, 4)] = hmg * dx / (sg * sg) + hg * dmx;
        j[(i, 5)] = hmg * dy / (sg * sg) + hg * dmy;
        j[(i, 6)] = hmg * (dx * dx + dy * dy) / sg.powi(3);
        j[(i, 7)] = hg * c;
        j[(i, 8)] = hg * s;
    }
    j
}

/// `_ell_core` for one point → (dx, dy, u, v, rn, t, g).
#[inline]
#[allow(clippy::too_many_arguments)]
fn ell_core(
    xi: f64,
    yi: f64,
    cx: f64,
    cy: f64,
    c: f64,
    s: f64,
    rx: f64,
    ry: f64,
    r: f64,
    w: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let (dx, dy) = (xi - cx, yi - cy);
    let (u, v) = (c * dx + s * dy, -s * dx + c * dy);
    let rn = ((u / rx).powi(2) + (v / ry).powi(2)).sqrt().max(1e-9);
    let t = (rn - 1.0) * r / w;
    let g = (-0.5 * t * t).exp();
    (dx, dy, u, v, rn, t, g)
}

/// `_ellipse`: elliptic torus, p = [b0, bx, by, h, cx, cy, R, w, ε, θ, a, b] (Rx = R·e^ε, Ry = R·e^−ε).
pub fn ellipse(p: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
    let (b0, bx, by, h, cx, cy, r, w, eps, th) =
        (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]);
    let (c, s) = (th.cos(), th.sin());
    let (rx, ry) = (r * eps.exp(), r * (-eps).exp());
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let (dx, dy, _, _, _, _, g) = ell_core(xi, yi, cx, cy, c, s, rx, ry, r, w);
            let m = modul(dx, dy, p[10], p[11]).0;
            b0 + bx * xi + by * yi + h * m * g
        })
        .collect()
}

pub fn ellipse_jac(p: &[f64], x: &[f64], y: &[f64]) -> DMatrix<f64> {
    let (h, cx, cy, r, w, eps, th, ma, mb) =
        (p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]);
    let (c, s) = (th.cos(), th.sin());
    let (rx, ry) = (r * eps.exp(), r * (-eps).exp());
    let n = x.len();
    let mut j = DMatrix::<f64>::zeros(n, 12);
    for i in 0..n {
        let (dx, dy, u, v, rn, t, g) = ell_core(x[i], y[i], cx, cy, c, s, rx, ry, r, w);
        let (m, mc, ms, dmx, dmy) = modul(dx, dy, ma, mb);
        let hg = h * g;
        let dm_dt = -h * m * g * t;
        let k = dm_dt * r / w;
        let (drn_du, drn_dv) = (u / (rx * rx * rn), v / (ry * ry * rn));
        j[(i, 0)] = 1.0;
        j[(i, 1)] = x[i];
        j[(i, 2)] = y[i];
        j[(i, 3)] = m * g;
        j[(i, 4)] = k * (drn_du * -c + drn_dv * s) + hg * dmx;
        j[(i, 5)] = k * (drn_du * -s + drn_dv * -c) + hg * dmy;
        j[(i, 6)] = dm_dt * (-1.0 / w);
        j[(i, 7)] = dm_dt * (-t / w);
        j[(i, 8)] = k * (-(u * u) / (rx * rx * rn) + (v * v) / (ry * ry * rn));
        j[(i, 9)] = k * (drn_du * v + drn_dv * -u);
        j[(i, 10)] = hg * mc;
        j[(i, 11)] = hg * ms;
    }
    j
}
