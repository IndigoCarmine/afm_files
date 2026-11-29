//! Nonlinear least squares.
//!
//! * [`least_squares`]: a port of `scipy.optimize.least_squares(method="trf", tr_solver="exact")` (scipy 1.18):
//!   the Trust Region Reflective algorithm with optional bounds, robust losses (`linear`, `soft_l1`) with
//!   `f_scale`, `x_scale` (`"jac"` or fixed), `max_nfev`, `ftol` / `xtol` / `gtol`. It follows scipy's code step
//!   by step (Coleman–Li scaling, reflected / gradient steps, `make_strictly_feasible`, the exact trust-region
//!   subproblem through an SVD), so results agree with scipy up to rounding.
//! * [`robust_lm`]: the small bounded soft_l1 Levenberg–Marquardt (IRLS) of afmdb (`ringmethods/b.py
//!   _robust_lm`), a cheap fit for screening thousands of candidates.
//!
//! Both take the residual as a closure `fun(&x) -> Vec<f64>` (length `m`) and the Jacobian as a closure
//! `jac(&x) -> DMatrix<f64>` (`m × n`, `J[(i, k)] = ∂r_i/∂x_k`).
//!
//! ```
//! use oignon_frit::optim::{least_squares, LsqOptions, Loss, XScale};
//! use nalgebra::DMatrix;
//! // fit y = a·exp(b·t) with 0 ≤ a ≤ 10, -1 ≤ b ≤ 0
//! let t: Vec<f64> = (0..20).map(|i| i as f64 * 0.25).collect();
//! let y: Vec<f64> = t.iter().map(|t| 3.0 * (-0.4 * t).exp()).collect();
//! let fun = |p: &[f64]| t.iter().zip(&y).map(|(t, y)| p[0] * (p[1] * t).exp() - y).collect::<Vec<_>>();
//! let jac = |p: &[f64]| DMatrix::from_fn(t.len(), 2, |i, k| {
//!     let e = (p[1] * t[i]).exp();
//!     if k == 0 { e } else { p[0] * t[i] * e }
//! });
//! let opts = LsqOptions { lb: vec![0.0, -1.0], ub: vec![10.0, 0.0], loss: Loss::SoftL1, f_scale: 0.1,
//!                         x_scale: XScale::Jac, ..Default::default() };
//! let res = least_squares(fun, jac, &[1.0, -0.1], &opts).unwrap();
//! assert!((res.x[0] - 3.0).abs() < 1e-6 && (res.x[1] + 0.4).abs() < 1e-6);
//! ```

#![allow(clippy::needless_range_loop)]

use nalgebra::{DMatrix, DVector};
use std::fmt;

const EPS: f64 = f64::EPSILON;

/// Loss `ρ(z)` applied to `z = (f / f_scale)²` (scipy's names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// `ρ(z) = z` (ordinary least squares)
    Linear,
    /// `ρ(z) = 2(√(1 + z) − 1)`
    SoftL1,
}

/// Variable scaling (`x_scale` of scipy).
#[derive(Clone, Debug, PartialEq)]
pub enum XScale {
    /// `x_scale="jac"`: inverse norms of the Jacobian columns, updated as they grow.
    Jac,
    /// Fixed scales, one per variable; an empty vector means 1 for every variable (scipy's default).
    Fixed(Vec<f64>),
}

/// Settings of [`least_squares`]. Defaults are scipy's (`ftol = xtol = gtol = 1e-8`, `max_nfev = 100·n`).
#[derive(Clone, Debug)]
pub struct LsqOptions {
    /// Lower bounds (`-inf` for none); empty = unbounded.
    pub lb: Vec<f64>,
    /// Upper bounds (`+inf` for none); empty = unbounded.
    pub ub: Vec<f64>,
    pub loss: Loss,
    pub f_scale: f64,
    pub x_scale: XScale,
    /// Maximum number of residual evaluations (`None` = `100·n`).
    pub max_nfev: Option<usize>,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
}

impl Default for LsqOptions {
    fn default() -> Self {
        Self {
            lb: vec![],
            ub: vec![],
            loss: Loss::Linear,
            f_scale: 1.0,
            x_scale: XScale::Fixed(vec![]),
            max_nfev: None,
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
        }
    }
}

/// Result of [`least_squares`] (fields of scipy's `OptimizeResult`).
#[derive(Clone, Debug)]
pub struct LsqResult {
    pub x: Vec<f64>,
    /// `0.5 Σ ρ(f²)` at the solution
    pub cost: f64,
    /// residuals at the solution
    pub fun: Vec<f64>,
    /// gradient of the cost (with the loss applied)
    pub grad: Vec<f64>,
    /// first-order optimality (∞-norm of the scaled gradient)
    pub optimality: f64,
    /// −1 / 0 / +1 per variable: at the lower bound, free, at the upper bound
    pub active_mask: Vec<i8>,
    pub nfev: usize,
    pub njev: usize,
    /// 0 = `max_nfev` reached, 1 = gtol, 2 = ftol, 3 = xtol, 4 = ftol and xtol
    pub status: i32,
}

impl LsqResult {
    pub fn success(&self) -> bool {
        self.status > 0
    }
}

/// Errors that scipy raises as `ValueError` / `LinAlgError` (same messages).
#[derive(Clone, Debug, PartialEq)]
pub enum LsqError {
    BoundsOrder,
    OutsideBounds,
    NonFiniteInitial,
    BadShape,
    BadXScale,
    SvdNoConvergence,
}

impl fmt::Display for LsqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LsqError::BoundsOrder => {
                "Each lower bound must be strictly less than each upper bound."
            }
            LsqError::OutsideBounds => "Initial guess is outside of provided bounds",
            LsqError::NonFiniteInitial => "Residuals are not finite in the initial point.",
            LsqError::BadShape => "Inconsistent shapes between bounds and `x0`.",
            LsqError::BadXScale => "`x_scale` must be 'jac' or array_like with positive numbers.",
            LsqError::SvdNoConvergence => "SVD did not converge",
        })
    }
}

impl std::error::Error for LsqError {}

// --------------------------------------------------------------------------------------------- //
// small vector helpers
// --------------------------------------------------------------------------------------------- //
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter()
        .fold(0.0, |m, a| if a.abs() > m { a.abs() } else { m })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `nextafter(a, toward)`
fn nextafter(a: f64, toward: f64) -> f64 {
    if a.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if a == toward {
        return toward;
    }
    if a == 0.0 {
        let tiny = f64::from_bits(1);
        return if toward > 0.0 { tiny } else { -tiny };
    }
    let bits = a.to_bits();
    let up = (toward > a) == (a > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}

// --------------------------------------------------------------------------------------------- //
// loss
// --------------------------------------------------------------------------------------------- //
struct LossFn {
    loss: Loss,
    c: f64,
}

impl LossFn {
    /// `0.5 Σ ρ` (scipy's `cost_only=True` path).
    fn cost(&self, f: &[f64]) -> f64 {
        match self.loss {
            Loss::Linear => 0.5 * dot(f, f),
            Loss::SoftL1 => {
                let s: f64 = f
                    .iter()
                    .map(|v| {
                        let z = (v / self.c) * (v / self.c);
                        2.0 * ((1.0 + z).sqrt() - 1.0)
                    })
                    .sum();
                0.5 * self.c * self.c * s
            }
        }
    }

    /// `(ρ0, ρ1, ρ2)` scaled as scipy's `loss_function(f)`.
    fn rho(&self, f: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let c2 = self.c * self.c;
        let m = f.len();
        let (mut r0, mut r1, mut r2) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for i in 0..m {
            let z = (f[i] / self.c) * (f[i] / self.c);
            let t = 1.0 + z;
            r0[i] = 2.0 * (t.sqrt() - 1.0) * c2;
            r1[i] = 1.0 / t.sqrt();
            r2[i] = -0.5 * t.powf(-1.5) / c2;
        }
        (r0, r1, r2)
    }
}

/// `scale_for_robust_loss_function`: rescale `J` (rows) and `f` in place.
fn scale_for_robust(j: &mut DMatrix<f64>, f: &mut [f64], r1: &[f64], r2: &[f64]) {
    let (m, n) = j.shape();
    for i in 0..m {
        let mut js = r1[i] + 2.0 * r2[i] * f[i] * f[i];
        if js < EPS {
            js = EPS;
        }
        let js = js.sqrt();
        f[i] *= r1[i] / js;
        for k in 0..n {
            j[(i, k)] *= js;
        }
    }
}

/// Apply the loss to fresh residuals: returns (cost, scaled J, scaled f).
fn apply_loss(
    lf: &Option<LossFn>,
    mut j: DMatrix<f64>,
    f: &[f64],
) -> (f64, DMatrix<f64>, Vec<f64>) {
    let mut fs = f.to_vec();
    match lf {
        None => (0.5 * dot(f, f), j, fs),
        Some(l) => {
            let (r0, r1, r2) = l.rho(f);
            let cost = 0.5 * r0.iter().sum::<f64>();
            scale_for_robust(&mut j, &mut fs, &r1, &r2);
            (cost, j, fs)
        }
    }
}

fn compute_grad(j: &DMatrix<f64>, f: &[f64]) -> Vec<f64> {
    let (m, n) = j.shape();
    (0..n)
        .map(|k| (0..m).map(|i| j[(i, k)] * f[i]).sum())
        .collect()
}

/// `compute_jac_scale` → (scale, scale_inv).
fn compute_jac_scale(j: &DMatrix<f64>, old: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let (m, n) = j.shape();
    let mut inv: Vec<f64> = (0..n)
        .map(|k| (0..m).map(|i| j[(i, k)] * j[(i, k)]).sum::<f64>().sqrt())
        .collect();
    match old {
        None => {
            for v in inv.iter_mut() {
                if *v == 0.0 {
                    *v = 1.0;
                }
            }
        }
        Some(o) => {
            for (v, &ov) in inv.iter_mut().zip(o) {
                *v = v.max(ov);
            }
        }
    }
    (inv.iter().map(|v| 1.0 / v).collect(), inv)
}

// --------------------------------------------------------------------------------------------- //
// bounds helpers (scipy/_lsq/common.py)
// --------------------------------------------------------------------------------------------- //
fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter().zip(lb).zip(ub).all(|((x, l), u)| x >= l && x <= u)
}

/// `step_size_to_bound` → (min step, hits per variable: sign of s where the step is minimal).
fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i32>) {
    let n = x.len();
    let mut steps = vec![f64::INFINITY; n];
    for i in 0..n {
        if s[i] != 0.0 {
            steps[i] = ((lb[i] - x[i]) / s[i]).max((ub[i] - x[i]) / s[i]);
        }
    }
    let min_step = steps.iter().cloned().fold(f64::INFINITY, f64::min);
    let hits = (0..n)
        .map(|i| {
            if steps[i] == min_step {
                if s[i] > 0.0 {
                    1
                } else if s[i] < 0.0 {
                    -1
                } else {
                    0
                }
            } else {
                0
            }
        })
        .collect();
    (min_step, hits)
}

fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i8> {
    let n = x.len();
    let mut active = vec![0i8; n];
    if rtol == 0.0 {
        for i in 0..n {
            if x[i] <= lb[i] {
                active[i] = -1;
            }
            if x[i] >= ub[i] {
                active[i] = 1;
            }
        }
        return active;
    }
    for i in 0..n {
        let ld = x[i] - lb[i];
        let ud = ub[i] - x[i];
        let lt = rtol * 1f64.max(lb[i].abs());
        let ut = rtol * 1f64.max(ub[i].abs());
        if lb[i].is_finite() && ld <= ud.min(lt) {
            active[i] = -1;
        }
        if ub[i].is_finite() && ud <= ld.min(ut) {
            active[i] = 1;
        }
    }
    active
}

fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let mut xn = x.to_vec();
    let active = find_active_constraints(x, lb, ub, rstep);
    for i in 0..x.len() {
        if active[i] == -1 {
            xn[i] = if rstep == 0.0 {
                nextafter(lb[i], ub[i])
            } else {
                lb[i] + rstep * 1f64.max(lb[i].abs())
            };
        } else if active[i] == 1 {
            xn[i] = if rstep == 0.0 {
                nextafter(ub[i], lb[i])
            } else {
                ub[i] - rstep * 1f64.max(ub[i].abs())
            };
        }
        if xn[i] < lb[i] || xn[i] > ub[i] {
            xn[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
    xn
}

/// `CL_scaling_vector` → (v, dv).
fn cl_scaling_vector(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut v = vec![1.0; n];
    let mut dv = vec![0.0; n];
    for i in 0..n {
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
    (v, dv)
}

fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> (f64, f64) {
    let a = dot(s, s);
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    // scipy raises when a == 0 or c > 0; those cases do not arise from select_step
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    if t1 < t2 {
        (t1, t2)
    } else {
        (t2, t1)
    }
}

/// `J·s` for a column-scaled view `J_h = J·diag(d)` (passed as the scaled matrix).
fn matvec(j: &DMatrix<f64>, s: &[f64]) -> Vec<f64> {
    let (m, n) = j.shape();
    let mut out = vec![0.0; m];
    for k in 0..n {
        let sk = s[k];
        if sk != 0.0 {
            let col = j.column(k);
            for i in 0..m {
                out[i] += col[i] * sk;
            }
        }
    }
    out
}

fn build_quadratic_1d(
    j: &DMatrix<f64>,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
    s0: Option<&[f64]>,
) -> (f64, f64, f64) {
    let v = matvec(j, s);
    let mut a = dot(&v, &v);
    if let Some(dg) = diag {
        a += (0..s.len()).map(|i| s[i] * dg[i] * s[i]).sum::<f64>();
    }
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0) = s0 {
        let u = matvec(j, s0);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        if let Some(dg) = diag {
            b += (0..s.len()).map(|i| s0[i] * dg[i] * s[i]).sum::<f64>();
            c += 0.5 * (0..s.len()).map(|i| s0[i] * dg[i] * s0[i]).sum::<f64>();
        }
    }
    (a, b, c)
}

fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = vec![lb, ub];
    if a != 0.0 {
        let ext = -0.5 * b / a;
        if lb < ext && ext < ub {
            t.push(ext);
        }
    }
    // np.argmin: the first minimum; a NaN wins (the first NaN)
    let ys: Vec<f64> = t.iter().map(|&ti| ti * (a * ti + b) + c).collect();
    let mut best = 0;
    for i in 1..ys.len() {
        if ys[best].is_nan() {
            break;
        }
        if ys[i].is_nan() || ys[i] < ys[best] {
            best = i;
        }
    }
    (t[best], ys[best])
}

fn evaluate_quadratic(j: &DMatrix<f64>, g: &[f64], s: &[f64], diag: Option<&[f64]>) -> f64 {
    let js = matvec(j, s);
    let mut q = dot(&js, &js);
    if let Some(dg) = diag {
        q += (0..s.len()).map(|i| s[i] * dg[i] * s[i]).sum::<f64>();
    }
    0.5 * q + dot(s, g)
}

fn update_tr_radius(
    delta: f64,
    ared: f64,
    pred: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if pred > 0.0 {
        ared / pred
    } else if pred == 0.0 && ared == 0.0 {
        1.0
    } else {
        0.0
    };
    let mut d = delta;
    if ratio < 0.25 {
        d = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        d *= 2.0;
    }
    (d, ratio)
}

fn check_termination(
    df: f64,
    f: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<i32> {
    let ftol_ok = df < ftol * f && ratio > 0.25;
    let xtol_ok = dx_norm < xtol * (xtol + x_norm);
    match (ftol_ok, xtol_ok) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        _ => None,
    }
}

/// The SVD pieces the exact trust-region solver needs: `uf = Uᵀ f`, `s` (descending), `V`.
struct Svd {
    uf: Vec<f64>,
    s: Vec<f64>,
    v: DMatrix<f64>,
}

fn svd_of(a: DMatrix<f64>, f: &[f64]) -> Result<Svd, LsqError> {
    if a.iter().any(|v| !v.is_finite()) || f.iter().any(|v| !v.is_finite()) {
        return Err(LsqError::SvdNoConvergence);
    }
    let svd =
        nalgebra::linalg::SVD::try_new(a, true, true, EPS, 0).ok_or(LsqError::SvdNoConvergence)?;
    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();
    let k = svd.singular_values.len();
    let fv = DVector::from_column_slice(f);
    let uf = u.transpose() * fv;
    Ok(Svd {
        uf: uf.iter().cloned().collect(),
        s: svd.singular_values.iter().cloned().collect(),
        v: vt.transpose().columns(0, k).into_owned(),
    })
}

/// `solve_lsq_trust_region` → (p, alpha).
fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    sv: &Svd,
    delta: f64,
    initial_alpha: f64,
) -> (Vec<f64>, f64) {
    let s = &sv.s;
    let uf = &sv.uf;
    let k = s.len();
    let suf: Vec<f64> = (0..k).map(|i| s[i] * uf[i]).collect();
    let vdot = |w: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; sv.v.nrows()];
        for j in 0..k {
            for i in 0..sv.v.nrows() {
                out[i] += sv.v[(i, j)] * w[j];
            }
        }
        out
    };
    let phi_and_derivative = |alpha: f64| -> (f64, f64) {
        let denom: Vec<f64> = s.iter().map(|si| si * si + alpha).collect();
        let pv: Vec<f64> = (0..k).map(|i| suf[i] / denom[i]).collect();
        let p_norm = norm(&pv);
        let phi = p_norm - delta;
        let phi_prime = -(0..k)
            .map(|i| suf[i] * suf[i] / denom[i].powi(3))
            .sum::<f64>()
            / p_norm;
        (phi, phi_prime)
    };
    let full_rank = if m >= n {
        s[k - 1] > EPS * m as f64 * s[0]
    } else {
        false
    };
    if full_rank {
        let w: Vec<f64> = (0..k).map(|i| uf[i] / s[i]).collect();
        let p: Vec<f64> = vdot(&w).iter().map(|v| -v).collect();
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0);
        -phi / phi_prime
    } else {
        0.0
    };
    // `initial_alpha is None` never happens inside trf (it starts at 0.0)
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };
    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }
    let w: Vec<f64> = (0..k).map(|i| suf[i] / (s[i] * s[i] + alpha)).collect();
    let mut p: Vec<f64> = vdot(&w).iter().map(|v| -v).collect();
    let pn = norm(&p);
    for v in p.iter_mut() {
        *v *= delta / pn;
    }
    (p, alpha)
}

/// `select_step` → (step, step_h, predicted reduction).
#[allow(clippy::too_many_arguments)]
fn select_step(
    x: &[f64],
    j_h: &DMatrix<f64>,
    diag_h: &[f64],
    g_h: &[f64],
    mut p: Vec<f64>,
    mut p_h: Vec<f64>,
    d: &[f64],
    delta: f64,
    lb: &[f64],
    ub: &[f64],
    theta: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = x.len();
    let xp: Vec<f64> = (0..n).map(|i| x[i] + p[i]).collect();
    if in_bounds(&xp, lb, ub) {
        let pv = evaluate_quadratic(j_h, g_h, &p_h, Some(diag_h));
        return (p, p_h, -pv);
    }
    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for i in 0..n {
        if hits[i] != 0 {
            r_h[i] *= -1.0;
        }
    }
    let mut r: Vec<f64> = (0..n).map(|i| d[i] * r_h[i]).collect();
    for i in 0..n {
        p[i] *= p_stride;
        p_h[i] *= p_stride;
    }
    let x_on_bound: Vec<f64> = (0..n).map(|i| x[i] + p[i]).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta);
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);
    let mut r_stride = to_bound.min(to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let l = (1.0 - theta) * p_stride / r_stride;
        let u = if r_stride == to_bound {
            theta * to_bound
        } else {
            to_tr
        };
        (l, u)
    } else {
        (0.0, -1.0)
    };
    let r_value;
    if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(j_h, g_h, &r_h, Some(diag_h), Some(&p_h));
        let (rs, rv) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        r_stride = rs;
        r_value = rv;
        for i in 0..n {
            r_h[i] = r_h[i] * r_stride + p_h[i];
            r[i] = r_h[i] * d[i];
        }
    } else {
        r_value = f64::INFINITY;
    }
    for i in 0..n {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, Some(diag_h));
    let mut ag_h: Vec<f64> = g_h.iter().map(|v| -v).collect();
    let mut ag: Vec<f64> = (0..n).map(|i| d[i] * ag_h[i]).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride0 = if to_bound < to_tr {
        theta * to_bound
    } else {
        to_tr
    };
    let (a, b, _) = build_quadratic_1d(j_h, g_h, &ag_h, Some(diag_h), None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride0, 0.0);
    for i in 0..n {
        ag_h[i] *= ag_stride;
        ag[i] *= ag_stride;
    }
    if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r, r_h, -r_value)
    } else {
        (ag, ag_h, -ag_value)
    }
}

/// `scipy.optimize.least_squares(fun, x0, jac, bounds, method="trf", loss, f_scale, x_scale, max_nfev, ftol,
/// xtol, gtol)` with a dense Jacobian (`tr_solver="exact"`).
///
/// `fun(x)` returns the `m` residuals, `jac(x)` the `m × n` Jacobian. Errors are the `ValueError`s scipy
/// raises before iterating (bounds, non-finite initial residuals) and a failed SVD (`LinAlgError`).
pub fn least_squares<F, J>(
    mut fun: F,
    mut jac: J,
    x0: &[f64],
    opts: &LsqOptions,
) -> Result<LsqResult, LsqError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> DMatrix<f64>,
{
    let n = x0.len();
    let lb: Vec<f64> = if opts.lb.is_empty() {
        vec![f64::NEG_INFINITY; n]
    } else {
        opts.lb.clone()
    };
    let ub: Vec<f64> = if opts.ub.is_empty() {
        vec![f64::INFINITY; n]
    } else {
        opts.ub.clone()
    };
    if lb.len() != n || ub.len() != n {
        return Err(LsqError::BadShape);
    }
    if lb.iter().zip(&ub).any(|(l, u)| l >= u) {
        return Err(LsqError::BoundsOrder);
    }
    if !in_bounds(x0, &lb, &ub) {
        return Err(LsqError::OutsideBounds);
    }
    let fixed_scale: Option<Vec<f64>> = match &opts.x_scale {
        XScale::Jac => None,
        XScale::Fixed(v) => {
            let v = if v.is_empty() {
                vec![1.0; n]
            } else {
                v.clone()
            };
            if v.len() != n || v.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                return Err(LsqError::BadXScale);
            }
            Some(v)
        }
    };
    let x0 = make_strictly_feasible(x0, &lb, &ub, 1e-10);
    let f0 = fun(&x0);
    if f0.iter().any(|v| !v.is_finite()) {
        return Err(LsqError::NonFiniteInitial);
    }
    let j0 = jac(&x0);
    if j0.ncols() != n || j0.nrows() != f0.len() {
        return Err(LsqError::BadShape);
    }
    let lf = match opts.loss {
        Loss::Linear => None,
        l => Some(LossFn {
            loss: l,
            c: opts.f_scale,
        }),
    };
    let max_nfev = opts.max_nfev.unwrap_or(100 * n);
    let bounded =
        !(lb.iter().all(|v| *v == f64::NEG_INFINITY) && ub.iter().all(|v| *v == f64::INFINITY));
    let st = TrfState {
        lb: &lb,
        ub: &ub,
        lf: &lf,
        fixed_scale,
        max_nfev,
        ftol: opts.ftol,
        xtol: opts.xtol,
        gtol: opts.gtol,
    };
    if bounded {
        trf_bounds(&mut fun, &mut jac, x0, f0, j0, &st)
    } else {
        trf_no_bounds(&mut fun, &mut jac, x0, f0, j0, &st)
    }
}

struct TrfState<'a> {
    lb: &'a [f64],
    ub: &'a [f64],
    lf: &'a Option<LossFn>,
    fixed_scale: Option<Vec<f64>>,
    max_nfev: usize,
    ftol: f64,
    xtol: f64,
    gtol: f64,
}

fn scale_j_cols(j: &DMatrix<f64>, d: &[f64]) -> DMatrix<f64> {
    let mut out = j.clone();
    for k in 0..d.len() {
        let dk = d[k];
        for v in out.column_mut(k).iter_mut() {
            *v *= dk;
        }
    }
    out
}

fn trf_bounds<F, J>(
    fun: &mut F,
    jac: &mut J,
    x0: Vec<f64>,
    f0: Vec<f64>,
    j0: DMatrix<f64>,
    st: &TrfState,
) -> Result<LsqResult, LsqError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> DMatrix<f64>,
{
    let (lb, ub) = (st.lb, st.ub);
    let n = x0.len();
    let mut x = x0.clone();
    let mut f_true = f0.clone();
    let mut nfev = 1usize;
    let mut njev = 1usize;
    let m = f0.len();
    let (mut cost, mut j, mut f) = apply_loss(st.lf, j0, &f0);
    let mut g = compute_grad(&j, &f);
    let jac_scale = st.fixed_scale.is_none();
    let (mut scale, mut scale_inv) = match &st.fixed_scale {
        None => compute_jac_scale(&j, None),
        Some(s) => (s.clone(), s.iter().map(|v| 1.0 / v).collect()),
    };
    let (mut v, mut dv) = cl_scaling_vector(&x, &g, lb, ub);
    for i in 0..n {
        if dv[i] != 0.0 {
            v[i] *= scale_inv[i];
        }
    }
    let mut delta = norm(
        &(0..n)
            .map(|i| x0[i] * scale_inv[i] / v[i].sqrt())
            .collect::<Vec<_>>(),
    );
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut g_norm;
    let mut alpha = 0.0;
    let mut termination: Option<i32> = None;
    loop {
        let cl = cl_scaling_vector(&x, &g, lb, ub);
        v = cl.0;
        dv = cl.1;
        g_norm = norm_inf(&(0..n).map(|i| g[i] * v[i]).collect::<Vec<_>>());
        if g_norm < st.gtol {
            termination = Some(1);
        }
        if termination.is_some() || nfev == st.max_nfev {
            break;
        }
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() * scale[i]).collect();
        let diag_h: Vec<f64> = (0..n).map(|i| g[i] * dv[i] * scale[i]).collect();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();
        let j_h = scale_j_cols(&j, &d);
        let mut j_aug = DMatrix::<f64>::zeros(m + n, n);
        j_aug.rows_mut(0, m).copy_from(&j_h);
        for i in 0..n {
            j_aug[(m + i, i)] = diag_h[i].sqrt();
        }
        let mut f_aug = vec![0.0; m + n];
        f_aug[..m].copy_from_slice(&f);
        let sv = svd_of(j_aug, &f_aug)?;
        let theta = 0.995f64.max(1.0 - g_norm);
        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new = vec![];
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < st.max_nfev {
            let (p_h, a) = solve_lsq_trust_region(n, m, &sv, delta, alpha);
            alpha = a;
            let p: Vec<f64> = (0..n).map(|i| d[i] * p_h[i]).collect();
            let (step, step_h, pred) =
                select_step(&x, &j_h, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta);
            let xs: Vec<f64> = (0..n).map(|i| x[i] + step[i]).collect();
            x_new = make_strictly_feasible(&xs, lb, ub, 0.0);
            f_new = fun(&x_new);
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if f_new.iter().any(|v| !v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = match st.lf {
                Some(l) => l.cost(&f_new),
                None => 0.5 * dot(&f_new, &f_new),
            };
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                pred,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = norm(&step);
            termination = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm(&x),
                ratio,
                st.ftol,
                st.xtol,
            );
            if termination.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if actual_reduction > 0.0 {
            x = x_new;
            f_true = f_new.clone();
            cost = cost_new;
            let jn = jac(&x);
            njev += 1;
            let (_, jj, ff) = apply_loss(st.lf, jn, &f_new);
            j = jj;
            f = ff;
            g = compute_grad(&j, &f);
            if jac_scale {
                let (s, si) = compute_jac_scale(&j, Some(&scale_inv));
                scale = s;
                scale_inv = si;
            }
        }
    }
    let status = termination.unwrap_or(0);
    let active_mask = find_active_constraints(&x, lb, ub, st.xtol);
    Ok(LsqResult {
        x,
        cost,
        fun: f_true,
        grad: g,
        optimality: g_norm,
        active_mask,
        nfev,
        njev,
        status,
    })
}

fn trf_no_bounds<F, J>(
    fun: &mut F,
    jac: &mut J,
    x0: Vec<f64>,
    f0: Vec<f64>,
    j0: DMatrix<f64>,
    st: &TrfState,
) -> Result<LsqResult, LsqError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> DMatrix<f64>,
{
    let n = x0.len();
    let mut x = x0.clone();
    let mut f_true = f0.clone();
    let mut nfev = 1usize;
    let mut njev = 1usize;
    let m = f0.len();
    let (mut cost, mut j, mut f) = apply_loss(st.lf, j0, &f0);
    let mut g = compute_grad(&j, &f);
    let jac_scale = st.fixed_scale.is_none();
    let (mut scale, mut scale_inv) = match &st.fixed_scale {
        None => compute_jac_scale(&j, None),
        Some(s) => (s.clone(), s.iter().map(|v| 1.0 / v).collect()),
    };
    let mut delta = norm(&(0..n).map(|i| x0[i] * scale_inv[i]).collect::<Vec<_>>());
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut g_norm;
    let mut alpha = 0.0;
    let mut termination: Option<i32> = None;
    loop {
        g_norm = norm_inf(&g);
        if g_norm < st.gtol {
            termination = Some(1);
        }
        if termination.is_some() || nfev == st.max_nfev {
            break;
        }
        let d = scale.clone();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();
        let j_h = scale_j_cols(&j, &d);
        let sv = svd_of(j_h.clone(), &f)?;
        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new = vec![];
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < st.max_nfev {
            let (step_h, a) = solve_lsq_trust_region(n, m, &sv, delta, alpha);
            alpha = a;
            let pred = -evaluate_quadratic(&j_h, &g_h, &step_h, None);
            let step: Vec<f64> = (0..n).map(|i| d[i] * step_h[i]).collect();
            x_new = (0..n).map(|i| x[i] + step[i]).collect();
            f_new = fun(&x_new);
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if f_new.iter().any(|v| !v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = match st.lf {
                Some(l) => l.cost(&f_new),
                None => 0.5 * dot(&f_new, &f_new),
            };
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                pred,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = norm(&step);
            termination = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm(&x),
                ratio,
                st.ftol,
                st.xtol,
            );
            if termination.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if actual_reduction > 0.0 {
            x = x_new;
            f_true = f_new.clone();
            cost = cost_new;
            let jn = jac(&x);
            njev += 1;
            let (_, jj, ff) = apply_loss(st.lf, jn, &f_new);
            j = jj;
            f = ff;
            g = compute_grad(&j, &f);
            if jac_scale {
                let (s, si) = compute_jac_scale(&j, Some(&scale_inv));
                scale = s;
                scale_inv = si;
            }
        }
    }
    let status = termination.unwrap_or(0);
    Ok(LsqResult {
        x,
        cost,
        fun: f_true,
        grad: g,
        optimality: g_norm,
        active_mask: vec![0; n],
        nfev,
        njev,
        status,
    })
}

// --------------------------------------------------------------------------------------------- //
// afmdb's quick robust LM
// --------------------------------------------------------------------------------------------- //
/// Result of [`robust_lm`] (b.py's `_LM`).
#[derive(Clone, Debug)]
pub struct LmResult {
    pub x: Vec<f64>,
    /// `0.5 Σ f_scale²·2(√(1 + r²/f_scale²) − 1)`
    pub cost: f64,
    /// −1 = non-finite residuals at the start, 0 = `max_iter` reached, 1 = converged
    pub status: i32,
}

/// Bounded soft_l1 Levenberg–Marquardt by iteratively reweighted least squares (`b.py _robust_lm`).
///
/// Each iteration solves `(JᵀWJ + λ·diag(JᵀWJ)) δ = −JᵀWr` with `W = 1/√(1 + r²/f_scale²)`, clips the step to
/// the bounds and accepts it if the soft_l1 cost drops (else `λ ×= 4`, up to 1e10). Stops when the relative
/// cost drop is ≤ `ftol` or no step lowers the cost.
#[allow(clippy::too_many_arguments)]
pub fn robust_lm<F, J>(
    mut fun: F,
    mut jac: J,
    p0: &[f64],
    lo: &[f64],
    hi: &[f64],
    f_scale: f64,
    max_iter: usize,
    ftol: f64,
) -> LmResult
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> DMatrix<f64>,
{
    let fs2 = f_scale * f_scale;
    let cost_of = |r: &[f64]| -> f64 {
        r.iter()
            .map(|v| fs2 * 2.0 * ((1.0 + v * v / fs2).sqrt() - 1.0))
            .sum()
    };
    let n = p0.len();
    let clip = |v: &mut [f64]| {
        for i in 0..n {
            // np.clip(a, lo, hi) = minimum(maximum(a, lo), hi)
            v[i] = v[i].max(lo[i]).min(hi[i]);
        }
    };
    let mut p = p0.to_vec();
    clip(&mut p);
    let mut r = fun(&p);
    if r.iter().any(|v| !v.is_finite()) {
        return LmResult {
            x: p,
            cost: f64::INFINITY,
            status: -1,
        };
    }
    let mut cost = cost_of(&r);
    let mut lam = 1e-3;
    let mut status = 0;
    for _ in 0..max_iter {
        let jm = jac(&p);
        let m = r.len();
        let wgt: Vec<f64> = r.iter().map(|v| 1.0 / (1.0 + v * v / fs2).sqrt()).collect();
        // A = Jᵀ (J·w), g = (J·w)ᵀ r
        let mut a = DMatrix::<f64>::zeros(n, n);
        let mut g = vec![0.0; n];
        for k in 0..n {
            let ck = jm.column(k);
            for l in k..n {
                let cl = jm.column(l);
                let mut s = 0.0;
                for i in 0..m {
                    s += ck[i] * cl[i] * wgt[i];
                }
                a[(k, l)] = s;
                a[(l, k)] = s;
            }
            let mut s = 0.0;
            for i in 0..m {
                s += ck[i] * wgt[i] * r[i];
            }
            g[k] = s;
        }
        let dg: Vec<f64> = (0..n).map(|k| a[(k, k)].max(1e-12)).collect();
        let mut improved = false;
        let mut pn = p.clone();
        let mut rn = r.clone();
        let mut cn = cost;
        while lam < 1e10 {
            let mut am = a.clone();
            for k in 0..n {
                am[(k, k)] += lam * dg[k];
            }
            let rhs = DVector::from_iterator(n, g.iter().map(|v| -v));
            let step = match am.lu().solve(&rhs) {
                Some(s) => s,
                None => {
                    // np.linalg.solve raises LinAlgError on a singular matrix
                    lam *= 10.0;
                    continue;
                }
            };
            pn = (0..n).map(|i| p[i] + step[i]).collect();
            let nan_step = pn.iter().any(|v| v.is_nan());
            clip(&mut pn);
            if nan_step {
                // np.clip keeps NaN, so the residuals are NaN and the cost infinite
                cn = f64::INFINITY;
            } else {
                rn = fun(&pn);
                cn = if rn.iter().all(|v| v.is_finite()) {
                    cost_of(&rn)
                } else {
                    f64::INFINITY
                };
            }
            if cn < cost {
                improved = true;
                break;
            }
            lam *= 4.0;
        }
        if !improved {
            status = 1;
            break;
        }
        let done = cost - cn <= ftol * cost;
        p = pn;
        r = rn;
        cost = cn;
        lam = (lam / 3.0).max(1e-9);
        if done {
            status = 1;
            break;
        }
    }
    LmResult {
        x: p,
        cost: 0.5 * cost,
        status,
    }
}
