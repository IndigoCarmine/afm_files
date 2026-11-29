//! Bounded robust nonlinear least squares: a port of `scipy.optimize.least_squares(method="trf",
//! loss="soft_l1", f_scale=…, x_scale="jac", bounds=…, max_nfev=…)` with the dense "exact" trust-region
//! solver (`scipy/optimize/_lsq/trf.py::trf_bounds` and `common.py`), default tolerances
//! `ftol = xtol = gtol = 1e-8`.
//!
//! Private to the shape fit (method S); the general optimiser of method B lives elsewhere.

use nalgebra::DMatrix;

const EPS: f64 = f64::EPSILON;
const TOL: f64 = 1e-8;

/// Result of [`least_squares`].
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct LsqResult {
    pub x: Vec<f64>,
    pub nfev: usize,
    /// scipy's status: 0 max_nfev, 1 gtol, 2 ftol, 3 xtol, 4 ftol and xtol
    pub status: i32,
}

/// soft_l1 loss with scale `c`: ρ(f) = 2c²(√(1 + (f/c)²) − 1), returning (ρ, ρ', ρ'') per residual
/// (scipy's `construct_loss_function`: ρ' and ρ'' with respect to f²).
fn soft_l1(f: &[f64], c: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let c2 = c * c;
    let mut r0 = Vec::with_capacity(f.len());
    let mut r1 = Vec::with_capacity(f.len());
    let mut r2 = Vec::with_capacity(f.len());
    for &v in f {
        let t = 1.0 + (v / c).powi(2);
        r0.push(2.0 * (t.sqrt() - 1.0) * c2);
        r1.push(1.0 / t.sqrt());
        r2.push(-0.5 * t.powf(-1.5) / c2);
    }
    (r0, r1, r2)
}

fn soft_l1_cost(f: &[f64], c: f64) -> f64 {
    let s: f64 = f
        .iter()
        .map(|&v| 2.0 * ((1.0 + (v / c).powi(2)).sqrt() - 1.0))
        .sum();
    0.5 * c * c * s
}

/// `scale_for_robust_loss_function`: scales the rows of `j` and returns the scaled residuals.
fn scale_for_loss(j: &mut DMatrix<f64>, f: &[f64], c: f64) -> Vec<f64> {
    let (_, r1, r2) = soft_l1(f, c);
    let mut out = Vec::with_capacity(f.len());
    for i in 0..f.len() {
        let mut js = r1[i] + 2.0 * r2[i] * f[i] * f[i];
        if js < EPS {
            js = EPS;
        }
        let js = js.sqrt();
        out.push(f[i] * r1[i] / js);
        for k in 0..j.ncols() {
            j[(i, k)] *= js;
        }
    }
    out
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn jt_f(j: &DMatrix<f64>, f: &[f64]) -> Vec<f64> {
    (0..j.ncols())
        .map(|k| (0..j.nrows()).map(|i| j[(i, k)] * f[i]).sum())
        .collect()
}

fn j_s(j: &DMatrix<f64>, s: &[f64]) -> Vec<f64> {
    (0..j.nrows())
        .map(|i| (0..j.ncols()).map(|k| j[(i, k)] * s[k]).sum())
        .collect()
}

/// `compute_jac_scale`: column norms (inverse scale), never below the previous ones.
fn jac_scale(j: &DMatrix<f64>, old_inv: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let mut inv: Vec<f64> = (0..j.ncols())
        .map(|k| j.column(k).iter().map(|a| a * a).sum::<f64>().sqrt())
        .collect();
    match old_inv {
        None => {
            for v in inv.iter_mut() {
                if *v == 0.0 {
                    *v = 1.0;
                }
            }
        }
        Some(o) => {
            for (v, &w) in inv.iter_mut().zip(o) {
                *v = v.max(w);
            }
        }
    }
    let scale = inv.iter().map(|v| 1.0 / v).collect();
    (scale, inv)
}

/// `CL_scaling_vector` (Coleman–Li).
fn cl_scaling(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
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

fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter()
        .zip(lb)
        .zip(ub)
        .all(|((&v, &l), &u)| v >= l && v <= u)
}

/// `step_size_to_bound`: (min step, hits = ±1 where that bound is reached first).
fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i32>) {
    let n = x.len();
    let mut steps = vec![f64::INFINITY; n];
    for i in 0..n {
        if s[i] != 0.0 {
            steps[i] = ((lb[i] - x[i]) / s[i]).max((ub[i] - x[i]) / s[i]);
        }
    }
    let m = steps.iter().cloned().fold(f64::INFINITY, f64::min);
    let hits = (0..n)
        .map(|i| {
            if steps[i] == m {
                (s[i] > 0.0) as i32 - (s[i] < 0.0) as i32
            } else {
                0
            }
        })
        .collect();
    (m, hits)
}

/// `intersect_trust_region`: the two roots t of ‖x + t s‖ = Δ (ascending).
fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Option<(f64, f64)> {
    let a = dot(s, s);
    if a == 0.0 {
        return None;
    }
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    if c > 0.0 {
        return None;
    }
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    Some(if t1 < t2 { (t1, t2) } else { (t2, t1) })
}

/// `build_quadratic_1d` along `s` (from `s0` if given): (a, b, c).
fn build_quadratic_1d(
    j: &DMatrix<f64>,
    g: &[f64],
    s: &[f64],
    diag: &[f64],
    s0: Option<&[f64]>,
) -> (f64, f64, f64) {
    let v = j_s(j, s);
    let mut a = dot(&v, &v);
    a += s.iter().zip(diag).map(|(x, d)| x * d * x).sum::<f64>();
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0) = s0 {
        let u = j_s(j, s0);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        b += s0
            .iter()
            .zip(diag)
            .zip(s)
            .map(|((x, d), y)| x * d * y)
            .sum::<f64>();
        c += 0.5 * s0.iter().zip(diag).map(|(x, d)| x * d * x).sum::<f64>();
    }
    (a, b, c)
}

/// `minimize_quadratic_1d` on [lb, ub]: (t, value).
fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = vec![lb, ub];
    if a != 0.0 {
        let e = -0.5 * b / a;
        if lb < e && e < ub {
            t.push(e);
        }
    }
    let mut best = (t[0], t[0] * (a * t[0] + b) + c);
    for &ti in &t[1..] {
        let y = ti * (a * ti + b) + c;
        if y < best.1 {
            best = (ti, y);
        }
    }
    best
}

fn evaluate_quadratic(j: &DMatrix<f64>, g: &[f64], s: &[f64], diag: &[f64]) -> f64 {
    let js = j_s(j, s);
    let q = dot(&js, &js) + s.iter().zip(diag).map(|(x, d)| x * d * x).sum::<f64>();
    0.5 * q + dot(s, g)
}

/// `solve_lsq_trust_region` (Moré's algorithm on the SVD): (p, alpha).
fn solve_tr(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    v: &DMatrix<f64>,
    delta: f64,
    initial_alpha: f64,
) -> (Vec<f64>, f64) {
    let suf: Vec<f64> = s.iter().zip(uf).map(|(a, b)| a * b).collect();
    let phi_d = |alpha: f64| -> (f64, f64) {
        let mut pn = 0.0;
        let mut d3 = 0.0;
        for k in 0..n {
            let den = s[k] * s[k] + alpha;
            pn += (suf[k] / den).powi(2);
            d3 += suf[k] * suf[k] / (den * den * den);
        }
        let pn = pn.sqrt();
        (pn - delta, -d3 / pn)
    };
    let full_rank = if m >= n {
        s[n - 1] > EPS * m as f64 * s[0]
    } else {
        false
    };
    if full_rank {
        let w: Vec<f64> = (0..n).map(|k| uf[k] / s[k]).collect();
        let p: Vec<f64> = (0..n)
            .map(|i| -(0..n).map(|k| v[(i, k)] * w[k]).sum::<f64>())
            .collect();
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, dphi) = phi_d(0.0);
        -phi / dphi
    } else {
        0.0
    };
    // scipy: `initial_alpha is None or not full_rank and initial_alpha == 0` (alpha is never None here)
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };
    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, dphi) = phi_d(alpha);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / dphi;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }
    let w: Vec<f64> = (0..n).map(|k| suf[k] / (s[k] * s[k] + alpha)).collect();
    let mut p: Vec<f64> = (0..n)
        .map(|i| -(0..n).map(|k| v[(i, k)] * w[k]).sum::<f64>())
        .collect();
    let pn = norm(&p);
    for a in p.iter_mut() {
        *a *= delta / pn;
    }
    (p, alpha)
}

/// `update_tr_radius`: (new Δ, ratio).
fn update_tr_radius(
    delta: f64,
    ared: f64,
    pred: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if pred > 0.0 {
        ared / pred
    } else if pred == ared && ared == 0.0 {
        1.0
    } else {
        0.0
    };
    let d = if ratio < 0.25 {
        0.25 * step_norm
    } else if ratio > 0.75 && bound_hit {
        delta * 2.0
    } else {
        delta
    };
    (d, ratio)
}

fn check_termination(df: f64, f: f64, dx_norm: f64, x_norm: f64, ratio: f64) -> Option<i32> {
    let ftol_ok = df < TOL * f && ratio > 0.25;
    let xtol_ok = dx_norm < TOL * (TOL + x_norm);
    match (ftol_ok, xtol_ok) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        _ => None,
    }
}

fn next_toward(a: f64, b: f64) -> f64 {
    if b > a {
        a.next_up()
    } else if b < a {
        a.next_down()
    } else {
        b
    }
}

/// `make_strictly_feasible(x, lb, ub, rstep)`.
fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    for i in 0..x.len() {
        let (l, u) = (lb[i], ub[i]);
        let active = if rstep == 0.0 {
            if x[i] >= u {
                1
            } else if x[i] <= l {
                -1
            } else {
                0
            }
        } else {
            let ld = x[i] - l;
            let ud = u - x[i];
            let lt = rstep * l.abs().max(1.0);
            let ut = rstep * u.abs().max(1.0);
            let mut a = 0;
            if l.is_finite() && ld <= ud.min(lt) {
                a = -1;
            }
            if u.is_finite() && ud <= ld.min(ut) {
                a = 1;
            }
            a
        };
        if rstep == 0.0 {
            if active == -1 {
                out[i] = next_toward(l, u);
            } else if active == 1 {
                out[i] = next_toward(u, l);
            }
        } else if active == -1 {
            out[i] = l + rstep * l.abs().max(1.0);
        } else if active == 1 {
            out[i] = u - rstep * u.abs().max(1.0);
        }
        if out[i] < l || out[i] > u {
            out[i] = 0.5 * (l + u);
        }
    }
    out
}

/// Robust bounded least squares (see the module docs). `fun(x)` returns the residuals, `jac(x)` their
/// Jacobian (rows = residuals). `None` where scipy raises (infeasible `x0`, `lb ≥ ub`, non-finite initial
/// residuals).
pub(crate) fn least_squares<F, J>(
    mut fun: F,
    mut jac: J,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    f_scale: f64,
    max_nfev: usize,
) -> Option<LsqResult>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> DMatrix<f64>,
{
    let n = x0.len();
    if lb.iter().zip(ub).any(|(l, u)| l >= u) || !in_bounds(x0, lb, ub) {
        return None;
    }
    let mut x = make_strictly_feasible(x0, lb, ub, 1e-10);
    let f0 = fun(&x);
    if !f0.iter().all(|v| v.is_finite()) {
        return None;
    }
    let m = f0.len();
    let mut nfev = 1usize;
    let mut jm = jac(&x);
    let mut cost = soft_l1_cost(&f0, f_scale);
    let mut f = scale_for_loss(&mut jm, &f0, f_scale);
    let mut g = jt_f(&jm, &f);
    let (mut scale, mut scale_inv) = jac_scale(&jm, None);

    let (mut v, dv) = cl_scaling(&x, &g, lb, ub);
    for i in 0..n {
        if dv[i] != 0.0 {
            v[i] *= scale_inv[i];
        }
    }
    let mut delta = norm(
        &(0..n)
            .map(|i| x[i] * scale_inv[i] / v[i].sqrt())
            .collect::<Vec<_>>(),
    );
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut alpha = 0.0;
    let mut status: Option<i32> = None;

    loop {
        let (mut v, dv) = cl_scaling(&x, &g, lb, ub);
        let g_norm = (0..n).map(|i| (g[i] * v[i]).abs()).fold(0.0, f64::max);
        if g_norm < TOL {
            status = Some(1);
        }
        if status.is_some() || nfev == max_nfev {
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

        let mut j_h = jm.clone();
        for k in 0..n {
            for i in 0..m {
                j_h[(i, k)] *= d[k];
            }
        }
        let mut j_aug = DMatrix::<f64>::zeros(m + n, n);
        j_aug.view_mut((0, 0), (m, n)).copy_from(&j_h);
        for k in 0..n {
            j_aug[(m + k, k)] = diag_h[k].sqrt();
        }
        let svd = j_aug.svd(true, true);
        let (u, vt) = (svd.u?, svd.v_t?);
        // sort the singular values descending, as LAPACK returns them
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| {
            svd.singular_values[b]
                .partial_cmp(&svd.singular_values[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let s: Vec<f64> = ord.iter().map(|&k| svd.singular_values[k]).collect();
        let mut vmat = DMatrix::<f64>::zeros(n, n);
        let mut uf = vec![0.0; n];
        for (c, &k) in ord.iter().enumerate() {
            for i in 0..n {
                vmat[(i, c)] = vt[(k, i)];
            }
            uf[c] = (0..m).map(|i| u[(i, k)] * f[i]).sum();
        }
        if !s.iter().all(|a| a.is_finite()) {
            return None;
        }
        let theta = (1.0 - g_norm).max(0.995);

        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new_raw = vec![];
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < max_nfev {
            let (p_h, a_new) = solve_tr(n, m, &uf, &s, &vmat, delta, alpha);
            alpha = a_new;
            let p: Vec<f64> = (0..n).map(|i| d[i] * p_h[i]).collect();
            let (step, step_h, pred) =
                select_step(&x, &j_h, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta);
            let xs: Vec<f64> = (0..n).map(|i| x[i] + step[i]).collect();
            x_new = make_strictly_feasible(&xs, lb, ub, 0.0);
            let fr = fun(&x_new);
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if !fr.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = soft_l1_cost(&fr, f_scale);
            f_new_raw = fr;
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                pred,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = norm(&step);
            status = check_termination(actual_reduction, cost, step_norm, norm(&x), ratio);
            if status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if actual_reduction > 0.0 {
            x = x_new;
            cost = cost_new;
            jm = jac(&x);
            f = scale_for_loss(&mut jm, &f_new_raw, f_scale);
            g = jt_f(&jm, &f);
            let (sc, si) = jac_scale(&jm, Some(&scale_inv));
            scale = sc;
            scale_inv = si;
        }
    }
    Some(LsqResult {
        x,
        nfev,
        status: status.unwrap_or(0),
    })
}

/// `select_step` of trf.py: the best of the (truncated) trust-region step, its reflection and the
/// (truncated) anti-gradient. Returns (step, step in hat space, predicted reduction).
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
        let pv = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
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
    let to_tr = intersect_trust_region(&p_h, &r_h, delta)
        .map(|t| t.1)
        .unwrap_or(0.0);
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);
    let r_stride = to_bound.min(to_tr);
    let (r_lo, r_hi) = if r_stride > 0.0 {
        let lo = (1.0 - theta) * p_stride / r_stride;
        let hi = if r_stride == to_bound {
            theta * to_bound
        } else {
            to_tr
        };
        (lo, hi)
    } else {
        (0.0, -1.0)
    };
    let r_value;
    if r_lo <= r_hi {
        let (a, b, c) = build_quadratic_1d(j_h, g_h, &r_h, diag_h, Some(&p_h));
        let (rs, rv) = minimize_quadratic_1d(a, b, r_lo, r_hi, c);
        r_value = rv;
        for i in 0..n {
            r_h[i] = r_h[i] * rs + p_h[i];
            r[i] = r_h[i] * d[i];
        }
    } else {
        r_value = f64::INFINITY;
    }
    for i in 0..n {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
    let mut ag_h: Vec<f64> = g_h.iter().map(|v| -v).collect();
    let mut ag: Vec<f64> = (0..n).map(|i| d[i] * ag_h[i]).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr {
        theta * to_bound
    } else {
        to_tr
    };
    let (a, b, _) = build_quadratic_1d(j_h, g_h, &ag_h, diag_h, None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Exponential decay with an outlier, bounded rate: converges inside the bounds.
    #[test]
    fn fits_exponential_with_bounds() {
        let t: Vec<f64> = (0..30).map(|i| i as f64 * 0.2).collect();
        let mut y: Vec<f64> = t.iter().map(|&t| 2.0 * (-0.7 * t).exp() + 0.1).collect();
        y[5] += 1.0;
        let fun = |p: &[f64]| {
            t.iter()
                .zip(&y)
                .map(|(&t, &y)| p[0] * (-p[1] * t).exp() + p[2] - y)
                .collect::<Vec<_>>()
        };
        let jac = |p: &[f64]| {
            let mut j = DMatrix::zeros(t.len(), 3);
            for (i, &t) in t.iter().enumerate() {
                let e = (-p[1] * t).exp();
                j[(i, 0)] = e;
                j[(i, 1)] = -p[0] * t * e;
                j[(i, 2)] = 1.0;
            }
            j
        };
        let r = least_squares(
            fun,
            jac,
            &[1.0, 0.1, 0.0],
            &[0.0, 0.0, -1.0],
            &[10.0, 5.0, 1.0],
            0.1,
            200,
        )
        .unwrap();
        assert!(
            (r.x[0] - 2.0).abs() < 0.05
                && (r.x[1] - 0.7).abs() < 0.05
                && (r.x[2] - 0.1).abs() < 0.05,
            "{:?}",
            r.x
        );
        // an upper bound below the optimum: the solution sits on it
        let r = least_squares(
            fun,
            jac,
            &[1.0, 0.1, 0.0],
            &[0.0, 0.0, -1.0],
            &[10.0, 0.5, 1.0],
            0.1,
            200,
        )
        .unwrap();
        assert!((r.x[1] - 0.5).abs() < 1e-3, "{:?}", r.x);
    }
}
