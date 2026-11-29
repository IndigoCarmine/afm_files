//! Small linear algebra: least squares, circle fits, 2×2 eigenvalues.

use nalgebra::{DMatrix, DVector};

/// `np.linalg.lstsq(A, b)` (minimum-norm least squares via SVD). `a` is row-major `rows × cols`.
pub fn lstsq(a: &[f64], rows: usize, cols: usize, b: &[f64]) -> Vec<f64> {
    let m = DMatrix::from_row_slice(rows, cols, a);
    let v = DVector::from_column_slice(b);
    let svd = m.svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0, f64::max);
    let eps = f64::EPSILON * rows.max(cols) as f64 * smax;
    match svd.solve(&v, eps) {
        Ok(x) => x.iter().cloned().collect(),
        Err(_) => vec![f64::NAN; cols],
    }
}

/// Kåsa's algebraic circle fit `(cx, cy, r)`.
pub fn circle_fit(px: &[f64], py: &[f64]) -> (f64, f64, f64) {
    let n = px.len();
    if n < 3 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    // translation-equivariant: centre the points for conditioning
    let mx = px.iter().sum::<f64>() / n as f64;
    let my = py.iter().sum::<f64>() / n as f64;
    let mut a = Vec::with_capacity(3 * n);
    let mut b = Vec::with_capacity(n);
    for (&x, &y) in px.iter().zip(py) {
        let (u, v) = (x - mx, y - my);
        a.extend_from_slice(&[u, v, 1.0]);
        b.push(u * u + v * v);
    }
    let s = lstsq(&a, n, 3, &b);
    let (cx, cy) = (s[0] / 2.0, s[1] / 2.0);
    let r = (s[2] + cx * cx + cy * cy).max(0.0).sqrt();
    (cx + mx, cy + my, r)
}

/// Circle fit with up to two rounds of outlier removal (`|res - med| > max(2.5·1.4826·MAD, 0.35)`), stopping when
/// fewer than 6 points would remain or the inlier set stops changing. The `_robust_circle` of afmdb.
pub fn robust_circle(px: &[f64], py: &[f64]) -> (f64, f64, f64, Vec<bool>) {
    let n = px.len();
    let mut keep = vec![true; n];
    let (mut cx, mut cy, mut r) = circle_fit(px, py);
    for _ in 0..2 {
        let res: Vec<f64> = (0..n).map(|i| (px[i] - cx).hypot(py[i] - cy) - r).collect();
        let med = crate::stats::median(&res);
        let dev: Vec<f64> = res.iter().map(|v| (v - med).abs()).collect();
        let s = 1.4826 * crate::stats::median(&dev);
        let thr = (2.5 * s).max(0.35);
        let new: Vec<bool> = dev.iter().map(|&d| d <= thr).collect();
        let cnt = new.iter().filter(|&&b| b).count();
        if cnt < 6 || new == keep {
            break;
        }
        keep = new;
        let (kx, ky): (Vec<f64>, Vec<f64>) =
            (0..n).filter(|&i| keep[i]).map(|i| (px[i], py[i])).unzip();
        let f = circle_fit(&kx, &ky);
        cx = f.0;
        cy = f.1;
        r = f.2;
    }
    (cx, cy, r, keep)
}

/// Least-squares Fourier series `v(θ) ≈ a0 + Σ_k (a_k cos kθ + b_k sin kθ)`; returns the coefficients
/// `[a0, a1, b1, ..., a_kmax, b_kmax]`.
pub fn fourier_fit(th: &[f64], v: &[f64], kmax: usize) -> Vec<f64> {
    let n = th.len();
    let cols = 1 + 2 * kmax;
    let mut a = Vec::with_capacity(n * cols);
    for &t in th {
        a.push(1.0);
        for k in 1..=kmax {
            let kt = k as f64 * t;
            a.push(kt.cos());
            a.push(kt.sin());
        }
    }
    lstsq(&a, n, cols, v)
}

/// `[a0, |c1|, ..., |c_kmax|]` (the `_harmonics` of afmdb).
pub fn harmonics(th: &[f64], v: &[f64], kmax: usize) -> Vec<f64> {
    let c = fourier_fit(th, v, kmax);
    let mut out = vec![c[0]];
    for k in 1..=kmax {
        out.push(c[2 * k - 1].hypot(c[2 * k]));
    }
    out
}

/// Eigenvalues (ascending) of the symmetric matrix `[[a, b], [b, d]]`.
pub fn eigvalsh2(a: f64, b: f64, d: f64) -> (f64, f64) {
    let tr = 0.5 * (a + d);
    let disc = (0.25 * (a - d) * (a - d) + b * b).sqrt();
    (tr - disc, tr + disc)
}

/// `sqrt(λmin/λmax)` of the second-moment matrix of `(dx, dy)` (0 if fewer than 3 points or λmax ≤ 0).
pub fn axis_ratio(dx: &[f64], dy: &[f64]) -> f64 {
    let n = dx.len();
    if n < 3 {
        return 0.0;
    }
    let nf = n as f64;
    let sxx = dx.iter().map(|v| v * v).sum::<f64>() / nf;
    let syy = dy.iter().map(|v| v * v).sum::<f64>() / nf;
    let sxy = dx.iter().zip(dy).map(|(a, b)| a * b).sum::<f64>() / nf;
    let (l0, l1) = eigvalsh2(sxx, sxy, syy);
    if l1 > 0.0 {
        (l0.max(0.0) / l1).sqrt()
    } else {
        0.0
    }
}

/// Moore–Penrose pseudo-inverse of a square symmetric matrix (row-major `n × n`).
pub fn pinv(a: &[f64], n: usize) -> Vec<f64> {
    let m = DMatrix::from_row_slice(n, n, a);
    let smax = m
        .clone()
        .svd(false, false)
        .singular_values
        .iter()
        .cloned()
        .fold(0.0, f64::max);
    match m.pseudo_inverse(1e-15 * smax.max(1e-300)) {
        Ok(p) => {
            let mut out = Vec::with_capacity(n * n);
            for i in 0..n {
                for j in 0..n {
                    out.push(p[(i, j)]);
                }
            }
            out
        }
        Err(_) => vec![f64::NAN; n * n],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_from_points() {
        let th: Vec<f64> = (0..20).map(|i| i as f64 * 0.3).collect();
        let px: Vec<f64> = th.iter().map(|t| 100.0 + 7.0 * t.cos()).collect();
        let mut py: Vec<f64> = th.iter().map(|t| 50.0 + 7.0 * t.sin()).collect();
        py[3] += 3.0; // outlier
        let (cx, cy, r, keep) = robust_circle(&px, &py);
        assert!((cx - 100.0).abs() < 1e-6 && (cy - 50.0).abs() < 1e-6 && (r - 7.0).abs() < 1e-6);
        assert!(!keep[3]);
    }

    #[test]
    fn harmonic_amplitudes() {
        let th: Vec<f64> = (0..36)
            .map(|i| i as f64 * std::f64::consts::TAU / 36.0)
            .collect();
        let v: Vec<f64> = th
            .iter()
            .map(|t| 2.0 + 0.5 * (3.0 * t).cos() - 0.3 * (3.0 * t).sin())
            .collect();
        let h = harmonics(&th, &v, 3);
        assert!((h[0] - 2.0).abs() < 1e-9);
        assert!(h[1].abs() < 1e-9 && h[2].abs() < 1e-9);
        assert!((h[3] - 0.5f64.hypot(0.3)).abs() < 1e-9);
    }
}
