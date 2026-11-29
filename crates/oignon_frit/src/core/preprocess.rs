//! Shared preprocessing: masked row flattening, noise σ, smoothing (the copies in afmdb's a/c/d/e/h/f/j).

use crate::grid::{Grid, Mode};
use crate::ndimage::gaussian::{delta_response, gaussian_filter};
use crate::stats::{mad_sigma, median, polyfit1};

/// Pixel noise σ from the fast-axis neighbour differences: `MAD(diff(z, axis=1)) / √2`.
pub fn noise_sigma(z: &Grid) -> f64 {
    let mut d = Vec::with_capacity(z.data.len());
    for y in 0..z.h {
        let r = z.row(y);
        for x in 1..z.w {
            d.push(r[x] - r[x - 1]);
        }
    }
    mad_sigma(&d) / std::f64::consts::SQRT_2
}

/// Fill non-finite pixels with the median of the finite ones (0 if none).
pub fn fill_nonfinite(z: &Grid) -> Grid {
    if z.data.iter().all(|v| v.is_finite()) {
        return z.clone();
    }
    let fin: Vec<f64> = z.data.iter().cloned().filter(|v| v.is_finite()).collect();
    let fill = if fin.is_empty() { 0.0 } else { median(&fin) };
    z.map(|v| if v.is_finite() { v } else { fill })
}

/// Per-row line fit on the pixels that are not objects (`|z - med| < k·MAD`), `iterations` times; then subtract
/// the global median. `_row_flatten_masked(z, iterations=3, k=2.5)`.
pub fn row_flatten_masked(z: &Grid, iterations: usize, k: f64) -> Grid {
    let mut z = z.clone();
    let (rows, cols) = (z.h, z.w);
    let xs: Vec<f64> = (0..cols).map(|x| x as f64).collect();
    let min_n = 8.max(cols / 10);
    for _ in 0..iterations {
        let med = median(&z.data);
        let s = {
            let s = mad_sigma(&z.data);
            if s == 0.0 {
                1e-12
            } else {
                s
            }
        };
        for i in 0..rows {
            let row = z.row(i).to_vec();
            let mut px = vec![];
            let mut py = vec![];
            for (x, &v) in row.iter().enumerate() {
                if (v - med).abs() < k * s {
                    px.push(xs[x]);
                    py.push(v);
                }
            }
            let (a, b) = if px.len() < min_n {
                polyfit1(&xs, &row)
            } else {
                polyfit1(&px, &py)
            };
            for (x, v) in z.row_mut(i).iter_mut().enumerate() {
                *v -= a * x as f64 + b;
            }
        }
    }
    let m = median(&z.data);
    z.map(|v| v - m)
}

/// `(c_hp, c_lp)`: the L2 norms of `δ - k` and `k` for the Gaussian kernel of σ `s_px` as scipy applies it.
pub fn gauss_norms(s_px: f64) -> (f64, f64) {
    let n = 2 * (4.0 * s_px).ceil() as usize + 1;
    let k = delta_response(n, s_px, 0, 0);
    let c = n / 2;
    let mut hp = 0.0;
    let mut lp = 0.0;
    for y in 0..n {
        for x in 0..n {
            let kv = k.get(x, y);
            let d = if x == c && y == c { 1.0 } else { 0.0 };
            hp += (d - kv) * (d - kv);
            lp += kv * kv;
        }
    }
    (hp.sqrt(), lp.sqrt())
}

/// Noise σ that remains after a Gaussian of σ `s_px`, estimated from the unsmoothed image as the smaller of the
/// high-pass MAD and the Immerkær mask MAD (`_smoothed_noise_sigma`).
pub fn smoothed_noise_sigma(z: &Grid, s_px: f64) -> f64 {
    let (c_hp, c_lp) = gauss_norms(s_px);
    let g = gaussian_filter(z, s_px, Mode::Nearest);
    let hp: Vec<f64> = z.data.iter().zip(&g.data).map(|(a, b)| a - b).collect();
    let s_hp = mad_sigma(&hp) / c_hp.max(1e-12);
    let s_imm = mad_sigma(&immerkaer(z)) / 6.0;
    s_hp.min(s_imm) * c_lp
}

/// Response of the Immerkær 3×3 mask `[1 -2 1; -2 4 -2; 1 -2 1]` on the valid region.
pub fn immerkaer(z: &Grid) -> Vec<f64> {
    let mut out = Vec::with_capacity(z.w.saturating_sub(2) * z.h.saturating_sub(2));
    for y in 1..z.h.saturating_sub(1) {
        for x in 1..z.w.saturating_sub(1) {
            let g = |dx: isize, dy: isize| {
                z.get((x as isize + dx) as usize, (y as isize + dy) as usize)
            };
            out.push(
                g(-1, -1) - 2.0 * g(0, -1) + g(1, -1) - 2.0 * g(-1, 0) + 4.0 * g(0, 0)
                    - 2.0 * g(1, 0)
                    + g(-1, 1)
                    - 2.0 * g(0, 1)
                    + g(1, 1),
            );
        }
    }
    out
}

/// How a method estimates σ in its `preprocess`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigmaKind {
    /// a.py / d.py: `noise_sigma` of the smoothed image
    NeighbourDiff,
    /// c.py / e.py / j.py: `_smoothed_noise_sigma` of the unsmoothed image
    Smoothed,
}

/// `preprocess(z, nm_per_px, params)` → (smoothed image, σ).
pub fn preprocess(
    z: &Grid,
    nm_per_px: f64,
    smooth_nm: f64,
    flatten_rows: bool,
    kind: SigmaKind,
) -> (Grid, f64) {
    let mut z = fill_nonfinite(z);
    if flatten_rows {
        z = row_flatten_masked(&z, 3, 2.5);
    }
    if smooth_nm > 0.0 {
        let s_px = smooth_nm / nm_per_px;
        match kind {
            SigmaKind::NeighbourDiff => {
                let zs = gaussian_filter(&z, s_px, Mode::Nearest);
                let s = noise_sigma(&zs);
                (zs, s)
            }
            SigmaKind::Smoothed => {
                let sigma = smoothed_noise_sigma(&z, s_px);
                let zs = gaussian_filter(&z, s_px, Mode::Nearest);
                if sigma > 0.0 {
                    (zs, sigma)
                } else {
                    let s = noise_sigma(&zs);
                    (zs, s)
                }
            }
        }
    } else {
        let s = noise_sigma(&z);
        (z, s)
    }
}
