//! Preprocessing of method B (`b.py preprocess`, `_row_fit`, `noise_sigma`).
#![allow(clippy::needless_range_loop)]

use super::Params;
use crate::grid::{Grid, Mask, Mode};
use crate::ndimage::gaussian::gaussian_filter;
use crate::ndimage::morph::{binary_dilation, cross_offsets};
use crate::stats::{linspace, median, polyfit1};

/// MAD → σ
pub const SIGMA_MAD: f64 = 1.0 / 0.6744897501960817;

/// `_row_fit(z, w)`: per row, the weighted least-squares line in `x = linspace(-1, 1, cols)`.
fn row_fit(z: &Grid, w: &[f64]) -> Grid {
    let cols = z.w;
    let x = linspace(-1.0, 1.0, cols, true);
    let mut out = Grid::new(z.w, z.h);
    for r in 0..z.h {
        let zr = z.row(r);
        let wr = &w[r * cols..(r + 1) * cols];
        let (mut s0, mut s1, mut s2, mut t0, mut t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for c in 0..cols {
            s0 += wr[c];
            s1 += wr[c] * x[c];
            s2 += wr[c] * x[c] * x[c];
            t0 += wr[c] * zr[c];
            t1 += wr[c] * x[c] * zr[c];
        }
        let det = s0 * s2 - s1 * s1;
        let ok = det > 1e-9 * s0.max(1.0).powi(2);
        let (a, b) = if ok {
            ((t0 * s2 - t1 * s1) / det, (s0 * t1 - s1 * t0) / det)
        } else {
            (t0 / s0.max(1e-12), 0.0)
        };
        for c in 0..cols {
            out.data[r * cols + c] = a + b * x[c];
        }
    }
    out
}

/// `noise_sigma(z)`: σ from the MAD of the horizontal neighbour differences.
pub fn noise_sigma(z: &Grid) -> f64 {
    let mut d = Vec::with_capacity(z.h * z.w.saturating_sub(1));
    for r in 0..z.h {
        let row = z.row(r);
        for c in 1..z.w {
            let v = row[c] - row[c - 1];
            if v.is_finite() {
                d.push(v);
            }
        }
    }
    if d.is_empty() {
        return 0.0;
    }
    let m = median(&d);
    let a: Vec<f64> = d.iter().map(|v| (v - m).abs()).collect();
    median(&a) * SIGMA_MAD / 2f64.sqrt()
}

fn row_medians(g: &Grid) -> Vec<f64> {
    (0..g.h).map(|r| median(g.row(r))).collect()
}

/// `b.preprocess(z, (sx, sy), params)` → (flat, smooth, σ).
pub fn preprocess(z0: &Grid, sx: f64, sy: f64, p: &Params) -> (Grid, Grid, f64) {
    let (cols, rows) = (z0.w, z0.h);
    let finite: Vec<bool> = z0.data.iter().map(|v| v.is_finite()).collect();
    let mut z = z0.clone();
    if !finite.iter().all(|&f| f) {
        let fill = if finite.iter().any(|&f| f) {
            median(&z0.data)
        } else {
            0.0
        };
        for (v, &f) in z.data.iter_mut().zip(&finite) {
            if !f {
                *v = fill;
            }
        }
    }
    let mut w: Vec<f64> = finite.iter().map(|&f| f as u8 as f64).collect();
    // tilt from the column medians of the row-median-subtracted image
    let rm = row_medians(&z);
    let flat0 = Grid::from_fn(cols, rows, |x, y| z.get(x, y) - rm[y]);
    let colmed: Vec<f64> = (0..cols)
        .map(|c| median(&(0..rows).map(|r| flat0.get(c, r)).collect::<Vec<_>>()))
        .collect();
    let xx: Vec<f64> = (0..cols).map(|c| c as f64).collect();
    let (a, b) = polyfit1(&xx, &colmed);
    let mut flat = Grid::from_fn(cols, rows, |x, y| z.get(x, y) - (a * x as f64 + b));
    let rm = row_medians(&flat);
    for r in 0..rows {
        for v in flat.row_mut(r) {
            *v -= rm[r];
        }
    }
    let cross = cross_offsets();
    for _ in 0..3 {
        let vals: Vec<f64> = flat
            .data
            .iter()
            .zip(&w)
            .filter(|(_, &wi)| wi > 0.0)
            .map(|(v, _)| *v)
            .collect();
        let (med, mad) = if vals.is_empty() {
            (0.0, 0.0)
        } else {
            let med = median(&vals);
            let dev: Vec<f64> = vals.iter().map(|v| (v - med).abs()).collect();
            (med, median(&dev) * SIGMA_MAD)
        };
        let lim = p.flatten_k * mad.max(1e-12);
        let feat = Mask::from_grid(&flat, |v| (v - med).abs() > lim);
        let feat = binary_dilation(&feat, &cross, 2);
        w = feat
            .data
            .iter()
            .zip(&finite)
            .map(|(&f, &fi)| (!f && fi) as u8 as f64)
            .collect();
        for r in 0..rows {
            let s: f64 = w[r * cols..(r + 1) * cols].iter().sum();
            if s < 0.1 * cols as f64 {
                for c in 0..cols {
                    w[r * cols + c] = finite[r * cols + c] as u8 as f64;
                }
            }
        }
        flat = z.sub(&row_fit(&z, &w));
    }
    let sigma = noise_sigma(&flat);
    let s_px = if p.smooth_nm > 0.0 {
        p.smooth_nm / (sx * sy).sqrt()
    } else {
        0.0
    };
    let smooth = if s_px >= 0.4 {
        gaussian_filter(&flat, s_px, Mode::Reflect)
    } else {
        flat.clone()
    };
    (flat, smooth, sigma)
}
