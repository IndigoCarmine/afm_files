#![allow(clippy::needless_range_loop)] // index loops mirror the numpy code they port
//! Cubic B-spline prefilter and interpolation (`spline_filter`, `map_coordinates`, `shift`, `zoom`)
//! with the boundary behaviour of `scipy.ndimage` (checked against scipy 1.18).
//!
//! Interpolation does not clamp the coordinate: the spline (or the bilinear interpolant) continues past the
//! edge with the coefficient indices extended by the mode. [`Mode::Constant`] returns 0 outside `[0, n-1]`.

use crate::grid::{Grid, Mode};

const Z3: f64 = -0.267_949_192_431_122_7; // sqrt(3) - 2

fn filter1d(c: &mut [f64], mode: Mode) {
    let n = c.len();
    if n < 2 {
        return;
    }
    let z = Z3;
    let gain = (1.0 - z) * (1.0 - 1.0 / z);
    for v in c.iter_mut() {
        *v *= gain;
    }
    match mode {
        Mode::Nearest | Mode::Reflect => {
            // _init_causal_reflect
            let c0 = c[0];
            let zn = z.powi(n as i32);
            let mut acc = c[0] + zn * c[n - 1];
            let mut zi = z;
            for i in 1..n {
                acc += zi * (c[i] + zn * c[n - 1 - i]);
                zi *= z;
            }
            c[0] = acc * z / (1.0 - zn * zn) + c0;
        }
        Mode::Mirror | Mode::Constant => {
            // _init_causal_mirror
            let zn1 = z.powi(n as i32 - 1);
            let mut acc = c[0] + zn1 * c[n - 1];
            let mut zi = z;
            for i in 1..n - 1 {
                acc += zi * (c[i] + zn1 * c[n - 1 - i]);
                zi *= z;
            }
            c[0] = acc / (1.0 - zn1 * zn1);
        }
    }
    for i in 1..n {
        c[i] += z * c[i - 1];
    }
    match mode {
        Mode::Nearest | Mode::Reflect => c[n - 1] *= z / (z - 1.0),
        Mode::Mirror | Mode::Constant => c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0),
    }
    for i in (0..n - 1).rev() {
        c[i] = z * (c[i + 1] - c[i]);
    }
}

/// `ndimage.spline_filter(g, order=3, mode=mode)`.
pub fn spline_filter(g: &Grid, mode: Mode) -> Grid {
    let mut out = g.clone();
    let (w, h) = (g.w, g.h);
    // axis 0 (columns)
    let mut col = vec![0.0; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = out.data[y * w + x];
        }
        filter1d(&mut col, mode);
        for y in 0..h {
            out.data[y * w + x] = col[y];
        }
    }
    for y in 0..h {
        filter1d(out.row_mut(y), mode);
    }
    out
}

/// Cubic B-spline weights computed with the same floating-point operations as scipy's
/// `get_spline_interpolation_weights` (bit-identical results matter where afmdb compares samples on a plateau).
#[inline]
fn cubic_weights(t: f64) -> [f64; 4] {
    let y = t;
    let z = 1.0 - y;
    let w1 = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
    let w2 = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
    let w0 = z * z * z / 6.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

#[inline]
fn ext(i: isize, n: usize, mode: Mode) -> usize {
    match mode {
        Mode::Constant => i.clamp(0, n as isize - 1) as usize,
        m => m.index(i, n).unwrap(),
    }
}

/// Evaluate the cubic spline with coefficients `coef` at column `x`, row `y` (`map_coordinates(coef, [[y],[x]],
/// order=3, prefilter=False, mode=mode)`).
#[inline]
pub fn cubic_at(coef: &Grid, x: f64, y: f64, mode: Mode) -> f64 {
    let (w, h) = (coef.w, coef.h);
    if mode == Mode::Constant && (x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64) {
        return 0.0;
    }
    let fx = x.floor();
    let fy = y.floor();
    let wx = cubic_weights(x - fx);
    let wy = cubic_weights(y - fy);
    let sx = fx as isize - 1;
    let sy = fy as isize - 1;
    let mut xi = [0usize; 4];
    for k in 0..4 {
        xi[k] = ext(sx + k as isize, w, mode);
    }
    // scipy's order of operations: t += (c · wy) · wx, y outer, x inner
    let mut acc = 0.0;
    for j in 0..4 {
        let yy = ext(sy + j as isize, h, mode);
        let row = &coef.data[yy * w..(yy + 1) * w];
        for k in 0..4 {
            acc += row[xi[k]] * wy[j] * wx[k];
        }
    }
    acc
}

/// Bilinear interpolation (`map_coordinates(g, [[y],[x]], order=1, mode=mode)`).
#[inline]
pub fn linear_at(g: &Grid, x: f64, y: f64, mode: Mode) -> f64 {
    let (w, h) = (g.w, g.h);
    if mode == Mode::Constant && (x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64) {
        return 0.0;
    }
    let fx = x.floor();
    let fy = y.floor();
    let x0 = ext(fx as isize, w, mode);
    let x1 = ext(fx as isize + 1, w, mode);
    let y0 = ext(fy as isize, h, mode);
    let y1 = ext(fy as isize + 1, h, mode);
    // scipy's arithmetic, bit for bit: weights (1 − t, 1 − (1 − t)) and `acc += (c · w_y) · w_x` over the
    // corners in (y, x) order (a flat edge then interpolates to exactly its value, which ties in ridge searches
    // depend on)
    let wx0 = 1.0 - (x - fx);
    let wx1 = 1.0 - wx0;
    let wy0 = 1.0 - (y - fy);
    let wy1 = 1.0 - wy0;
    let mut acc = 0.0;
    acc += g.data[y0 * w + x0] * wy0 * wx0;
    acc += g.data[y0 * w + x1] * wy0 * wx1;
    acc += g.data[y1 * w + x0] * wy1 * wx0;
    acc += g.data[y1 * w + x1] * wy1 * wx1;
    acc
}

/// A cubic spline ready to sample. `pad` is the edge padding scipy adds before prefiltering when
/// `map_coordinates`/`shift` run with `prefilter=True` and `mode="nearest"`.
#[derive(Clone, Debug)]
pub struct Spline {
    pub coef: Grid,
    pub mode: Mode,
    pub pad: usize,
}

impl Spline {
    /// Coefficients from `spline_filter(g, mode)` without padding: the `prefilter=False` path of afmdb, which
    /// prefilters once and passes the coefficients.
    pub fn from_filtered(g: &Grid, mode: Mode) -> Self {
        Self {
            coef: spline_filter(g, mode),
            mode,
            pad: 0,
        }
    }

    /// What `map_coordinates(g, ..., order=3, mode=mode)` (default `prefilter=True`) does internally.
    pub fn prefiltered(g: &Grid, mode: Mode) -> Self {
        if mode == Mode::Nearest {
            let pad = 12;
            let p = g.pad(pad, Mode::Nearest);
            Self {
                coef: spline_filter(&p, mode),
                mode,
                pad,
            }
        } else {
            Self {
                coef: spline_filter(g, mode),
                mode,
                pad: 0,
            }
        }
    }

    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        let p = self.pad as f64;
        cubic_at(&self.coef, x + p, y + p, self.mode)
    }
}

/// `ndimage.shift(g, (dy, dx), order, mode)`: `out[y, x] = g(y - dy, x - dx)`.
pub fn shift(g: &Grid, dy: f64, dx: f64, order: usize, mode: Mode) -> Grid {
    match order {
        1 => Grid::from_fn(g.w, g.h, |x, y| {
            linear_at(g, x as f64 - dx, y as f64 - dy, mode)
        }),
        3 => {
            let s = Spline::prefiltered(g, mode);
            Grid::from_fn(g.w, g.h, |x, y| s.at(x as f64 - dx, y as f64 - dy))
        }
        _ => panic!("shift: order {order} not supported"),
    }
}

/// `ndimage.zoom(g, (zy, 1), order=1)` (scipy ≥ 1.6, `grid_mode=False`): only the rows are resampled.
pub fn zoom_rows_linear(g: &Grid, zy: f64) -> Grid {
    let out_h = ((g.h as f64) * zy).round().max(1.0) as usize;
    let scale = if out_h > 1 {
        (g.h as f64 - 1.0) / (out_h as f64 - 1.0)
    } else {
        0.0
    };
    Grid::from_fn(g.w, out_h, |x, y| {
        linear_at(g, x as f64, y as f64 * scale, Mode::Constant)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // reference values from scipy 1.18 (see the probe in the commit history)
    #[test]
    fn spline_filter_1d_matches_scipy() {
        let b: Vec<f64> = (0..6).map(|i| (i * i) as f64).collect();
        let mut c = b.clone();
        filter1d(&mut c, Mode::Nearest);
        let want = [
            -0.12435897,
            0.62179487,
            3.63717949,
            8.82948718,
            15.04487179,
            26.99102564,
        ];
        for (a, b) in c.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{c:?}");
        }
        let mut m = b.clone();
        filter1d(&mut m, Mode::Mirror);
        let want = [
            -0.3492823,
            0.69856459,
            3.55502392,
            9.08133971,
            14.11961722,
            30.44019139,
        ];
        for (a, b) in m.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{m:?}");
        }
    }

    #[test]
    fn sampling_past_the_edge_matches_scipy() {
        let b: Vec<f64> = (0..6).map(|i| (i * i) as f64).collect();
        let g = Grid::from_vec(6, 1, b);
        let s = Spline::from_filtered(&g, Mode::Nearest);
        let xs = [-0.51, -0.5, -0.01, 0.0, 5.0, 5.51];
        let want = [
            -1.09728265e-01,
            -1.08814103e-01,
            -3.69358590e-03,
            0.0,
            25.0,
            2.67567835e+01,
        ];
        for (&x, w) in xs.iter().zip(want) {
            assert!((s.at(x, 0.0) - w).abs() < 1e-7, "x={x}: {}", s.at(x, 0.0));
        }
        let m = Spline::from_filtered(&g, Mode::Mirror);
        assert!((m.at(-0.51, 0.0) - 2.66198038e-01).abs() < 1e-7);
        assert!((m.at(5.51, 0.0) - 2.17261001e+01).abs() < 1e-7);
    }
}
