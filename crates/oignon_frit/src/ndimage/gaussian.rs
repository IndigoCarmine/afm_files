//! Gaussian filters with the conventions of `scipy.ndimage` (truncate 4, `radius = int(4σ + 0.5)`).

use crate::grid::{Grid, Mode};

/// `scipy.ndimage._gaussian_kernel1d`: the derivative-of-Gaussian kernel `k(x)` for `x = -radius..=radius`.
/// Filtering is `out[i] = Σ_x k(x) in[i - x]` (scipy reverses the kernel before correlating).
pub fn gaussian_kernel1d(sigma: f64, order: usize, radius: usize) -> Vec<f64> {
    let s2 = sigma * sigma;
    let r = radius as isize;
    let mut phi: Vec<f64> = (-r..=r)
        .map(|x| (-0.5 / s2 * (x * x) as f64).exp())
        .collect();
    let sum: f64 = phi.iter().sum();
    for p in phi.iter_mut() {
        *p /= sum;
    }
    if order == 0 {
        return phi;
    }
    // q(x): polynomial with q_{n+1} = q_n' - x q_n / σ²
    let mut q = vec![0.0; order + 1];
    q[0] = 1.0;
    for _ in 0..order {
        let mut nq = vec![0.0; order + 1];
        for (i, &c) in q.iter().enumerate() {
            if i >= 1 {
                nq[i - 1] += c * i as f64;
            }
            if i < order {
                nq[i + 1] += -c / s2;
            }
        }
        q = nq;
    }
    (-r..=r)
        .zip(phi)
        .map(|(x, p)| {
            let xf = x as f64;
            let mut v = 0.0;
            let mut xp = 1.0;
            for &c in &q {
                v += c * xp;
                xp *= xf;
            }
            v * p
        })
        .collect()
}

pub fn gaussian_radius(sigma: f64) -> usize {
    (4.0 * sigma + 0.5) as usize
}

/// Convolve every row (axis 1, x) with `k` (centred, length `2r+1`): `out[i] = Σ_x k(x) in[i - x]`.
pub fn convolve_x(g: &Grid, k: &[f64], mode: Mode) -> Grid {
    let r = (k.len() / 2) as isize;
    let w = g.w;
    let mut out = Grid::new(g.w, g.h);
    let mut buf = vec![0.0; w + 2 * r as usize];
    for y in 0..g.h {
        let row = g.row(y);
        for (j, b) in buf.iter_mut().enumerate() {
            let i = j as isize - r;
            *b = match mode.index(i, w) {
                Some(ii) => row[ii],
                None => 0.0,
            };
        }
        let o = out.row_mut(y);
        for (i, ov) in o.iter_mut().enumerate() {
            // in[i - x] = buf[i - x + r]; x = t - r for t in 0..len → buf[i + 2r - t]
            let mut acc = 0.0;
            let base = i + 2 * r as usize;
            for (t, &kv) in k.iter().enumerate() {
                acc += kv * buf[base - t];
            }
            *ov = acc;
        }
    }
    out
}

/// Convolve every column (axis 0, y) with `k`.
pub fn convolve_y(g: &Grid, k: &[f64], mode: Mode) -> Grid {
    let r = (k.len() / 2) as isize;
    let (w, h) = (g.w, g.h);
    let mut out = Grid::new(w, h);
    // index table for each output row and tap
    for y in 0..h {
        let o = &mut out.data[y * w..(y + 1) * w];
        for (t, &kv) in k.iter().enumerate() {
            let src = y as isize - (t as isize - r);
            if let Some(yy) = mode.index(src, h) {
                let row = &g.data[yy * w..(yy + 1) * w];
                for (ov, &iv) in o.iter_mut().zip(row) {
                    *ov += kv * iv;
                }
            }
        }
    }
    out
}

/// `ndimage.gaussian_filter(g, sigma, order=(order_y, order_x), mode=mode)` with the same σ on both axes.
pub fn gaussian_filter_order(
    g: &Grid,
    sigma: f64,
    order_y: usize,
    order_x: usize,
    mode: Mode,
) -> Grid {
    gaussian_filter_yx(g, (sigma, sigma), (order_y, order_x), mode)
}

/// Separate σ per axis `(σ_y, σ_x)`.
pub fn gaussian_filter_yx(g: &Grid, sigma: (f64, f64), order: (usize, usize), mode: Mode) -> Grid {
    let mut cur = g.clone();
    // axis 0 (y) first, as scipy does
    if sigma.0 > 1e-15 {
        let k = gaussian_kernel1d(sigma.0, order.0, gaussian_radius(sigma.0));
        cur = convolve_y(&cur, &k, mode);
    }
    if sigma.1 > 1e-15 {
        let k = gaussian_kernel1d(sigma.1, order.1, gaussian_radius(sigma.1));
        cur = convolve_x(&cur, &k, mode);
    }
    cur
}

/// `ndimage.gaussian_filter(g, sigma, mode=mode)`.
pub fn gaussian_filter(g: &Grid, sigma: f64, mode: Mode) -> Grid {
    gaussian_filter_order(g, sigma, 0, 0, mode)
}

/// `ndimage.gaussian_laplace(g, sigma, mode)`.
pub fn gaussian_laplace(g: &Grid, sigma: f64, mode: Mode) -> Grid {
    let a = gaussian_filter_order(g, sigma, 2, 0, mode);
    let b = gaussian_filter_order(g, sigma, 0, 2, mode);
    a.zip_map(&b, |x, y| x + y)
}

/// `ndimage.gaussian_gradient_magnitude(g, sigma, mode)`.
pub fn gaussian_gradient_magnitude(g: &Grid, sigma: f64, mode: Mode) -> Grid {
    let a = gaussian_filter_order(g, sigma, 1, 0, mode);
    let b = gaussian_filter_order(g, sigma, 0, 1, mode);
    a.zip_map(&b, |x, y| (x * x + y * y).sqrt())
}

/// The 2-D kernel scipy applies: `gaussian_filter` of a centred delta of size `n × n` (`mode="constant"`).
pub fn delta_response(n: usize, sigma: f64, order_y: usize, order_x: usize) -> Grid {
    let mut d = Grid::new(n, n);
    d.set(n / 2, n / 2, 1.0);
    gaussian_filter_order(&d, sigma, order_y, order_x, Mode::Constant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_sums_and_derivatives() {
        let k = gaussian_kernel1d(1.5, 0, 6);
        assert!((k.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // derivative kernel applied to a ramp gives slope ~1
        let k1 = gaussian_kernel1d(1.5, 1, 6);
        let g = Grid::from_fn(30, 3, |x, _| x as f64);
        let d = convolve_x(&g, &k1, Mode::Nearest);
        assert!((d.get(15, 1) - 1.0).abs() < 1e-3, "{}", d.get(15, 1));
    }
}
