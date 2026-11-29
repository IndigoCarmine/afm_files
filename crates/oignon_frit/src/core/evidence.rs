//! Multi-channel evidence for one ring (h.py `grad_ncc`, `_ring_contrast`; also used by the ensemble).

use crate::grid::{Grid, Mode};
use crate::ndimage::spline::linear_at;
use crate::stats::linspace;

/// Normalised cross-correlation of the x-derivative image `g` with the x derivative of a torus of radius `r`
/// and rim cross-section σ = `w`, over the disk of radius `r + 3w` (h.py `grad_ncc`).
///
/// Crossing a ring along x gives four lobes (up, down, up, down); row offsets vanish in the x derivative.
pub fn grad_ncc(g: &Grid, cx: f64, cy: f64, r: f64, w: f64) -> f64 {
    let (rows, cols) = (g.h as isize, g.w as isize);
    let hw = r + 3.0 * w + 1.0;
    let x0 = ((cx - hw).floor() as isize).max(0);
    let x1 = ((cx + hw).ceil() as isize + 1).min(cols);
    let y0 = ((cy - hw).floor() as isize).max(0);
    let y1 = ((cy + hw).ceil() as isize + 1).min(rows);
    if x1 - x0 < 4 || y1 - y0 < 4 {
        return 0.0;
    }
    let mut a = vec![];
    let mut b = vec![];
    let lim = r + 3.0 * w;
    for y in y0..y1 {
        for x in x0..x1 {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let rho = dx.hypot(dy);
            if rho <= lim {
                let t = (-0.5 * ((rho - r) / w).powi(2)).exp();
                let tx = -(rho - r) / (w * w) * t * dx / rho.max(1e-6);
                a.push(g.get(x as usize, y as usize));
                b.push(tx);
            }
        }
    }
    if a.is_empty() {
        return 0.0;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (p, q) in a.iter().zip(&b) {
        let (u, v) = (p - ma, q - mb);
        sab += u * v;
        saa += u * u;
        sbb += v * v;
    }
    let den = (saa * sbb).sqrt();
    if den > 0.0 {
        sab / den
    } else {
        0.0
    }
}

/// Mean height on the circle of radius `r` minus the mean height within 0.3·r of the centre (h.py
/// `_ring_contrast`; bilinear, mode nearest).
pub fn ring_contrast(img: &Grid, cx: f64, cy: f64, r: f64) -> f64 {
    let th = linspace(0.0, std::f64::consts::TAU, 72, false);
    let ann: f64 = th
        .iter()
        .map(|t| linear_at(img, cx + r * t.cos(), cy + r * t.sin(), Mode::Nearest))
        .sum::<f64>()
        / th.len() as f64;
    let mut cen = 0.0;
    let mut n = 0usize;
    for f in [0.0, 0.15, 0.3] {
        let rr = f * r;
        for t in th.iter().step_by(6) {
            cen += linear_at(img, cx + rr * t.cos(), cy + rr * t.sin(), Mode::Nearest);
            n += 1;
        }
    }
    ann - cen / n as f64
}
