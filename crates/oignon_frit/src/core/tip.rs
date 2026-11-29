//! Tip convolution (h.py): blind tip estimation (Villarrubia 1997), the tip's apex radius, erosion with a
//! parabolic tip, and the outer diameter measured on the eroded image (`deconvolve_rings`).

use super::rays::crossing;
use crate::grid::{Grid, Mode};
use crate::linalg::robust_circle;
use crate::ndimage::morph::grey_erosion_nonflat;
use crate::ndimage::rank::{maximum_filter, minimum_filter};
use crate::ndimage::spline::linear_at;
use crate::stats::{arange, linspace, median, round_half_even, searchsorted};
use rayon::prelude::*;

/// Blind tip estimation (h.py `blind_tip` with the defaults `max_points=4000, iterations=8, quantile=0,
/// despike=False`). Returns the tip `T(d) ≥ 0` [nm] on a `(2·half_px+1)²` window, apex `T = 0` at the centre.
///
/// The arithmetic on the patch differences is done in `f32`, as numpy does there.
pub fn blind_tip(z: &Grid, sigma: f64, half_px: usize) -> Grid {
    let h = half_px;
    let n = 2 * h + 1;
    let thr = 2.0 * sigma;
    let zmax = maximum_filter(z, n, Mode::Nearest);
    let zmin = minimum_filter(z, n, Mode::Nearest);
    let (w, hh) = (z.w, z.h);
    let mut pts: Vec<(usize, usize, f64)> = vec![]; // (y, x, prominence), row-major order
    for y in 0..hh {
        if y < 2 * h || y + 2 * h >= hh {
            continue;
        }
        for x in 0..w {
            if x < 2 * h || x + 2 * h >= w {
                continue;
            }
            let v = z.get(x, y);
            let prom = v - zmin.get(x, y);
            if v >= zmax.get(x, y) && prom > 4.0 * sigma {
                pts.push((y, x, prom));
            }
        }
    }
    let mut p = vec![0.0f64; n * n];
    if pts.is_empty() {
        return Grid::from_vec(n, n, p.iter().map(|v| -v).collect());
    }
    let max_points = 4000;
    if pts.len() > max_points {
        let mut order: Vec<usize> = (0..pts.len()).collect();
        order.sort_by(|&a, &b| pts[b].2.partial_cmp(&pts[a].2).unwrap());
        pts = order[..max_points].iter().map(|&i| pts[i]).collect();
    }
    let m = 4 * h + 1;
    // D[p, a, b] = z[y + a − 2h, x + b − 2h] − z[y, x]
    let np_ = pts.len();
    let mut d = vec![0.0f32; np_ * m * m];
    for (k, &(y, x, _)) in pts.iter().enumerate() {
        let z0 = z.get(x, y);
        for a in 0..m {
            for b in 0..m {
                d[k * m * m + a * m + b] = (z.get(x + b - 2 * h, y + a - 2 * h) - z0) as f32;
            }
        }
    }
    let thr32 = -(thr as f32);
    for _ in 0..8 {
        let pf: Vec<f32> = p.iter().map(|&v| v as f32).collect();
        // base[p, u] = P(u) where u can be a contact point, else −inf (u ∈ [−h, h]², index (a, b) ∈ [0, n)²)
        let mut base = vec![0.0f32; np_ * n * n];
        for k in 0..np_ {
            for a in 0..n {
                for b in 0..n {
                    let du = d[k * m * m + (a + h) * m + (b + h)];
                    let v = pf[a * n + b];
                    base[k * n * n + a * n + b] = if du + v >= thr32 {
                        v
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
        }
        let bounds: Vec<(usize, f64)> = (0..n * n)
            .into_par_iter()
            .filter(|&e| e != h * n + h)
            .map(|e| {
                let (ey, ex) = (e / n, e % n); // e − (h, h) is the offset; sub starts at (h − ey', h − ex')
                let (oy, ox) = (2 * h - ey, 2 * h - ex);
                let mut mn = f32::INFINITY;
                for k in 0..np_ {
                    let dk = &d[k * m * m..(k + 1) * m * m];
                    let bk = &base[k * n * n..(k + 1) * n * n];
                    let mut mx = f32::NEG_INFINITY;
                    for a in 0..n {
                        let drow = &dk[(a + oy) * m + ox..(a + oy) * m + ox + n];
                        let brow = &bk[a * n..(a + 1) * n];
                        for (dv, bv) in drow.iter().zip(brow) {
                            let s = dv + bv;
                            if s > mx {
                                mx = s;
                            }
                        }
                    }
                    if mx < mn {
                        mn = mx;
                    }
                }
                (e, mn as f64 + thr)
            })
            .collect();
        let mut new = p.clone();
        for (e, bound) in bounds {
            if bound < new[e] {
                new[e] = bound;
            }
        }
        new[h * n + h] = 0.0;
        let close = new
            .iter()
            .zip(&p)
            .all(|(a, b)| (a - b).abs() <= 1e-6 + 1e-5 * b.abs());
        p = new;
        if close {
            break;
        }
    }
    Grid::from_vec(n, n, p.iter().map(|v| -v).collect())
}

/// Apex radius of curvature [nm] of the tip `T` (h.py `tip_radius`): least squares of `T = ρ²/(2R)` on the
/// points of depth in (2σ, `depth_nm`].
pub fn tip_radius(t: &Grid, nm_per_px: f64, sigma: f64, depth_nm: f64) -> Option<f64> {
    let h = (t.h / 2) as isize;
    let rho =
        |x: usize, y: usize| ((x as isize - h) as f64).hypot((y as isize - h) as f64) * nm_per_px;
    let mut ring1 = vec![];
    for y in 0..t.h {
        for x in 0..t.w {
            let r = rho(x, y);
            if r > 0.0 && r <= 1.01 * nm_per_px {
                ring1.push(t.get(x, y));
            }
        }
    }
    let depth = depth_nm.max(median(&ring1) * 1.01);
    let (mut v4, mut v2) = (vec![], vec![]);
    for y in 0..t.h {
        for x in 0..t.w {
            let (tv, r) = (t.get(x, y), rho(x, y));
            if tv > 2.0 * sigma && tv <= depth && r > 0.0 {
                v4.push(r.powf(4.0));
                v2.push(tv * (r * r));
            }
        }
    }
    if v4.len() < 4 {
        return None;
    }
    // numpy's summation order, so that R (and the erosion's ties) come out bit-identical
    let (r4, tr2) = (np_sum(&v4), np_sum(&v2));
    if tr2 > 0.0 {
        Some(r4 / (2.0 * tr2))
    } else {
        None
    }
}

/// `np.sum` of a contiguous float64 array (numpy's pairwise summation with 8 accumulators, blocks of 128).
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut s = 0.0;
        for v in a {
            s += v;
        }
        s
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            s += a[i];
            i += 1;
        }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// Parabolic tip `T(ρ) = ρ²/(2R)` on a disk window down to `depth_nm` (+inf outside), h.py `parabolic_tip`.
pub fn parabolic_tip(radius_nm: f64, nm_per_px: f64, depth_nm: f64) -> Grid {
    let rmax = (2.0 * radius_nm * depth_nm).sqrt() / nm_per_px;
    let h = (rmax.ceil() as isize).clamp(1, 15);
    let n = (2 * h + 1) as usize;
    Grid::from_fn(n, n, |x, y| {
        let rho = ((x as isize - h) as f64).hypot((y as isize - h) as f64) * nm_per_px;
        let t = rho * rho / (2.0 * radius_nm);
        if t <= depth_nm + 1e-9 {
            t
        } else {
            f64::INFINITY
        }
    })
}

/// Erode the image with the tip (upper bound of the surface): `S(y) = min_d [I(y + d) + T(d)]`, mode nearest.
pub fn erode_tip(z: &Grid, t: &Grid) -> Grid {
    grey_erosion_nonflat(z, t, Mode::Nearest)
}

/// (crest circle radius, outer half-height radius) [px] of the ring at `(cx, cy)` of radius `r` measured on
/// simple bilinear rays (h.py `ring_edges`, 72 rays). `None` when too few directions qualify.
pub fn ring_edges(img: &Grid, cx: f64, cy: f64, r: f64) -> (Option<f64>, Option<f64>) {
    let n_rays = 72usize;
    let r_far = r + 2.0 + r.max(2.0) + 3.0;
    let th = linspace(0.0, std::f64::consts::TAU, n_rays, false);
    let rs = arange(0.0, r_far + 1e-9, 0.25);
    let j_lo = searchsorted(&rs, (0.6 * r).max(r - 2.0));
    let j_hi = searchsorted(&rs, (1.4 * r + 1.0).min(r + 2.0));
    let mut crest_r = vec![];
    let mut crest_t = vec![];
    let mut outer = vec![];
    let mut prof = vec![0.0; rs.len()];
    for &t in &th {
        let (c, s) = (t.cos(), t.sin());
        for (j, &rr) in rs.iter().enumerate() {
            prof[j] = linear_at(img, cx + rr * c, cy + rr * s, Mode::Nearest);
        }
        let hi = (j_hi + 1).min(rs.len());
        if j_lo >= hi {
            continue;
        }
        let mut jc = j_lo;
        for j in j_lo..hi {
            if prof[j] > prof[jc] {
                jc = j;
            }
        }
        let lim = rs[jc] + r.max(2.0) + 2.0;
        let far: Vec<usize> = (0..rs.len())
            .filter(|&j| rs[j] > rs[jc] && rs[j] <= lim)
            .collect();
        let Some(&last) = far.last() else { continue };
        let b = far.iter().map(|&j| prof[j]).fold(f64::INFINITY, f64::min);
        if prof[jc] - b <= 0.0 {
            continue;
        }
        crest_r.push(rs[jc]);
        crest_t.push(t);
        if let Some(ro) = crossing(&prof, &rs, jc, last, 0.5 * (prof[jc] + b)) {
            outer.push(ro);
        }
    }
    let mut rc = None;
    if crest_r.len() >= 8 {
        let px: Vec<f64> = crest_r
            .iter()
            .zip(&crest_t)
            .map(|(r, t)| cx + r * t.cos())
            .collect();
        let py: Vec<f64> = crest_r
            .iter()
            .zip(&crest_t)
            .map(|(r, t)| cy + r * t.sin())
            .collect();
        rc = Some(robust_circle(&px, &py).2);
    }
    let ro = if outer.len() as f64 >= n_rays as f64 / 2.0 {
        Some(median(&outer))
    } else {
        None
    };
    (rc, ro)
}

/// The fields of a ring that [`deconvolve_rings`] reads.
#[derive(Clone, Copy, Debug)]
pub struct TipRing {
    pub x_px: f64,
    pub y_px: f64,
    pub d_center_nm: f64,
    pub d_outer_nm: Option<f64>,
    pub rim_height_nm: f64,
}

/// Result of [`deconvolve_rings`].
#[derive(Clone, Debug, Default)]
pub struct Deconv {
    /// estimated tip `T(d)` [nm]
    pub tip: Option<Grid>,
    pub tip_radius_nm: Option<f64>,
    /// image eroded with the parabolic tip
    pub z_deconv: Option<Grid>,
    /// per ring: (d_center_deconv_nm, d_outer_deconv_nm)
    pub per_ring: Vec<(Option<f64>, Option<f64>)>,
    pub warnings: Vec<String>,
}

/// h.py `deconvolve_rings(res, params)`: estimate the tip (apex radius), erode the image with a parabolic tip
/// of that radius, and measure each ring before and after with [`ring_edges`]; the differences are added to the
/// original `d_center` / `d_outer`. Nothing is done when there are no rings.
pub fn deconvolve_rings(
    z: &Grid,
    nm_per_px: f64,
    sigma: f64,
    rings: &[TipRing],
    tip_half_nm: f64,
    tip_fit_nm: f64,
) -> Deconv {
    let mut out = Deconv {
        per_ring: vec![(None, None); rings.len()],
        ..Default::default()
    };
    if rings.is_empty() {
        return out;
    }
    let f = nm_per_px;
    let half = round_half_even(tip_half_nm / f).clamp(3.0, 7.0) as usize;
    let t = blind_tip(z, sigma, half);
    let r = tip_radius(&t, f, sigma, tip_fit_nm);
    out.tip = Some(t);
    out.tip_radius_nm = r;
    let Some(r) = r else {
        out.warnings
            .push("探針の曲率半径を推定できない(鋭い特徴が無い)".to_string());
        return out;
    };
    let hs: Vec<f64> = rings.iter().map(|g| g.rim_height_nm).collect();
    let depth = (3.0 * median(&hs)).max(1.0);
    let zr = erode_tip(z, &parabolic_tip(r, f, depth));
    out.per_ring = rings
        .par_iter()
        .map(|g| {
            let rr = g.d_center_nm / 2.0 / f;
            let (rc0, ro0) = ring_edges(z, g.x_px, g.y_px, rr);
            let (rc1, ro1) = ring_edges(&zr, g.x_px, g.y_px, rr);
            let dc = match (rc0, rc1) {
                (Some(a), Some(b)) => Some(g.d_center_nm + 2.0 * (b - a) * f),
                _ => None,
            };
            let dout = match (g.d_outer_nm, ro0, ro1) {
                (Some(d), Some(a), Some(b)) => Some(d + 2.0 * (b - a) * f),
                _ => None,
            };
            (dc, dout)
        })
        .collect();
    let dc: Vec<f64> = rings
        .iter()
        .zip(&out.per_ring)
        .filter_map(|(g, (c, _))| c.map(|c| c - g.d_center_nm))
        .collect();
    if !dc.is_empty() {
        let m = median(&dc);
        if m.abs() > (0.25 * f).max(0.3) {
            out.warnings.push(format!(
                "探針の浸食で中心線の直径が {m:+.2} nm 動いた: d_outer_deconv は当てにならない"
            ));
        }
    }
    out.z_deconv = Some(zr);
    out
}
