//! Method D (port of `afmdb/ringmethods/d.py`): self-learned radial template + normalised cross-correlation.
//!
//! Steps of `detect_rings` (d.py):
//! 1. iteration 0: a generic torus template (Gaussian rim), zero-mean NCC by FFT on a geometric grid of rim radii,
//!    per-scale local maxima, thinning by NCC; every candidate is measured by radial rays
//!    ([`crate::core::rays::measure`], independent of the template) and only rings passing strict shape conditions
//!    become seeds ("elite");
//! 2. the radial profiles of the elite rings (median over directions, normalised to `u = r/R`) are averaged into
//!    a template `T(u)`; when the sizes are multi-modal, k-means splits them into 2–3 classes;
//! 3. detection is repeated with the learned templates (`n_iter` times); the last iteration lowers the NCC
//!    threshold to `ncc_min` and rejects weak-and-shallow matches;
//! 4. acceptance: individual reasons, NCC threshold, duplicates, composites of small rings, rim height bounds.
//!
//! Deviations from Python:
//! * `_kmeans` uses a SplitMix64 generator seeded with `rng_seed` instead of numpy's `default_rng` (PCG64), whose
//!   sequence is not reproduced here; the k-means++ initialisation therefore picks different (equally valid) seeds.
//! * `ncc_fdr > 0` (decoy threshold from a phase-randomised image) is not implemented: the threshold stays at
//!   `ncc_min` and a warning is added to the result.

use crate::core::preprocess::{preprocess as pre, SigmaKind};
use crate::core::rays::{measure, RayFit};
use crate::grid::{Grid, Mode};
use crate::methods::a::fmt_g;
use crate::ndimage::fft::Convolver;
use crate::ndimage::rank::maximum_filter;
use crate::ndimage::spline::Spline;
use crate::stats::{interp, linspace, median};
use crate::types::{at_edge, Detection, MethodResult, Rejected};
use rayon::prelude::*;
use std::collections::HashMap;

/// Settings (`RingParams` of d.py, same defaults). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    /// range of rim (centre-line) diameters
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    /// Gaussian σ of the preprocessing (0 = no smoothing)
    pub smooth_nm: f64,
    /// minimum dip depth (multiple of the noise σ)
    pub k_sigma: f64,
    pub n_rays: usize,
    pub min_completeness: f64,
    pub max_resid_frac: f64,
    pub max_resid_floor_px: f64,
    pub min_axis_ratio: f64,
    pub min_dip_frac: f64,
    pub max_inner_bump_frac: f64,
    /// upper bound of the rim height; `None` = 3 × the reference median (when known)
    pub max_rim_height_nm: Option<f64>,
    pub min_rim_height_frac: f64,
    pub flatten_rows: bool,
    // --- template learning and NCC ---
    /// times the template is re-learned and detection repeated
    pub n_iter: usize,
    /// maximum number of size classes
    pub max_classes: usize,
    /// seeds needed to learn a template (otherwise the generic one is kept)
    pub min_seeds: usize,
    /// minimum NCC of a seed
    pub seed_ncc: f64,
    /// NCC threshold (lower bound of the decoy threshold when `ncc_fdr > 0`)
    pub ncc_min: f64,
    /// upper bound of the decoy threshold
    pub ncc_max: f64,
    /// decoy false-discovery ratio; > 0 is not implemented in this port (see the module doc)
    pub ncc_fdr: f64,
    /// ratio of the rim-radius grid
    pub scale_step: f64,
    /// maximum number of rings averaged into a template
    pub max_learn: usize,
    /// rings with NCC < seed_ncc need dip ≥ this × median elite dip
    pub weak_dip_frac: f64,
    /// seed of the random generator (k-means++ here)
    pub rng_seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            k_sigma: 4.0,
            n_rays: 72,
            min_completeness: 0.65,
            max_resid_frac: 0.15,
            max_resid_floor_px: 0.5,
            min_axis_ratio: 0.6,
            min_dip_frac: 0.3,
            max_inner_bump_frac: 0.25,
            max_rim_height_nm: None,
            min_rim_height_frac: 0.3,
            flatten_rows: true,
            n_iter: 2,
            max_classes: 3,
            min_seeds: 5,
            seed_ncc: 0.6,
            ncc_min: 0.5,
            ncc_max: 0.6,
            ncc_fdr: 0.0,
            scale_step: 0.08,
            max_learn: 400,
            weak_dip_frac: 0.6,
            rng_seed: 0,
        }
    }
}

/// `d.preprocess` → (smoothed image, σ).
pub fn preprocess(z: &Grid, nm_per_px: f64, p: &Params) -> (Grid, f64) {
    pre(
        z,
        nm_per_px,
        p.smooth_nm,
        p.flatten_rows,
        SigmaKind::NeighbourDiff,
    )
}

/// `_U`: normalised radius grid `u = r / R` (ridge = 1).
pub fn u_grid() -> Vec<f64> {
    linspace(0.0, 2.6, 131, true)
}

/// Radial template `T(u)`: centre (bottom of the dip) ≈ 0, ridge = 1.
#[derive(Clone, Debug)]
pub struct Template {
    pub u: Vec<f64>,
    pub prof: Vec<f64>,
    /// representative rim radius of the class [px] (`None` = generic)
    pub r_px: Option<f64>,
    /// window radius (in u)
    pub u_win: f64,
    /// number of rings averaged (0 = generic)
    pub n: usize,
}

impl Template {
    /// Profile on the u grid and window radius (u) for rim radius `r` [px].
    pub fn at(&self, r: f64) -> (Vec<f64>, f64) {
        if self.r_px.is_some() {
            return (self.prof.clone(), self.u_win);
        }
        // generic: Gaussian rim cross-section (σ = 0.3 R, at least 0.8 px), window to 2.2σ outside the ridge
        let w = (0.3 * r).max(0.8) / r;
        let prof = self
            .u
            .iter()
            .map(|&u| (-0.5 * ((u - 1.0) / w).powi(2)).exp())
            .collect();
        (prof, (1.0 + 2.2 * w).clamp(1.4, 2.4))
    }
}

/// `generic_template()`.
pub fn generic_template() -> Template {
    let u = u_grid();
    let n = u.len();
    Template {
        u,
        prof: vec![0.0; n],
        r_px: None,
        u_win: 2.0,
        n: 0,
    }
}

/// `_kernel(t, R, ox, oy)` → (zero-mean unit-norm 2-D template, circular window mask, original norm).
pub fn kernel(t: &Template, r: f64, ox: f64, oy: f64) -> (Grid, Grid, f64) {
    let (prof, u_win) = t.at(r);
    let win = u_win * r;
    let h = (win + ox.abs().max(oy.abs())).ceil() as isize;
    let n = (2 * h + 1) as usize;
    let mut val = Grid::new(n, n);
    let mut mask = Grid::new(n, n);
    let sub = [-1.0 / 3.0, 0.0, 1.0 / 3.0];
    let mut msum = 0.0;
    let mut mcnt = 0usize;
    for iy in 0..n {
        for ix in 0..n {
            let x = (ix as isize - h) as f64 - ox;
            let y = (iy as isize - h) as f64 - oy;
            let mut v = 0.0;
            for &sy in &sub {
                for &sx in &sub {
                    v += interp((x + sx).hypot(y + sy) / r, &t.u, &prof);
                }
            }
            v /= 9.0;
            if x.hypot(y) <= win {
                mask.set(ix, iy, 1.0);
                val.set(ix, iy, v);
                msum += v;
                mcnt += 1;
            }
        }
    }
    let mean = msum / mcnt.max(1) as f64;
    for i in 0..val.data.len() {
        if mask.data[i] > 0.0 {
            val.data[i] -= mean;
        }
    }
    let norm = val.data.iter().map(|v| v * v).sum::<f64>().sqrt();
    let k = val.map(|v| v / norm.max(1e-12));
    (k, mask, norm)
}

/// `_radii(r_min, r_max, step)`: geometric grid of rim radii.
pub fn radii(r_min: f64, r_max: f64, step: f64) -> Vec<f64> {
    let n = ((r_max / r_min).ln() / step.ln_1p()).ceil().max(0.0) as usize;
    if n == 0 {
        return vec![r_min];
    }
    (0..=n)
        .map(|i| r_min * (r_max / r_min).powf(i as f64 / n as f64))
        .collect()
}

/// `_pick(templates, R)`: the learned template closest in log-size, or the first (generic) one.
pub fn pick(templates: &[Template], r: f64) -> &Template {
    let mut best: Option<(&Template, f64)> = None;
    for t in templates {
        if let Some(tr) = t.r_px {
            let d = (r / tr).ln().abs();
            if best.is_none_or(|b| d < b.1) {
                best = Some((t, d));
            }
        }
    }
    best.map(|b| b.0).unwrap_or(&templates[0])
}

/// Mirror-padded image and its square, transformed once for all scales (`_ncc_scales` pads per scale with
/// `np.pad(..., "reflect")`; padding once by the largest half-width and cropping gives the same values).
struct NccImage {
    w: usize,
    h: usize,
    pad: usize,
    c1: Convolver,
    c2: Convolver,
}

impl NccImage {
    fn new(zs: &Grid, pad: usize) -> Self {
        let zp = zs.pad(pad, Mode::Mirror);
        let zp2 = zp.map(|v| v * v);
        let k = 2 * pad + 1;
        Self {
            w: zs.w,
            h: zs.h,
            pad,
            c1: Convolver::new(&zp, k, k),
            c2: Convolver::new(&zp2, k, k),
        }
    }

    /// `fftconvolve(pad(img, h, "reflect"), k, "valid")` for a kernel of half-width `h ≤ pad`.
    fn valid(&self, c: &Convolver, k: &Grid) -> Grid {
        let full = c.valid(k);
        let off = self.pad - k.w / 2;
        full.crop(off, off, off + self.w, off + self.h)
    }
}

/// One scale of `_ncc_scales`: (R, NCC image, amplitude image [nm]).
fn ncc_scale(img: &NccImage, templates: &[Template], r: f64, sigma: f64) -> (f64, Grid, Grid) {
    let (k, m, norm) = kernel(pick(templates, r), r, 0.0, 0.0);
    let num = img.valid(&img.c1, &k);
    let n: f64 = m.data.iter().sum();
    let s1 = img.valid(&img.c1, &m);
    let s2 = img.valid(&img.c2, &m);
    let floor = n * sigma * sigma;
    let mut ncc = Grid::new(img.w, img.h);
    let mut amp = Grid::new(img.w, img.h);
    for i in 0..ncc.data.len() {
        let var = (s2.data[i] - s1.data[i] * s1.data[i] / n).max(floor);
        ncc.data[i] = num.data[i] / var.sqrt();
        amp.data[i] = num.data[i] / norm;
    }
    (r, ncc, amp)
}

fn half_width(templates: &[Template], r: f64) -> usize {
    let (_, u_win) = pick(templates, r).at(r);
    (u_win * r).ceil() as usize
}

/// `ncc_peaks`: per-scale local maxima (x, y, R, NCC) with NCC > thr and amplitude > 0, scale by scale.
pub fn ncc_peaks(
    zs: &Grid,
    templates: &[Template],
    radii: &[f64],
    sigma: f64,
    thr: f64,
) -> Vec<[f64; 4]> {
    let pad = radii
        .iter()
        .map(|&r| half_width(templates, r))
        .max()
        .unwrap_or(0);
    let img = NccImage::new(zs, pad);
    let per: Vec<Vec<[f64; 4]>> = radii
        .par_iter()
        .map(|&r| {
            let (r, ncc, amp) = ncc_scale(&img, templates, r, sigma);
            let mx = maximum_filter(&ncc, 3, Mode::Nearest);
            let mut out = vec![];
            for y in 0..ncc.h {
                for x in 0..ncc.w {
                    let i = y * ncc.w + x;
                    let c = ncc.data[i];
                    if c == mx.data[i] && c > thr && amp.data[i] > 0.0 {
                        out.push([x as f64, y as f64, r, c]);
                    }
                }
            }
            out
        })
        .collect();
    per.into_iter().flatten().collect()
}

/// A kept peak in the suppression grid: (x, y, R).
type Xyr = (f64, f64, f64);

/// A candidate: (x, y, R, NCC).
pub type Cand = (f64, f64, f64, f64);

/// `candidates(peaks, r_max)`: by decreasing NCC, drop the weaker of two peaks closer than `max(0.75·min(R), 1.5)`.
pub fn candidates(peaks: &[[f64; 4]], r_max: f64) -> Vec<Cand> {
    let cell = 8.0f64.max(0.75 * r_max + 1.0);
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| peaks[b][3].partial_cmp(&peaks[a][3]).unwrap());
    let mut grid: HashMap<(i64, i64), Vec<Xyr>> = HashMap::new();
    let mut kept = vec![];
    for i in order {
        let [x, y, r, c] = peaks[i];
        let (gx, gy) = ((x / cell).floor() as i64, (y / cell).floor() as i64);
        let mut sup = false;
        'outer: for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(v) = grid.get(&(gx + dx, gy + dy)) {
                    for &(kx, ky, kr) in v {
                        if (kx - x).hypot(ky - y) < (0.75 * kr.min(r)).max(1.5) {
                            sup = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !sup {
            kept.push((x, y, r, c));
            grid.entry((gx, gy)).or_default().push((x, y, r));
        }
    }
    kept
}

/// `_profile(coef, cx, cy, R, n_rays)`: radial profile on the u grid, median over directions.
pub fn profile(coef: &Spline, u: &[f64], cx: f64, cy: f64, r: f64, n_rays: usize) -> Vec<f64> {
    let th = linspace(0.0, std::f64::consts::TAU, n_rays, false);
    let (ct, st): (Vec<f64>, Vec<f64>) = th.iter().map(|t| (t.cos(), t.sin())).unzip();
    let mut col = vec![0.0; n_rays];
    u.iter()
        .map(|&uu| {
            let rr = uu * r;
            for i in 0..n_rays {
                col[i] = coef.at(cx + rr * ct[i], cy + rr * st[i]);
            }
            median(&col)
        })
        .collect()
}

/// SplitMix64: small deterministic generator (stands in for numpy's `default_rng`, whose stream is not reproduced).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in [0, n).
    fn integers(&mut self, n: usize) -> usize {
        ((self.random() * n as f64) as usize).min(n - 1)
    }

    /// Index drawn with probabilities `w / Σw`.
    fn choice(&mut self, w: &[f64]) -> usize {
        let s: f64 = w.iter().sum();
        let t = self.random() * s;
        let mut acc = 0.0;
        for (i, &v) in w.iter().enumerate() {
            acc += v;
            if t < acc {
                return i;
            }
        }
        w.iter().rposition(|&v| v > 0.0).unwrap_or(w.len() - 1)
    }
}

fn sqdist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// `_kmeans(X, k, seed, n_init=5)` with k-means++ initialisation → (labels, within-class sum of squares).
/// The random stream is SplitMix64, not numpy's (see the module doc).
pub fn kmeans(x: &[Vec<f64>], k: usize, seed: u64, n_init: usize) -> (Vec<usize>, f64) {
    let n = x.len();
    let dim = x[0].len();
    let mut rng = SplitMix64(seed);
    let mut best_lab = vec![0usize; n];
    let mut best_ss = f64::INFINITY;
    for _ in 0..n_init {
        let mut c: Vec<Vec<f64>> = vec![x[rng.integers(n)].clone()];
        for _ in 1..k {
            let d2: Vec<f64> = x
                .iter()
                .map(|xi| {
                    c.iter()
                        .map(|ci| sqdist(xi, ci))
                        .fold(f64::INFINITY, f64::min)
                })
                .collect();
            let s: f64 = d2.iter().sum();
            let j = if s > 0.0 {
                rng.choice(&d2)
            } else {
                rng.integers(n)
            };
            c.push(x[j].clone());
        }
        let assign = |c: &[Vec<f64>]| -> Vec<usize> {
            x.iter()
                .map(|xi| {
                    let mut bj = 0;
                    let mut bd = f64::INFINITY;
                    for (j, cj) in c.iter().enumerate() {
                        let d = sqdist(xi, cj);
                        if d < bd {
                            bd = d;
                            bj = j;
                        }
                    }
                    bj
                })
                .collect()
        };
        let mut lab = assign(&c);
        for _ in 0..50 {
            lab = assign(&c);
            let mut new_c = c.clone();
            for (j, nc) in new_c.iter_mut().enumerate() {
                let members: Vec<usize> = (0..n).filter(|&i| lab[i] == j).collect();
                if !members.is_empty() {
                    for d in 0..dim {
                        nc[d] =
                            members.iter().map(|&i| x[i][d]).sum::<f64>() / members.len() as f64;
                    }
                }
            }
            // np.allclose(newC, C): |a − b| ≤ 1e-8 + 1e-5·|b|
            let close = new_c.iter().zip(&c).all(|(a, b)| {
                a.iter()
                    .zip(b)
                    .all(|(p, q)| (p - q).abs() <= 1e-8 + 1e-5 * q.abs())
            });
            if close {
                break;
            }
            c = new_c;
        }
        let ss: f64 = (0..n).map(|i| sqdist(&x[i], &c[lab[i]])).sum();
        if ss < best_ss {
            best_lab = lab;
            best_ss = ss;
        }
    }
    (best_lab, best_ss)
}

/// `learn_templates(coef, rings_px, p)`: class-averaged templates from rings (x, y, rim radius R) [px].
pub fn learn_templates(coef: &Spline, rings_px: &[(f64, f64, f64)], p: &Params) -> Vec<Template> {
    let u = u_grid();
    let take = &rings_px[..rings_px.len().min(p.max_learn)];
    let qs: Vec<Vec<f64>> = take
        .par_iter()
        .map(|&(x, y, r)| profile(coef, &u, x, y, r, 72))
        .collect();
    let mut prof: Vec<Vec<f64>> = vec![];
    let mut rs: Vec<f64> = vec![];
    for (q, &(_, _, r)) in qs.into_iter().zip(take) {
        let fl: Vec<f64> = u
            .iter()
            .zip(&q)
            .filter(|p| *p.0 <= 0.2)
            .map(|p| *p.1)
            .collect();
        let floor = median(&fl);
        let rim = u
            .iter()
            .zip(&q)
            .filter(|p| *p.0 >= 0.8 && *p.0 <= 1.2)
            .map(|p| *p.1)
            .fold(f64::NEG_INFINITY, f64::max);
        if rim - floor <= 0.0 {
            continue;
        }
        prof.push(q.iter().map(|v| (v - floor) / (rim - floor)).collect());
        rs.push(r);
    }
    if prof.len() < p.min_seeds {
        return vec![];
    }
    // size classes: k-means on the profiles in absolute radius (resampled on a common r grid)
    let rmax = rs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let r_grid = linspace(0.0, 2.0 * rmax, 60, true);
    let feat: Vec<Vec<f64>> = prof
        .iter()
        .zip(&rs)
        .map(|(q, &r)| r_grid.iter().map(|&g| interp(g / r, &u, q)).collect())
        .collect();
    let nf = feat.len();
    let dim = feat[0].len();
    let mean: Vec<f64> = (0..dim)
        .map(|d| feat.iter().map(|f| f[d]).sum::<f64>() / nf as f64)
        .collect();
    let mut labels = vec![0usize; nf];
    let mut ss_prev: f64 = feat.iter().map(|f| sqdist(f, &mean)).sum();
    for k in 2..=p.max_classes {
        if nf < 2 * k * p.min_seeds {
            break;
        }
        let (lab, ss) = kmeans(&feat, k, p.rng_seed, 5);
        let mut sizes = vec![0usize; k];
        for &l in &lab {
            sizes[l] += 1;
        }
        let mut meds: Vec<f64> = (0..k)
            .map(|j| {
                let v: Vec<f64> = (0..nf).filter(|&i| lab[i] == j).map(|i| rs[i]).collect();
                if v.is_empty() {
                    f64::NAN
                } else {
                    median(&v)
                }
            })
            .collect();
        meds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let separated = meds.windows(2).all(|w| w[1] / w[0] > 1.2);
        let min_size = *sizes.iter().min().unwrap();
        if min_size as f64 >= (p.min_seeds as f64).max(0.1 * nf as f64)
            && ss <= 0.6 * ss_prev
            && separated
        {
            labels = lab;
            ss_prev = ss;
        } else {
            break;
        }
    }
    let mut uniq: Vec<usize> = labels.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let mut out = vec![];
    for j in uniq {
        let sel: Vec<usize> = (0..nf).filter(|&i| labels[i] == j).collect();
        let t: Vec<f64> = (0..u.len())
            .map(|c| median(&sel.iter().map(|&i| prof[i][c]).collect::<Vec<_>>()))
            .collect();
        // window: a bit beyond the outer half-height position u_o
        let lo = (0..u.len())
            .filter(|&c| u[c] > 1.0 && u[c] <= 2.4)
            .map(|c| t[c])
            .fold(f64::INFINITY, f64::min);
        let below = (0..u.len()).find(|&c| u[c] > 1.0 && t[c] <= 0.5 * (1.0 + lo));
        let u_o = below.map(|c| u[c]).unwrap_or(1.6);
        let u_win = (u_o + 0.6 * (u_o - 1.0)).clamp(1.4, 2.3);
        let r_px = median(&sel.iter().map(|&i| rs[i]).collect::<Vec<_>>());
        out.push(Template {
            u: u.clone(),
            prof: t,
            r_px: Some(r_px),
            u_win,
            n: sel.len(),
        });
    }
    out.sort_by(|a, b| a.r_px.partial_cmp(&b.r_px).unwrap());
    out
}

/// d.py `_reject_reason` ("" = accepted); `strict` = the seed conditions.
pub fn reject_reason(
    g: &Detection,
    fit: &RayFit,
    p: &Params,
    r_min: f64,
    r_max: f64,
    sigma: f64,
    strict: bool,
) -> String {
    if fit.r < r_min * 0.95 || fit.r > r_max * 1.05 {
        return format!("直径が範囲外 ({} nm)", fmt_g(g.d_center_nm, 3));
    }
    let (mut min_c, mut min_ax, mut min_dip) =
        (p.min_completeness, p.min_axis_ratio, p.min_dip_frac);
    let (mut max_bump, mut max_res) = (p.max_inner_bump_frac, p.max_resid_frac);
    if strict {
        // seeds: ridge all around, nearly circular, deep centre
        (min_c, min_ax, min_dip, max_bump, max_res) = (0.85, 0.8, 0.5, 0.1, 0.8 * max_res);
    }
    if g.completeness < min_c {
        return format!("稜線が途切れている (completeness {:.2})", g.completeness);
    }
    if fit.resid > (max_res * fit.r).max(p.max_resid_floor_px) {
        return format!("円から外れる (残差 {:.2}·r)", fit.resid / fit.r);
    }
    if g.axis_ratio < min_ax {
        return format!("扁平 (軸比 {:.2})", g.axis_ratio);
    }
    if g.rim_height_nm <= 0.0 || g.dip_nm < min_dip * g.rim_height_nm {
        return "中心がくぼんでいない".into();
    }
    if g.dip_nm < p.k_sigma * sigma {
        return format!("くぼみが浅い (雑音の {:.1}σ)", g.dip_nm / sigma);
    }
    if fit.inner_bump > max_bump {
        return format!("内側に別の稜線がある ({:.2})", fit.inner_bump);
    }
    String::new()
}

/// `_Cand`: a measured candidate.
#[derive(Clone, Debug)]
struct MCand {
    ring: Option<Detection>,
    xy: (f64, f64),
    why: String,
    elite: bool,
}

struct Ctx<'a> {
    zs: &'a Grid,
    coef: &'a Spline,
    sigma: f64,
    nm_per_px: f64,
    p: &'a Params,
    r_min: f64,
    r_max: f64,
    radii: Vec<f64>,
}

impl Ctx<'_> {
    /// `_measure_all`: measure the candidates; score = the NCC of the peak.
    fn measure_all(&self, cands: &[Cand], strict: bool) -> Vec<MCand> {
        let (cols, rows) = (self.zs.w, self.zs.h);
        let (p, npp, sigma) = (self.p, self.nm_per_px, self.sigma);
        cands
            .par_iter()
            .map(|&(x0, y0, r0, ncc)| {
                match measure(self.coef, x0, y0, r0, self.r_max, sigma, p.n_rays) {
                    Err(why) => MCand {
                        ring: None,
                        xy: (x0, y0),
                        why: why.to_string(),
                        elite: false,
                    },
                    Ok(fit) => {
                        let r_out = fit.r_outer.unwrap_or(fit.r);
                        let ring = Detection {
                            x_px: fit.cx,
                            y_px: fit.cy,
                            d_center_nm: 2.0 * fit.r * npp,
                            d_outer_nm: fit.r_outer.map(|v| 2.0 * v * npp),
                            d_inner_nm: fit.r_inner.map(|v| 2.0 * v * npp),
                            rim_height_nm: fit.rim - fit.bg,
                            dip_nm: fit.rim - fit.center,
                            axis_ratio: fit.axis_ratio,
                            completeness: fit.completeness,
                            resid_nm: fit.resid * npp,
                            score: ncc,
                            at_edge: at_edge(fit.cx, fit.cy, r_out, cols, rows),
                        };
                        let why =
                            reject_reason(&ring, &fit, p, self.r_min, self.r_max, sigma, strict);
                        let elite = why.is_empty()
                            && (strict
                                || reject_reason(
                                    &ring, &fit, p, self.r_min, self.r_max, sigma, true,
                                )
                                .is_empty());
                        MCand {
                            ring: Some(ring),
                            xy: (x0, y0),
                            why,
                            elite,
                        }
                    }
                }
            })
            .collect()
    }

    /// `run(img, cf, templates, thr, strict)` of `detect_rings`.
    fn run(&self, templates: &[Template], thr: f64, strict: bool) -> Vec<MCand> {
        let cands = candidates(
            &ncc_peaks(self.zs, templates, &self.radii, self.sigma, thr),
            self.r_max,
        );
        self.measure_all(&cands, strict)
    }
}

/// `_height_bounds(p, h_ref)` → (hmin, hmax).
fn height_bounds(p: &Params, h_ref: Option<f64>) -> (Option<f64>, Option<f64>) {
    match h_ref {
        None => (None, p.max_rim_height_nm),
        Some(h) => (
            Some(p.min_rim_height_frac * h),
            Some(p.max_rim_height_nm.unwrap_or(3.0 * h)),
        ),
    }
}

fn rej(g: &Detection, reason: String) -> Rejected {
    Rejected {
        ring: Some(g.clone()),
        x_px: g.x_px,
        y_px: g.y_px,
        reason,
    }
}

/// `_finalize`: individual reasons → NCC threshold → duplicates → composites → rim height.
/// (accepted, rejected, elite).
fn finalize(
    items: Vec<MCand>,
    thr: f64,
    p: &Params,
    nm_per_px: f64,
    h_ref: Option<f64>,
    dip_ref: Option<f64>,
) -> (Vec<Detection>, Vec<Rejected>, Vec<Detection>) {
    let mut rejected: Vec<Rejected> = vec![];
    // (ring, elite)
    let mut accepted: Vec<(Detection, bool)> = vec![];
    for c in items {
        let (x0, y0) = c.xy;
        if !c.why.is_empty() {
            rejected.push(Rejected {
                ring: c.ring,
                x_px: x0,
                y_px: y0,
                reason: c.why,
            });
            continue;
        }
        let g = c.ring.expect("measured candidate");
        if g.score < thr {
            let why = format!("NCC が低い ({:.2} < {:.2})", g.score, thr);
            rejected.push(Rejected {
                ring: Some(g),
                x_px: x0,
                y_px: y0,
                reason: why,
            });
        } else if dip_ref.is_some_and(|d| g.score < p.seed_ncc && g.dip_nm < p.weak_dip_frac * d) {
            // weak shape match and shallow: an accidental pattern of the substrate or the noise
            let why = format!(
                "NCC が弱く浅い (NCC {:.2}, くぼみ {} nm)",
                g.score,
                fmt_g(g.dip_nm, 2)
            );
            rejected.push(Rejected {
                ring: Some(g),
                x_px: x0,
                y_px: y0,
                reason: why,
            });
        } else {
            let elite = c.elite && g.score >= p.seed_ncc;
            accepted.push((g, elite));
        }
    }

    // duplicates by decreasing NCC: overlap = centre distance < 0.8·(r1 + r2)
    accepted.sort_by(|a, b| b.0.score.partial_cmp(&a.0.score).unwrap());
    let rad = |g: &Detection| g.d_center_nm / 2.0 / nm_per_px;
    let mut kept: Vec<(Detection, bool)> = vec![];
    for (g, e) in accepted {
        let rg = rad(&g);
        if kept
            .iter()
            .any(|(k, _)| (k.x_px - g.x_px).hypot(k.y_px - g.y_px) < 0.8 * (rg + rad(k)))
        {
            rejected.push(rej(&g, "重複".into()));
            continue;
        }
        kept.push((g, e));
    }

    // composites of small rings
    if !kept.is_empty() {
        let rr: Vec<f64> = kept.iter().map(|(g, _)| rad(g)).collect();
        let composite: Vec<bool> = (0..kept.len())
            .map(|i| {
                let gi = &kept[i].0;
                (0..kept.len())
                    .filter(|&j| {
                        j != i
                            && rr[j] < 0.7 * rr[i]
                            && (kept[j].0.x_px - gi.x_px).hypot(kept[j].0.y_px - gi.y_px)
                                < rr[i] + 0.9 * rr[j]
                    })
                    .count()
                    >= 3
            })
            .collect();
        let mut rest = vec![];
        for (item, c) in kept.into_iter().zip(composite) {
            if c {
                rejected.push(rej(&item.0, "小さいリングの集まり".into()));
            } else {
                rest.push(item);
            }
        }
        kept = rest;
    }

    let mut h_ref = h_ref;
    if h_ref.is_none() && kept.len() >= 5 {
        h_ref = Some(median(
            &kept
                .iter()
                .map(|(g, _)| g.rim_height_nm)
                .collect::<Vec<_>>(),
        ));
    }
    let (hmin, hmax) = height_bounds(p, h_ref);
    if let Some(hmin) = hmin {
        let msg = format!("リムが低すぎる (< {} nm、雑音とみなす)", fmt_g(hmin, 3));
        let (keep, low): (Vec<_>, Vec<_>) =
            kept.into_iter().partition(|(g, _)| g.rim_height_nm >= hmin);
        rejected.extend(low.iter().map(|(g, _)| rej(g, msg.clone())));
        kept = keep;
    }
    if let Some(hmax) = hmax {
        let msg = format!("リムが高すぎる (> {} nm、凝集塊とみなす)", fmt_g(hmax, 3));
        let (keep, high): (Vec<_>, Vec<_>) =
            kept.into_iter().partition(|(g, _)| g.rim_height_nm <= hmax);
        rejected.extend(high.iter().map(|(g, _)| rej(g, msg.clone())));
        kept = keep;
    }
    let elite = kept
        .iter()
        .filter(|(_, e)| *e)
        .map(|(g, _)| g.clone())
        .collect();
    (kept.into_iter().map(|(g, _)| g).collect(), rejected, elite)
}

/// Result of [`detect_full`]: the method result plus the templates and the NCC threshold of the last iteration.
#[derive(Clone, Debug)]
pub struct DResult {
    pub result: MethodResult,
    /// learned templates (empty if none could be learned)
    pub templates: Vec<Template>,
    pub ncc_threshold: f64,
}

/// `d.detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)`.
pub fn detect(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> MethodResult {
    detect_full(zs, sigma, nm_per_px, p).result
}

/// [`detect`] that also returns the templates and the final NCC threshold (`RingResult.templates`,
/// `RingResult.ncc_threshold`).
pub fn detect_full(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> DResult {
    assert!(nm_per_px > 0.0, "nm_per_px が正でない");
    let mut warnings: Vec<String> = vec![];
    let sigma = sigma.max(1e-6);
    let r_min = (p.d_min_nm / 2.0 / nm_per_px).max(1.0);
    let r_max = (p.d_max_nm / 2.0 / nm_per_px).max(r_min);
    let coef = Spline::from_filtered(zs, Mode::Nearest);
    let ctx = Ctx {
        zs,
        coef: &coef,
        sigma,
        nm_per_px,
        p,
        r_min,
        r_max,
        radii: radii(r_min, r_max, p.scale_step),
    };
    if p.ncc_fdr > 0.0 {
        warnings.push(format!(
            "ncc_fdr = {} (囮による閾値) はこの移植では未実装: 閾値は ncc_min = {} のまま",
            p.ncc_fdr, p.ncc_min
        ));
    }

    // iteration 0: generic template, seeds chosen with the strict conditions
    let mut templates = vec![generic_template()];
    let mut thr = p.seed_ncc;
    let (mut kept, mut rejected, mut elite) = finalize(
        ctx.run(&templates, thr, true),
        thr,
        p,
        nm_per_px,
        None,
        None,
    );
    let mut learned_any = false;
    let (mut h_ref, mut dip_ref): (Option<f64>, Option<f64>) = (None, None);
    for it in 0..p.n_iter {
        let mut src: Vec<&Detection> = elite.iter().filter(|g| !g.at_edge).collect();
        src.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        let rings_px: Vec<(f64, f64, f64)> = src
            .iter()
            .map(|g| (g.x_px, g.y_px, g.d_center_nm / 2.0 / nm_per_px))
            .collect();
        let new = learn_templates(&coef, &rings_px, p);
        if !new.is_empty() {
            templates = new;
            learned_any = true;
            h_ref = Some(median(
                &src.iter().map(|g| g.rim_height_nm).collect::<Vec<_>>(),
            ));
            dip_ref = Some(median(&src.iter().map(|g| g.dip_nm).collect::<Vec<_>>()));
        } else if it == 0 {
            warnings.push(format!(
                "種が {} 個しかない: テンプレートを学べず、一般形のトーラスで検出した",
                src.len()
            ));
        }
        let last = it == p.n_iter - 1;
        if !last {
            // intermediate iterations only collect the elite for the next template: keep the threshold
            let (k, r, new_elite) = finalize(
                ctx.run(&templates, p.seed_ncc, false),
                p.seed_ncc,
                p,
                nm_per_px,
                h_ref,
                None,
            );
            kept = k;
            rejected = r;
            if new_elite.len() >= p.min_seeds {
                elite = new_elite;
            }
            continue;
        }
        if !learned_any {
            // no template learned: do not lower the threshold (the generic shape is prone to false positives)
            let (k, r, _) = finalize(
                ctx.run(&templates, p.seed_ncc, false),
                p.seed_ncc,
                p,
                nm_per_px,
                h_ref,
                None,
            );
            kept = k;
            rejected = r;
            thr = p.seed_ncc;
            break;
        }
        let real = ctx.run(&templates, p.ncc_min, false);
        thr = p.ncc_min; // ncc_fdr > 0 (decoy threshold) is not implemented
        let (k, r, new_elite) = finalize(real, thr, p, nm_per_px, h_ref, dip_ref);
        kept = k;
        rejected = r;
        if new_elite.len() >= p.min_seeds {
            elite = new_elite;
        }
    }
    if p.n_iter == 0 {
        warnings.push("n_iter = 0: 種(厳しい条件)だけを返した".into());
    }

    if !kept.is_empty() {
        let med_px = median(&kept.iter().map(|g| g.d_center_nm).collect::<Vec<_>>()) / nm_per_px;
        if med_px < 4.0 {
            warnings.push(format!(
                "リムの直径が {med_px:.1} px しかない: 画素が粗く直径の誤差が大きい"
            ));
        }
    }
    if learned_any && templates.len() > 1 {
        let s: Vec<String> = templates
            .iter()
            .map(|t| format!("d≈{:.1} nm (n={})", 2.0 * t.r_px.unwrap() * nm_per_px, t.n))
            .collect();
        warnings.push(format!("大きさのクラス: {}", s.join(", ")));
    }
    kept.sort_by(|a, b| (a.y_px, a.x_px).partial_cmp(&(b.y_px, b.x_px)).unwrap());
    DResult {
        result: MethodResult {
            rings: kept,
            rejected,
            sigma_nm: sigma,
            warnings,
        },
        templates: if learned_any { templates } else { vec![] },
        ncc_threshold: thr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radii_grid() {
        let r = radii(1.536, 10.24, 0.08);
        assert_eq!(r.len(), 26);
        assert!((r[0] - 1.536).abs() < 1e-12 && (r[25] - 10.24).abs() < 1e-9);
    }

    #[test]
    fn generic_kernel_is_zero_mean_unit_norm() {
        let (k, m, norm) = kernel(&generic_template(), 5.0, 0.0, 0.0);
        assert!(norm > 0.0);
        let s: f64 = k.data.iter().zip(&m.data).map(|(a, b)| a * b).sum();
        assert!(s.abs() < 1e-9);
        assert!((k.data.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn kmeans_separates_two_blobs() {
        let x: Vec<Vec<f64>> = (0..20)
            .map(|i| vec![if i < 10 { 0.0 } else { 5.0 } + 0.01 * i as f64])
            .collect();
        let (lab, _) = kmeans(&x, 2, 0, 5);
        assert!(lab[..10].iter().all(|&l| l == lab[0]) && lab[10..].iter().all(|&l| l == lab[10]));
        assert_ne!(lab[0], lab[10]);
    }
}
