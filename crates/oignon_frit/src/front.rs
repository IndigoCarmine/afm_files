//! The common front end (h.py `prepare_channels` + rings.py `front_end`) and the lateral scale
//! (rings.py `lateral_scale`, `estimate_ring_diameter`).
//!
//! Trace and Retrace are the same surface scanned in opposite directions. They are registered with an x shift
//! `s(x) + o(y)` and averaged (`fused`), scan scars that appear in one direction only are found and inpainted,
//! the noise σ is estimated, and the x derivative `gx` is formed (combined with Peak Force Error when present).
//! This is computed once and handed to every method.

use crate::core::postfilter::fmt_g;
use crate::core::preprocess::{
    fill_nonfinite, noise_sigma, row_flatten_masked, smoothed_noise_sigma,
};
use crate::grid::{Grid, Mask, Mode};
use crate::ndimage::fft::fftconvolve_same;
use crate::ndimage::gaussian::{delta_response, gaussian_filter, gaussian_filter_order};
use crate::ndimage::label::{find_objects, label};
use crate::ndimage::morph::{binary_dilation, binary_opening_hline, cross_offsets};
use crate::ndimage::rank::{maximum_filter, uniform_filter1d_x};
use crate::ndimage::spline::{shift, Spline};
use crate::stats::{interp, mad_sigma, median, polyfit1, round_half_even};
use rayon::prelude::*;

/// One input channel: `label` as in the Nanoscope file ("Height Trace", "Height Retrace",
/// "Peak Force Error Trace", ... ; a repeated label gets " #2"). Height in nm, error signals in their own unit.
#[derive(Clone, Debug)]
pub struct Channel {
    pub label: String,
    pub image: Grid,
}

/// Direction of a scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
    Trace,
    Retrace,
}

impl Dir {
    pub fn name(self) -> &'static str {
        match self {
            Dir::Trace => "trace",
            Dir::Retrace => "retrace",
        }
    }
}

/// Regression of one error channel on the height derivative (`fit_error_gradient`, `info["error_<dir>"]`).
#[derive(Clone, Debug, Default)]
pub struct ErrorFit {
    /// error ≈ k·∂z/∂x(x − shift) + c
    pub k: f64,
    pub shift_px: f64,
    pub corr: f64,
    /// share of this channel in the combined derivative
    pub weight: f64,
}

/// Numbers recorded by the front end (`pre["info"]` of h.py plus `sigma_ratio`).
#[derive(Clone, Debug, Default)]
pub struct FrontInfo {
    /// σ of each direction before smoothing
    pub sigma_dir_raw_nm: Vec<(Dir, f64)>,
    pub sigma_fused_raw_nm: f64,
    pub sigma_fused_indep_raw_nm: f64,
    pub sigma_fused_measured_raw_nm: f64,
    pub sigma_tr_raw_nm: Option<f64>,
    /// global x shift of Trace onto Retrace (px): the mean of the shift field
    pub xshift_px: Option<f64>,
    pub xshift_min_px: Option<f64>,
    pub xshift_max_px: Option<f64>,
    /// correlation of the x derivatives of Trace and Retrace at the global shift
    pub tr_corr: Option<f64>,
    /// rows that contain an inpainted scar pixel
    pub n_scar_rows: usize,
    /// fraction of the pixels masked as scars
    pub scar_frac: f64,
    /// error channels used for `gx`
    pub errors: Vec<(Dir, ErrorFit)>,
    pub grad_noise_ratio: f64,
}

/// Output of the front end (h.py's `pre` dict and rings.py's `FrontEnd`). All images have square pixels of
/// `nm_per_px` (the slow axis is resampled when the pixels are not square).
#[derive(Clone, Debug)]
pub struct Front {
    pub nm_per_px: f64,
    /// height directions present (sorted: Trace before Retrace)
    pub dirs: Vec<Dir>,
    /// row-flattened height per direction; Trace shifted onto Retrace (scars inpainted)
    pub aligned: Vec<(Dir, Grid)>,
    /// mean of the aligned directions minus its median (scars inpainted)
    pub fused: Grid,
    /// `fused` smoothed with σ = `s_px` (mode nearest)
    pub zs: Grid,
    /// pixel noise σ of `zs`
    pub sigma: f64,
    /// (Trace − Retrace)/2 − median, when both directions exist
    pub half_diff: Option<Grid>,
    pub sigma_tr: Option<f64>,
    /// scan scars that were inpainted
    pub mask: Mask,
    /// x shift field (px) applied to Trace, when both directions exist
    pub xshift: Option<Grid>,
    /// x derivative: height (Gaussian derivative) and error signals combined by inverse variance
    pub gx: Grid,
    /// x derivative of the height alone
    pub gx_h: Grid,
    /// error channels present (direction), aligned like the heights
    pub errors_aligned: Vec<(Dir, Grid)>,
    /// smoothing σ in px (`smooth_nm / nm_per_px`)
    pub s_px: f64,
    pub info: FrontInfo,
    /// `max(sigma_fused_raw / sigma_fused_measured_raw, 1)` (rings.py `front_end`)
    pub sigma_ratio: f64,
    /// each aligned direction smoothed like `zs` (only when both directions exist)
    pub per_dir: Vec<(Dir, Grid)>,
    pub warnings: Vec<String>,
}

impl Front {
    pub fn aligned_dir(&self, d: Dir) -> Option<&Grid> {
        self.aligned.iter().find(|(k, _)| *k == d).map(|(_, g)| g)
    }

    pub fn per_dir(&self, d: Dir) -> Option<&Grid> {
        self.per_dir.iter().find(|(k, _)| *k == d).map(|(_, g)| g)
    }

    /// Channel names as rings.py `front_end` lists them ("Height Trace", ..., or just "Height").
    pub fn channel_names(&self) -> Vec<String> {
        let mut out = vec![];
        for d in [Dir::Trace, Dir::Retrace] {
            if self.dirs.contains(&d) {
                out.push(format!("Height {}", cap(d)));
            }
        }
        for d in [Dir::Trace, Dir::Retrace] {
            if self.errors_aligned.iter().any(|(k, _)| *k == d) {
                out.push(format!("Peak Force Error {}", cap(d)));
            }
        }
        if out.len() == 1 {
            out = vec!["Height".to_string()];
        }
        out
    }
}

fn cap(d: Dir) -> &'static str {
    match d {
        Dir::Trace => "Trace",
        Dir::Retrace => "Retrace",
    }
}

/// Settings of the front end (the fields of h.py `RingParams` it reads).
#[derive(Clone, Debug)]
pub struct FrontParams {
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    pub smooth_nm: f64,
    pub flatten_rows: bool,
    pub use_error: bool,
    pub mask_scars: bool,
}

impl Default for FrontParams {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            flatten_rows: true,
            use_error: true,
            mask_scars: true,
        }
    }
}

// --------------------------------------------------------------------------------------------------------- //
// channels and pixels
// --------------------------------------------------------------------------------------------------------- //

/// Images per scan direction, in the order of first appearance.
pub type DirImages = Vec<(Dir, Grid)>;

fn find(v: &[(Dir, Grid)], d: Dir) -> Option<&Grid> {
    v.iter().find(|(k, _)| *k == d).map(|(_, g)| g)
}

/// `_classify_channels`: (heights, errors) in the order of first appearance.
pub fn classify_channels(channels: &[Channel]) -> (DirImages, DirImages) {
    let mut heights: Vec<(Dir, Grid)> = vec![];
    let mut errors: Vec<(Dir, Grid)> = vec![];
    for ch in channels {
        let mut k = ch.label.replace('_', " ").trim().to_lowercase();
        // re.sub(r"\s*#\d+$", "", k)
        if let Some(pos) = k.rfind('#') {
            let tail = &k[pos + 1..];
            if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
                k = k[..pos].trim_end().to_string();
            }
        }
        let d = if k.ends_with("retrace") {
            Some(Dir::Retrace)
        } else if k.ends_with("trace") {
            Some(Dir::Trace)
        } else {
            None
        };
        let name = match d {
            Some(dd) => k[..k.len() - dd.name().len()].trim().to_string(),
            None => k.clone(),
        };
        if name == "height" {
            let slot = d.unwrap_or(if find(&heights, Dir::Retrace).is_none() {
                Dir::Retrace
            } else {
                Dir::Trace
            });
            if find(&heights, slot).is_none() {
                heights.push((slot, ch.image.clone()));
            }
        } else if name.contains("error") {
            let slot = d.unwrap_or(Dir::Retrace);
            if find(&errors, slot).is_none() {
                errors.push((slot, ch.image.clone()));
            }
        }
    }
    (heights, errors)
}

/// `_square_pixels`: resample y to the x step when the pixels are not square. (image, nm/px, warning).
pub fn square_pixels(z: &Grid, nm_per_px: (f64, f64)) -> (Grid, f64, Option<String>) {
    let (sx, sy) = nm_per_px;
    if (sy / sx - 1.0).abs() > 0.01 {
        let out = crate::ndimage::spline::zoom_rows_linear(z, sy / sx);
        let w = format!(
            "画素が正方でない (x {}, y {} nm/px): y を補間して {} nm/px にした",
            fmt_g(sx, 3),
            fmt_g(sy, 3),
            fmt_g(sx, 3)
        );
        (out, sx, Some(w))
    } else {
        (z.clone(), sx, None)
    }
}

// --------------------------------------------------------------------------------------------------------- //
// Trace / Retrace registration
// --------------------------------------------------------------------------------------------------------- //

fn diff_x(g: &Grid) -> Grid {
    Grid::from_fn(g.w - 1, g.h, |x, y| g.get(x + 1, y) - g.get(x, y))
}

/// `shift_rows(a, s)`: `out[y, x] = a[y, x − s(y, x)]` with the cubic spline (mode nearest, prefiltered).
pub fn shift_rows(a: &Grid, s: &Grid) -> Grid {
    if s.data.iter().all(|&v| v == 0.0) {
        return a.clone();
    }
    let sp = Spline::prefiltered(a, Mode::Nearest);
    let mut out = Grid::new(a.w, a.h);
    out.data
        .par_chunks_mut(a.w)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = sp.at(x as f64 - s.get(x, y), y as f64);
            }
        });
    out
}

/// `_peak_shift(a, b, max_shift)`: s with a(x) ≈ b(x − s) (parabolic interpolation of the integer
/// correlation peak) and that correlation.
fn peak_shift(a: &Grid, b: &Grid, m: usize) -> (f64, f64) {
    let aa = if m > 0 {
        a.crop(m, 0, a.w - m, a.h)
    } else {
        a.clone()
    };
    let am = aa.mean();
    let a0: Vec<f64> = aa.data.iter().map(|v| v - am).collect();
    let saa: f64 = a0.iter().map(|v| v * v).sum();
    let mi = m as isize;
    let cs: Vec<f64> = (-mi..=mi)
        .map(|s| {
            let x0 = (mi - s) as usize;
            let x1 = (b.w as isize - mi - s) as usize;
            let bb = b.crop(x0, 0, x1, b.h);
            let bm = bb.mean();
            let mut sbb = 0.0;
            let mut sab = 0.0;
            for (av, bv) in a0.iter().zip(&bb.data) {
                let b0 = bv - bm;
                sbb += b0 * b0;
                sab += av * b0;
            }
            let den = (saa * sbb).sqrt();
            if den > 0.0 {
                sab / den
            } else {
                0.0
            }
        })
        .collect();
    let j = argmax(&cs);
    let mut dj = 0.0;
    if j > 0 && j + 1 < cs.len() {
        let den = cs[j - 1] - 2.0 * cs[j] + cs[j + 1];
        if den < 0.0 {
            dj = (0.5 * (cs[j - 1] - cs[j + 1]) / den).clamp(-0.5, 0.5);
        }
    }
    (j as f64 - m as f64 + dj, cs[j])
}

fn argmax(v: &[f64]) -> usize {
    let mut j = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[j] {
            j = i;
        }
    }
    j
}

/// `_smooth_profile`: drop the weak sections, 3-section moving median, interpolate to 0..n−1.
fn smooth_profile(centers: &[f64], vals: &[f64], ok: &[bool], n: usize, fallback: f64) -> Vec<f64> {
    let c: Vec<f64> = centers
        .iter()
        .zip(ok)
        .filter(|p| *p.1)
        .map(|p| *p.0)
        .collect();
    let mut v: Vec<f64> = vals.iter().zip(ok).filter(|p| *p.1).map(|p| *p.0).collect();
    if v.is_empty() {
        return vec![fallback; n];
    }
    if v.len() >= 3 {
        v = (0..v.len())
            .map(|i| median(&v[i.saturating_sub(1)..(i + 2).min(v.len())]))
            .collect();
    }
    (0..n).map(|i| interp(i as f64, &c, &v)).collect()
}

/// `estimate_xshift(trace, retrace)`: the shift field s(y, x) = s(x) + o(y) with trace(x) ≈ retrace(x − s), and
/// the global correlation.
pub fn estimate_xshift(trace: &Grid, retrace: &Grid) -> (Grid, f64) {
    let (tile, band, m) = (64usize, 64usize, 8usize);
    let g_t = diff_x(trace);
    let g_r = diff_x(retrace);
    let (rows, cols) = (g_t.h, g_t.w + 1);
    let (s0, c0) = peak_shift(&g_t, &g_r, m);
    let mut x0s = vec![];
    let mut x0 = 0usize;
    while (x0 as isize) < cols as isize - (tile / 2) as isize {
        x0s.push(x0);
        x0 += tile / 2;
    }
    let tiles: Vec<Option<(f64, f64, f64)>> = x0s
        .par_iter()
        .map(|&x0| {
            let a0 = x0.saturating_sub(m);
            let a1 = (x0 + tile + m).min(g_t.w);
            if a1 < a0 + tile / 2 + 2 * m {
                return None;
            }
            let (s, c) = peak_shift(&g_t.crop(a0, 0, a1, rows), &g_r.crop(a0, 0, a1, rows), m);
            Some((0.5 * (a0 + a1) as f64, s, c))
        })
        .collect();
    let (mut cen, mut val, mut ok) = (vec![], vec![], vec![]);
    for (c_, s, c) in tiles.into_iter().flatten() {
        cen.push(c_);
        val.push(s);
        ok.push(c >= 0.5 * c0);
    }
    let sx = smooth_profile(&cen, &val, &ok, cols, s0);
    let neg = Grid::from_fn(cols, rows, |x, _| -sx[x]);
    let t_al = shift_rows(trace, &neg);
    let g_a = diff_x(&t_al);
    let (mut cen, mut val, mut ok) = (vec![], vec![], vec![]);
    let mut b0 = 0;
    while b0 < rows {
        let b1 = (b0 + band).min(rows);
        if b1 - b0 >= band / 2 {
            let (s, c) = peak_shift(&g_a.crop(0, b0, g_a.w, b1), &g_r.crop(0, b0, g_r.w, b1), 2);
            cen.push(0.5 * (b0 + b1 - 1) as f64);
            val.push(s);
            ok.push(c >= 0.5 * c0);
        }
        b0 += band;
    }
    let oy = smooth_profile(&cen, &val, &ok, rows, 0.0);
    (Grid::from_fn(cols, rows, |x, y| sx[x] + oy[y]), c0)
}

// --------------------------------------------------------------------------------------------------------- //
// scan scars
// --------------------------------------------------------------------------------------------------------- //

/// `scar_mask(fused, half_diff, run_px)`: horizontal streaks/steps in one scan direction only.
pub fn scar_mask(fused: &Grid, half_diff: Option<&Grid>, run_px: usize) -> Mask {
    let (w, h) = (fused.w, fused.h);
    let (a, k) = match half_diff {
        Some(hd) => {
            let m = median(&hd.data);
            (hd.map(|v| v - m), 6.0)
        }
        None => {
            let mut a = Grid::new(w, h);
            for y in 1..h.saturating_sub(1) {
                for x in 0..w {
                    a.set(
                        x,
                        y,
                        fused.get(x, y) - 0.5 * (fused.get(x, y - 1) + fused.get(x, y + 1)),
                    );
                }
            }
            (a, 8.0)
        }
    };
    let a = uniform_filter1d_x(&a, run_px, Mode::Nearest);
    let s = mad_sigma(&a.data);
    if s <= 0.0 {
        return Mask::new(w, h);
    }
    let med = median(&a.data);
    let m = Mask::from_grid(&a, |v| (v - med).abs() > k * s);
    let m = binary_opening_hline(&m, run_px);
    let (lab, n) = label(&m, false);
    if n == 0 {
        return m;
    }
    let mut out = Mask::new(w, h);
    for (i0, bb) in find_objects(&lab, n).into_iter().enumerate() {
        let Some(bb) = bb else { continue };
        if bb.y1 - bb.y0 <= 3 {
            let i = (i0 + 1) as u32;
            for y in bb.y0..bb.y1 {
                for x in bb.x0..bb.x1 {
                    if lab.get(x, y) == i {
                        out.set(x, y, true);
                    }
                }
            }
        }
    }
    binary_dilation(&out, &[(0, -1), (0, 0), (0, 1)], 1)
}

/// `inpaint_rows(z, mask)`: masked pixels interpolated linearly from the unmasked pixels of the same column.
pub fn inpaint_rows(z: &Grid, mask: &Mask) -> Grid {
    if mask.count() == 0 {
        return z.clone();
    }
    let mut out = z.clone();
    for x in 0..z.w {
        let col_m: Vec<bool> = (0..z.h).map(|y| mask.get(x, y)).collect();
        if !col_m.iter().any(|&b| b) || col_m.iter().all(|&b| b) {
            continue;
        }
        let (xp, fp): (Vec<f64>, Vec<f64>) = (0..z.h)
            .filter(|&y| !col_m[y])
            .map(|y| (y as f64, z.get(x, y)))
            .unzip();
        for (y, _) in col_m.iter().enumerate().filter(|p| *p.1) {
            out.set(x, y, interp(y as f64, &xp, &fp));
        }
    }
    out
}

// --------------------------------------------------------------------------------------------------------- //
// error signal as ∂z/∂x
// --------------------------------------------------------------------------------------------------------- //

fn corrcoef(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (u, v) = (x - ma, y - mb);
        sab += u * v;
        saa += u * u;
        sbb += v * v;
    }
    sab / (saa * sbb).sqrt()
}

fn masked(g: &Grid, valid: &Mask) -> Vec<f64> {
    g.data
        .iter()
        .zip(&valid.data)
        .filter(|p| *p.1)
        .map(|p| *p.0)
        .collect()
}

/// Result of [`fit_error_gradient`].
pub struct ErrorGradient {
    pub k: f64,
    pub shift: f64,
    pub corr: f64,
    pub c: f64,
    /// (E(x + δ) − c)/k [nm/px]
    pub g: Grid,
}

/// `fit_error_gradient(err, gx, valid, max_shift=3, gx_noise_var)`: error ≈ k·∂z/∂x(x − δ) + c.
pub fn fit_error_gradient(
    err: &Grid,
    gx: &Grid,
    valid: &Mask,
    max_shift: f64,
    gx_noise_var: f64,
) -> ErrorGradient {
    let em = median(&masked(err, valid));
    let e = err.map(|v| v - em);
    let ds = crate::stats::arange(-max_shift, max_shift + 1e-9, 0.5);
    let gv = masked(gx, valid);
    let cs: Vec<f64> = ds
        .par_iter()
        .map(|&d| {
            let es = shift(&e, 0.0, -d, 1, Mode::Nearest);
            corrcoef(&masked(&es, valid), &gv).abs()
        })
        .collect();
    let j = argmax(&cs);
    let mut dj = 0.0;
    if j > 0 && j + 1 < cs.len() {
        let den = cs[j - 1] - 2.0 * cs[j] + cs[j + 1];
        if den < 0.0 {
            dj = (0.5 * (cs[j - 1] - cs[j + 1]) / den).clamp(-0.5, 0.5);
        }
    }
    let d = ds[j] + 0.5 * dj;
    let es = shift(&e, 0.0, -d, 3, Mode::Nearest);
    let ev = masked(&es, valid);
    let n = gv.len() as f64;
    let gm = gv.iter().sum::<f64>() / n;
    let evm = ev.iter().sum::<f64>() / n;
    let var_g0 = gv.iter().map(|v| (v - gm) * (v - gm)).sum::<f64>() / n;
    let var_g = (var_g0 - gx_noise_var).max(0.1 * var_g0);
    let k = gv
        .iter()
        .zip(&ev)
        .map(|(g, e)| (g - gm) * (e - evm))
        .sum::<f64>()
        / n
        / var_g;
    let c = evm - k * gm;
    let corr = corrcoef(&ev, &gv);
    let g = if k != 0.0 {
        es.map(|v| (v - c) / k)
    } else {
        Grid::new(es.w, es.h)
    };
    ErrorGradient {
        k,
        shift: d,
        corr,
        c,
        g,
    }
}

fn kernel_energy(n: usize, s: f64, oy: usize, ox: usize) -> f64 {
    delta_response(n, s, oy, ox)
        .data
        .iter()
        .map(|v| v * v)
        .sum()
}

/// `_deriv_kernel_energy(s_px, (0, 1))`.
fn deriv_kernel_energy(s_px: f64) -> f64 {
    let n = 2 * (4.0 * s_px.max(0.5)).ceil() as usize + 3;
    kernel_energy(n, s_px, 0, 1)
}

// --------------------------------------------------------------------------------------------------------- //
// prepare
// --------------------------------------------------------------------------------------------------------- //

/// `front_end(channels, (sx, sy), params)`: classify the channels, square the pixels, register and fuse,
/// inpaint scars, σ, gx. Errors when no height channel is present.
pub fn prepare(
    channels: &[Channel],
    nm_per_px: (f64, f64),
    p: &FrontParams,
) -> Result<Front, String> {
    if nm_per_px.0.is_nan() || nm_per_px.0 <= 0.0 {
        return Err("nm_per_px が正でない".into());
    }
    let mut warnings = vec![];
    let (heights, errors) = classify_channels(channels);
    if heights.is_empty() {
        return Err("高さのチャンネルが無い".into());
    }
    let mut sq: Vec<(Dir, Grid)> = vec![];
    let mut f = nm_per_px.0;
    for (i, (d, a)) in heights.iter().enumerate() {
        let (g, ff, w) = square_pixels(a, nm_per_px);
        if i == 0 {
            if let Some(w) = w {
                warnings.push(w);
            }
        }
        f = ff;
        sq.push((*d, g));
    }
    let errs: Vec<(Dir, Grid)> = errors
        .iter()
        .map(|(d, a)| (*d, square_pixels(a, nm_per_px).0))
        .collect();
    let (w, h) = (sq[0].1.w, sq[0].1.h);
    let sq: Vec<(Dir, Grid)> = sq
        .into_iter()
        .filter(|(_, a)| a.w == w && a.h == h)
        .collect();
    let errs: Vec<(Dir, Grid)> = errs
        .into_iter()
        .filter(|(_, a)| a.w == w && a.h == h)
        .collect();
    let flat: Vec<(Dir, Grid)> = sq
        .par_iter()
        .map(|(d, a)| {
            let z = fill_nonfinite(a);
            (
                *d,
                if p.flatten_rows {
                    row_flatten_masked(&z, 3, 2.5)
                } else {
                    z
                },
            )
        })
        .collect();
    let mut info = FrontInfo::default();
    let s_px = if p.smooth_nm > 0.0 {
        p.smooth_nm / f
    } else {
        0.0
    };
    let both = find(&flat, Dir::Trace).is_some() && find(&flat, Dir::Retrace).is_some();
    let mut xshift: Option<Grid> = None;
    let mut half_diff: Option<Grid> = None;
    let (mut aligned, mut fused): (Vec<(Dir, Grid)>, Grid);
    if both {
        let tr = find(&flat, Dir::Trace).unwrap();
        let re = find(&flat, Dir::Retrace).unwrap();
        let (xs, c) = estimate_xshift(tr, re);
        let a_t = shift_rows(tr, &xs.map(|v| -v));
        let mut fu = a_t.zip_map(re, |a, b| 0.5 * (a + b));
        let mut hd = a_t.zip_map(re, |a, b| 0.5 * (a - b));
        let mh = median(&hd.data);
        hd = hd.map(|v| v - mh);
        let mf = median(&fu.data);
        fu = fu.map(|v| v - mf);
        info.xshift_px = Some(xs.mean());
        info.xshift_min_px = Some(xs.min());
        info.xshift_max_px = Some(xs.max());
        info.tr_corr = Some(c);
        aligned = vec![(Dir::Trace, a_t), (Dir::Retrace, re.clone())];
        fused = fu;
        half_diff = Some(hd);
        xshift = Some(xs);
    } else {
        aligned = flat.clone();
        fused = flat[0].1.clone();
    }
    let run = 9usize.max(round_half_even(p.d_max_nm / f) as usize);
    let mask = if p.mask_scars {
        scar_mask(&fused, half_diff.as_ref(), run)
    } else {
        Mask::new(w, h)
    };
    info.scar_frac = mask.count() as f64 / (w * h).max(1) as f64;
    info.n_scar_rows = (0..h).filter(|&y| (0..w).any(|x| mask.get(x, y))).count();
    if mask.count() > 0 {
        fused = inpaint_rows(&fused, &mask);
        aligned = aligned
            .into_iter()
            .map(|(d, a)| (d, inpaint_rows(&a, &mask)))
            .collect();
    }
    // noise: pixel noise before smoothing → the share left after smoothing
    let c_lp = if s_px > 0.0 {
        let n = 2 * (4.0 * s_px.max(0.5)).ceil() as usize + 1;
        kernel_energy(n, s_px, 0, 0).sqrt()
    } else {
        1.0
    };
    let raw_sigma = |a: &Grid| {
        if s_px > 0.0 {
            smoothed_noise_sigma(a, s_px) / c_lp
        } else {
            noise_sigma(a)
        }
    };
    let sig_dir: Vec<(Dir, f64)> = flat.iter().map(|(d, a)| (*d, raw_sigma(a))).collect();
    let sig_ind = sig_dir.iter().map(|(_, v)| v * v).sum::<f64>().sqrt() / sig_dir.len() as f64;
    let sig_meas = raw_sigma(&fused);
    let sig_raw = sig_ind.max(sig_meas);
    let sigma_tr = half_diff.as_ref().map(|hd| {
        let v: Vec<f64> = hd
            .data
            .iter()
            .zip(&mask.data)
            .filter(|p| !*p.1)
            .map(|p| *p.0)
            .collect();
        mad_sigma(&v)
    });
    info.sigma_dir_raw_nm = sig_dir;
    info.sigma_fused_raw_nm = sig_raw;
    info.sigma_fused_indep_raw_nm = sig_ind;
    info.sigma_fused_measured_raw_nm = sig_meas;
    info.sigma_tr_raw_nm = sigma_tr;
    let zs = if s_px > 0.0 {
        gaussian_filter(&fused, s_px, Mode::Nearest)
    } else {
        fused.clone()
    };
    let sigma = sig_raw * c_lp;
    // x derivative: height (Gaussian derivative) and the error signals (same smoothing) by inverse variance
    let s_g = s_px.max(0.7);
    let gx_h = gaussian_filter_order(&fused, s_g, 0, 1, Mode::Nearest);
    let v_h = sig_raw * sig_raw * deriv_kernel_energy(s_g);
    let mut num = gx_h.map(|v| v / v_h);
    let mut wsum = 1.0 / v_h;
    let mut valid = binary_dilation(&mask, &cross_offsets(), 2).not();
    for y in 0..h {
        for x in 0..w.min(10) {
            valid.set(x, y, false);
            valid.set(w - 1 - x, y, false);
        }
    }
    let mut err_al: Vec<(Dir, Grid)> = vec![];
    if p.use_error {
        for (d, e) in &errs {
            let mut e = fill_nonfinite(e);
            if *d == Dir::Trace && both {
                e = shift_rows(&e, &xshift.as_ref().unwrap().map(|v| -v));
            }
            let es = gaussian_filter(&e, s_g, Mode::Nearest);
            let fit = fit_error_gradient(&es, &gx_h, &valid, 3.0, v_h);
            let ge = &fit.g;
            let dv: Vec<f64> = ge
                .data
                .iter()
                .zip(&gx_h.data)
                .zip(&valid.data)
                .filter(|p| *p.1)
                .map(|((a, b), _)| a - b)
                .collect();
            let ms = mad_sigma(&dv);
            let v_e = (ms * ms - v_h).max(0.05 * v_h);
            num = num.zip_map(ge, |a, b| a + b / v_e);
            wsum += 1.0 / v_e;
            info.errors.push((
                *d,
                ErrorFit {
                    k: fit.k,
                    shift_px: fit.shift,
                    corr: fit.corr,
                    weight: (1.0 / v_e) / (1.0 / v_h + 1.0 / v_e),
                },
            ));
            err_al.push((*d, e));
        }
    }
    let gx = num.map(|v| v / wsum);
    info.grad_noise_ratio = (1.0 / wsum / v_h).sqrt();
    // rings.py front_end
    let ratio = if sig_meas > 0.0 {
        sig_raw / sig_meas
    } else {
        1.0
    };
    let mut dirs: Vec<Dir> = vec![];
    for d in [Dir::Trace, Dir::Retrace] {
        if find(&flat, d).is_some() {
            dirs.push(d);
        }
    }
    let per_dir: Vec<(Dir, Grid)> = if dirs.len() == 2 {
        aligned
            .iter()
            .map(|(d, a)| {
                (
                    *d,
                    if s_px > 0.0 {
                        gaussian_filter(a, s_px, Mode::Nearest)
                    } else {
                        a.clone()
                    },
                )
            })
            .collect()
    } else {
        vec![]
    };
    Ok(Front {
        nm_per_px: f,
        dirs,
        aligned,
        fused,
        zs,
        sigma,
        half_diff,
        sigma_tr,
        mask,
        xshift,
        gx,
        gx_h,
        errors_aligned: err_al,
        s_px,
        info,
        sigma_ratio: ratio.max(1.0),
        per_dir,
        warnings,
    })
}

// --------------------------------------------------------------------------------------------------------- //
// lateral scale
// --------------------------------------------------------------------------------------------------------- //

/// Ring diameter the methods were tuned for (nm), `rings.D_REF_NM`.
pub const D_REF_NM: f64 = 9.0;
/// Scale factors below this are set to 1 (`rings.MIN_SCALE`).
pub const MIN_SCALE: f64 = 1.5;
/// The estimate is not trusted below this prominence (`rings.MIN_PROMINENCE`).
pub const MIN_PROMINENCE: f64 = 1.3;

/// `rings.lateral_scale` with `scale="auto"`: (k, note). `k = 1` means no scaling.
/// `z` is the raw first height channel, `nm_per_px` = sqrt(sx·sy).
pub fn lateral_scale_auto(z: &Grid, nm_per_px: f64) -> (f64, String) {
    let (d, prom) = estimate_ring_diameter(z, nm_per_px, 28);
    if prom < MIN_PROMINENCE {
        return (
            1.0,
            format!("尺度の推定が当てにならない(直径 {d:.1} nm・際立ち {prom:.2})ので合わせない"),
        );
    }
    let k = d / D_REF_NM;
    let note = format!("推定した直径 {d:.1} nm(際立ち {prom:.2})");
    if k < MIN_SCALE {
        return (
            1.0,
            format!("{note}: 倍率 {k:.2} < {MIN_SCALE} なので合わせない"),
        );
    }
    (k, note)
}

/// `_first_order_flatten`: subtract a per-row least-squares line in x normalised to [0, 1].
pub fn first_order_flatten(z: &Grid) -> Grid {
    let n = z.w;
    let xs: Vec<f64> = if n > 1 {
        (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
    } else {
        vec![0.0]
    };
    let mut out = z.clone();
    for y in 0..z.h {
        let (a, b) = polyfit1(&xs, z.row(y));
        for (x, v) in out.row_mut(y).iter_mut().enumerate() {
            *v -= a * xs[x] + b;
        }
    }
    out
}

/// `np.geomspace(a, b, n)`.
fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let (la, lb) = (a.log10(), b.log10());
    let mut v: Vec<f64> = crate::stats::linspace(la, lb, n, true)
        .iter()
        .map(|&e| 10f64.powf(e))
        .collect();
    if n > 0 {
        v[0] = a;
        v[n - 1] = b;
    }
    v
}

/// `rings.estimate_ring_diameter`: (typical rim diameter in nm, prominence).
pub fn estimate_ring_diameter(z: &Grid, nm_per_px: f64, n_scales: usize) -> (f64, f64) {
    let z = first_order_flatten(z);
    let mut ad = Vec::with_capacity(z.data.len());
    for y in 0..z.h {
        let r = z.row(y);
        for x in 1..z.w {
            ad.push((r[x] - r[x - 1]).abs());
        }
    }
    let scale = median(&ad) + 1e-12;
    let z = z.map(|v| v / scale);
    let rmax = z.w.min(z.h) as f64 / 10.0;
    let radii = geomspace(1.5, rmax, n_scales);
    let out: Vec<f64> = radii
        .par_iter()
        .map(|&r| {
            let s = (0.12 * r).max(0.6);
            let big_r = (r + 4.0 * s).ceil() as usize;
            let n = 2 * big_r + 1;
            let mut rim = Grid::new(n, n);
            let mut hole = Grid::new(n, n);
            let hr = (r - 2.0 * s).max(0.6 * r);
            for y in 0..n {
                for x in 0..n {
                    let rho = ((x as f64 - big_r as f64).powi(2)
                        + (y as f64 - big_r as f64).powi(2))
                    .sqrt();
                    rim.set(x, y, (-0.5 * ((rho - r) / s).powi(2)).exp());
                    hole.set(x, y, if rho < hr { 1.0 } else { 0.0 });
                }
            }
            let rs: f64 = rim.data.iter().sum();
            let hs: f64 = hole.data.iter().sum::<f64>().max(1.0);
            let mut k = rim.zip_map(&hole, |a, b| a / rs - b / hs);
            let kn = k.data.iter().map(|v| v * v).sum::<f64>().sqrt();
            k = k.map(|v| v / kn);
            if z.w <= 2 * big_r || z.h <= 2 * big_r {
                return 0.0;
            }
            let bp = z.zip_map(&gaussian_filter(&z, 1.5 * r, Mode::Reflect), |a, b| a - b);
            let full = fftconvolve_same(&bp, &k);
            let resp = full.crop(big_r, big_r, z.w - big_r, z.h - big_r);
            let size = 3usize.max((1.2 * r) as usize);
            let mx = maximum_filter(&resp, size, Mode::Reflect);
            let mut vals: Vec<f64> = resp
                .data
                .iter()
                .zip(&mx.data)
                .filter(|(a, b)| *a == *b && **a > 0.0)
                .map(|p| *p.0)
                .collect();
            if vals.is_empty() {
                return 0.0;
            }
            vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let nkeep = 5usize.max(
                (0.3 * resp.data.len() as f64 / (std::f64::consts::PI * r * r * 4.0)) as usize,
            );
            let top = &vals[..nkeep.min(vals.len())];
            let med = median(&resp.data);
            let dev: Vec<f64> = resp.data.iter().map(|v| (v - med).abs()).collect();
            let mad = median(&dev) + 1e-12;
            (top.iter().sum::<f64>() / top.len() as f64 - med) / mad
        })
        .collect();
    let i = argmax(&out);
    let mut lr = radii[i].ln();
    if i > 0 && i + 1 < n_scales {
        let (a, b, c) = (out[i - 1], out[i], out[i + 1]);
        let den = a - 2.0 * b + c;
        if den < 0.0 {
            lr += 0.5 * (a - c) / den * (radii[1].ln() - radii[0].ln());
        }
    }
    let prom = out[i] / median(&out).max(1e-12);
    (2.0 * lr.exp() * nm_per_px, prom)
}
