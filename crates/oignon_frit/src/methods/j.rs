//! Method J (port of `afmdb/ringmethods/j.py`, inference only): a two-stage classifier trained on simulated
//! images.
//!
//! 1. pixel features ([`features`]) at the pixels of [`candidate_mask`], the pixel classifier → probability map;
//! 2. local maxima of the blurred map as markers of a watershed of the image; per peak the ridge circle of
//!    c.py's `_Basin` (diameter) and the azimuthal profile radius ([`profile_radius`]);
//! 3. the candidate classifier on 24 candidate features + the 65 pixel features of the peak → `score`;
//!    accept `score ≥ p_accept`, then drop duplicates (centre distance < 0.6·r) in score order.
//!
//! The model (`j_model.npz` of afmdb) is embedded as `j_model.bin` (`tools/export_j_model.py`).

mod features;
mod model;

pub use features::{candidate_mask, feature_names, features, FeatureMaps, N_FEATURES};
pub use model::{model, JModel, TreeModel};

use crate::core::basin::{Basin, BasinOptions};
use crate::core::preprocess::{preprocess as pre, SigmaKind};
use crate::grid::{Grid, Labels, Mode};
use crate::ndimage::gaussian::gaussian_filter;
use crate::ndimage::rank::{rank_square_cval, uniform_filter};
use crate::ndimage::spline::{linear_at, Spline};
use crate::ndimage::watershed::watershed;
use crate::stats::{arange, linspace, round_half_even};
use crate::types::{Detection, MethodResult, Rejected};
use rayon::prelude::*;

/// Settings (`RingParams` of j.py, same defaults; `model_path` dropped: the model is embedded). Lengths in nm.
#[derive(Clone, Debug)]
pub struct Params {
    /// range of centre-line diameters searched
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    /// Gaussian σ of the preprocessing (as method C)
    pub smooth_nm: f64,
    pub flatten_rows: bool,
    /// lower bound of the probability maxima taken as candidates (with the candidate classifier)
    pub p_cand: f64,
    /// lower bound of the accepted candidate probability
    pub p_accept: f64,
    /// lower bound of the maxima without a candidate classifier (unused: the embedded model has one)
    pub p_peak: f64,
    /// without a candidate classifier: probability needed to accept a failed ridge fit (unused, as `p_peak`)
    pub p_nofit: f64,
    /// blur of the probability map [px]
    pub peak_blur_px: f64,
    pub n_rays: usize,
    pub rim_rel_frac: f64,
    /// upper bound of ridge-circle residual / radius (above: fit failed)
    pub max_resid_frac: f64,
    /// lower bound of the fraction of directions with a ridge (below: fit failed)
    pub min_completeness: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            flatten_rows: true,
            p_cand: 0.2,
            p_accept: 0.4,
            p_peak: 0.5,
            p_nofit: 0.85,
            peak_blur_px: 0.7,
            n_rays: 72,
            rim_rel_frac: 0.4,
            max_resid_frac: 0.25,
            min_completeness: 0.4,
        }
    }
}

/// `j.preprocess` → (smoothed image, σ).
pub fn preprocess(z: &Grid, nm_per_px: f64, p: &Params) -> (Grid, f64) {
    pre(
        z,
        nm_per_px,
        p.smooth_nm,
        p.flatten_rows,
        SigmaKind::Smoothed,
    )
}

/// j.py `RING_FEATURES`: 24 candidate features, then `px_<name>` of the 65 pixel features.
pub fn ring_feature_names() -> Vec<String> {
    let mut n: Vec<String> = RING_COLS.iter().map(|s| s.to_string()).collect();
    n.extend(feature_names().into_iter().map(|s| format!("px_{s}")));
    n
}

const RING_COLS: [&str; 24] = [
    "prob",
    "prob_mean3",
    "fit_ok",
    "r_px",
    "d_nm",
    "completeness",
    "resid_frac",
    "axis_ratio",
    "tri",
    "rim_cv",
    "contrast_s",
    "rim_contrast_s",
    "contrast_nm",
    "rim_contrast_nm",
    "rim_h_nm",
    "dip_nm",
    "prof_ratio",
    "outer_ratio",
    "n_inside",
    "max_p_inside",
    "on_rims",
    "p_on_circle",
    "n_neigh",
    "mean_p_neigh",
];
const N_RING_FEATURES: usize = RING_COLS.len() + N_FEATURES;

/// numpy's pairwise summation (`np.sum` / `np.mean` of a contiguous 1-D array).
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let full = n - n % 8;
        let mut i = 8;
        while i < full {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[full..] {
            res += v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// j.py `profile_radius`: radius [px] of the first clearly high peak of the azimuthally averaged radial profile
/// around (x, y) (parabolic interpolation). Independent of the classifier and the basin; ring tune's centre fit
/// uses it too. `n_rays` is 48 in j.py's default.
pub fn profile_radius(zs: &Grid, x: f64, y: f64, r_max: f64, n_rays: usize) -> Option<f64> {
    let th = linspace(0.0, 2.0 * std::f64::consts::PI, n_rays, false);
    let dr = 0.25;
    let rs = arange(0.0, 1.3 * r_max + 2.0, dr);
    let m = rs.len();
    if m < 3 {
        return None;
    }
    let mut sum = vec![0.0; m];
    let mut first = Vec::with_capacity(n_rays);
    for &t in &th {
        let (s, c) = (t.sin(), t.cos());
        for (j, &r) in rs.iter().enumerate() {
            let v = linear_at(zs, x + r * c, y + r * s, Mode::Nearest);
            if j == 0 {
                first.push(v);
            }
            sum[j] += v;
        }
    }
    let c0 = np_mean(&first);
    let prof: Vec<f64> = sum.iter().map(|&s| s / n_rays as f64 - c0).collect();
    let j_lo = (round_half_even(0.6 / dr) as usize).max(1);
    let peaks: Vec<usize> = (j_lo..m - 1)
        .filter(|&j| prof[j] >= prof[j - 1] && prof[j] > prof[j + 1])
        .collect();
    if peaks.is_empty() {
        return None;
    }
    let top = peaks
        .iter()
        .map(|&j| prof[j])
        .fold(f64::NEG_INFINITY, f64::max);
    if top <= 0.0 {
        return None;
    }
    let j = *peaks.iter().find(|&&j| prof[j] >= 0.5 * top)?;
    let den = prof[j - 1] - 2.0 * prof[j] + prof[j + 1];
    let dj = if den < 0.0 {
        0.5 * (prof[j - 1] - prof[j + 1]) / den
    } else {
        0.0
    };
    Some(rs[j] + dj.clamp(-0.5, 0.5) * dr)
}

/// A ring of method J with the fields of j.py's `Ring` that [`Detection`] does not carry.
#[derive(Clone, Debug)]
pub struct JRing {
    pub det: Detection,
    /// pixel probability at the peak (blurred map)
    pub prob: f64,
    /// the ridge circle fit succeeded (else the diameter is the profile radius)
    pub fit_ok: bool,
    pub d_center_profile_nm: Option<f64>,
}

/// Everything `detect_rings` returns, in j.py's form.
#[derive(Clone, Debug)]
pub struct JResult {
    pub rings: Vec<JRing>,
    /// (ring if measured, seed position (x, y), reason)
    pub rejected: Vec<(Option<JRing>, (f64, f64), String)>,
    pub sigma_nm: f64,
    /// probability map of the pixel classifier
    pub prob: Grid,
}

/// One candidate (j.py `_Cand`): ring, candidate features (the context part filled by [`context`]),
/// pixel features of the peak, outer radius [px].
struct Cand {
    ring: JRing,
    feat: [f64; 24],
    px: Vec<f32>,
    r_out: f64,
}

const F_PROB: usize = 0;
const F_R_PX: usize = 3;

/// j.py `probability_map`.
pub fn probability_map(zs: &Grid, maps: &FeatureMaps, nm_per_px: f64, m: &TreeModel) -> Grid {
    let mask = candidate_mask(zs, nm_per_px);
    let idx: Vec<usize> = (0..mask.data.len()).filter(|&i| mask.data[i]).collect();
    let mut p = Grid::new(zs.w, zs.h);
    let probs: Vec<f64> = idx
        .par_chunks(256)
        .flat_map_iter(|ch| {
            let mut row = vec![0.0f32; N_FEATURES];
            ch.iter()
                .map(|&i| {
                    maps.row(zs, i % zs.w, i / zs.w, &mut row);
                    m.predict_proba(&row)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for (&i, &v) in idx.iter().zip(&probs) {
        p.data[i] = v;
    }
    p
}

enum PeakOut {
    Cand(Box<Cand>),
    Rej(Option<JRing>, (f64, f64), String),
}

/// j.py `candidates`: one measured candidate per probability maximum (≥ `p_min`), and the probability map.
fn candidates(
    zs: &Grid,
    sigma: f64,
    f: f64,
    jm: &JModel,
    p: &Params,
    p_min: f64,
    rejected: &mut Vec<(Option<JRing>, (f64, f64), String)>,
) -> (Vec<Cand>, Grid, Grid) {
    let r_min = (p.d_min_nm / 2.0 / f).max(1.0);
    let r_max = (p.d_max_nm / 2.0 / f).max(r_min);
    let maps = FeatureMaps::new(zs, sigma, f);
    let prob = probability_map(zs, &maps, f, &jm.pixel);
    let pb = if p.peak_blur_px > 0.0 {
        gaussian_filter(&prob, p.peak_blur_px, Mode::Constant)
    } else {
        prob.clone()
    };
    let mx = rank_square_cval(&pb, 3, true, Mode::Constant, 0.0);
    let (rows, cols) = (zs.h, zs.w);
    let mut peaks: Vec<usize> = (0..pb.data.len())
        .filter(|&i| pb.data[i] == mx.data[i] && pb.data[i] >= p_min)
        .collect();
    // np.argsort(-Pb[ys, xs], kind="stable")
    peaks.sort_by(|&a, &b| pb.data[b].partial_cmp(&pb.data[a]).unwrap());
    if peaks.is_empty() {
        return (vec![], prob, pb);
    }
    let mut markers = Labels::new(cols, rows);
    for (k, &i) in peaks.iter().enumerate() {
        markers.data[i] = k as u32 + 1;
    }
    let labels = watershed(zs, &markers);
    let coef = Spline::from_filtered(zs, Mode::Nearest);
    let m3 = uniform_filter(&pb, 3, Mode::Constant);
    // pixel features of the peaks (j.py computes them on the peak mask in row-major order; same values)
    let pxf = maps.rows(zs, &peaks);

    let outs: Vec<PeakOut> = peaks
        .par_iter()
        .enumerate()
        .map(|(k0, &i)| {
            let (xx, yy) = (i % cols, i / cols);
            let (y0, y1, x0, x1) = (
                yy.saturating_sub(1),
                (yy + 2).min(rows),
                xx.saturating_sub(1),
                (xx + 2).min(cols),
            );
            let mut wv = vec![];
            let mut wx = vec![];
            let mut wy = vec![];
            for y in y0..y1 {
                for x in x0..x1 {
                    let w = pb.get(x, y);
                    wv.push(w);
                    wx.push(w * x as f64);
                    wy.push(w * y as f64);
                }
            }
            let ws = np_sum(&wv);
            let (cx, cy) = (np_sum(&wx) / ws, np_sum(&wy) / ws);
            let prob_k = pb.get(xx, yy);
            let basin = Basin::new(
                zs,
                &coef,
                &labels,
                k0 as u32 + 1,
                sigma,
                r_min,
                r_max,
                p.n_rays,
                p.rim_rel_frac,
                BasinOptions {
                    min_top: 0.0,
                    ..Default::default()
                },
            );
            let (mut fit, mut why) = match basin.refine(cx, cy) {
                Ok(fit) => (Some(fit), None),
                Err(w) => (None, Some(w.to_string())),
            };
            let rp = profile_radius(zs, cx, cy, r_max, 48);
            if let Some(ft) = &fit {
                if ft.resid > p.max_resid_frac * ft.r || ft.completeness < p.min_completeness {
                    why = Some(format!(
                        "稜線の円が悪い (残差/半径 {:.2}, 完全さ {:.2})",
                        ft.resid / ft.r,
                        ft.completeness
                    ));
                    fit = None;
                }
            }
            let nan = f64::NAN;
            let mut feat = [nan; 24];
            let (mut ring, r_out) = if let Some(ft) = &fit {
                let r_out = ft.r_outer.unwrap_or(ft.r);
                let det = Detection {
                    x_px: ft.cx,
                    y_px: ft.cy,
                    d_center_nm: 2.0 * ft.r * f,
                    d_outer_nm: ft.r_outer.map(|v| 2.0 * v * f),
                    d_inner_nm: ft.r_inner.map(|v| 2.0 * v * f),
                    rim_height_nm: ft.rim - ft.bg,
                    dip_nm: ft.rim - ft.center,
                    axis_ratio: ft.axis_ratio,
                    completeness: ft.completeness,
                    resid_nm: ft.resid * f,
                    score: prob_k,
                    at_edge: false,
                };
                let truthy = |v: Option<f64>| v.filter(|&x| x != 0.0);
                feat[2] = 1.0; // fit_ok
                let vals = [
                    ft.completeness,
                    ft.resid / ft.r,
                    ft.axis_ratio,
                    ft.tri,
                    ft.rim_cv,
                    ft.contrast / sigma,
                    ft.rim_contrast / sigma,
                    ft.contrast,
                    ft.rim_contrast,
                    ft.rim - ft.bg,
                    ft.rim - ft.center,
                    truthy(rp).map_or(nan, |v| v / ft.r),
                    truthy(ft.r_outer).map_or(nan, |v| v / ft.r),
                ];
                feat[5..18].copy_from_slice(&vals);
                let ring = JRing {
                    det,
                    prob: prob_k,
                    fit_ok: true,
                    d_center_profile_nm: rp.map(|v| 2.0 * v * f),
                };
                (ring, r_out)
            } else if let Some(rpv) = rp {
                let det = Detection {
                    x_px: cx,
                    y_px: cy,
                    d_center_nm: 2.0 * rpv * f,
                    d_outer_nm: None,
                    d_inner_nm: None,
                    rim_height_nm: 0.0,
                    dip_nm: 0.0,
                    axis_ratio: 1.0,
                    completeness: 0.0,
                    resid_nm: 0.0,
                    score: prob_k,
                    at_edge: false,
                };
                feat[2] = 0.0;
                feat[16] = 1.0; // prof_ratio
                let ring = JRing {
                    det,
                    prob: prob_k,
                    fit_ok: false,
                    d_center_profile_nm: Some(2.0 * rpv * f),
                };
                (ring, rpv)
            } else {
                return PeakOut::Rej(
                    None,
                    (cx, cy),
                    why.unwrap_or_else(|| "方位平均の山が無い".to_string()),
                );
            };
            let g = &mut ring.det;
            g.at_edge = g.x_px - r_out < 0.0
                || g.y_px - r_out < 0.0
                || g.x_px + r_out > (cols - 1) as f64
                || g.y_px + r_out > (rows - 1) as f64;
            if !(p.d_min_nm * 0.9 <= g.d_center_nm && g.d_center_nm <= p.d_max_nm * 1.05) {
                let why = format!("直径 {:.1} nm が範囲外", g.d_center_nm);
                return PeakOut::Rej(Some(ring), (cx, cy), why);
            }
            feat[F_PROB] = prob_k;
            feat[1] = m3.get(xx, yy);
            feat[F_R_PX] = g.d_center_nm / 2.0 / f;
            feat[4] = g.d_center_nm;
            let px = pxf[k0 * N_FEATURES..(k0 + 1) * N_FEATURES].to_vec();
            PeakOut::Cand(Box::new(Cand {
                ring,
                feat,
                px,
                r_out,
            }))
        })
        .collect();
    let mut out = vec![];
    for o in outs {
        match o {
            PeakOut::Cand(c) => out.push(*c),
            PeakOut::Rej(g, xy, why) => rejected.push((g, xy, why)),
        }
    }
    context(&mut out, &pb);
    (out, prob, pb)
}

/// j.py `_context`: candidates inside, fraction of the circle on the rims of smaller candidates, probability on
/// the circle, neighbours.
fn context(cands: &mut [Cand], pb: &Grid) {
    if cands.is_empty() {
        return;
    }
    let xy: Vec<(f64, f64)> = cands
        .iter()
        .map(|c| (c.ring.det.x_px, c.ring.det.y_px))
        .collect();
    let r: Vec<f64> = cands.iter().map(|c| c.feat[F_R_PX]).collect();
    let ro: Vec<f64> = cands.iter().map(|c| c.r_out.max(c.feat[F_R_PX])).collect();
    let pr: Vec<f64> = cands.iter().map(|c| c.ring.prob).collect();
    let th = linspace(0.0, 2.0 * std::f64::consts::PI, 36, false);
    let n = cands.len();
    let ctx: Vec<[f64; 6]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let big_r = r[i];
            let dist: Vec<f64> = (0..n)
                .map(|k| (xy[k].0 - xy[i].0).hypot(xy[k].1 - xy[i].1))
                .collect();
            let inside: Vec<usize> = (0..n)
                .filter(|&k| k != i && dist[k] < 0.8 * big_r && r[k] < 0.75 * big_r)
                .collect();
            let neigh: Vec<usize> = (0..n)
                .filter(|&k| k != i && dist[k] < 2.5 * big_r)
                .collect();
            let sm: Vec<usize> = (0..n)
                .filter(|&k| k != i && r[k] < 0.75 * big_r && dist[k] < big_r + ro[k] + 1.0)
                .collect();
            let px: Vec<f64> = th.iter().map(|&t| xy[i].0 + big_r * t.cos()).collect();
            let py: Vec<f64> = th.iter().map(|&t| xy[i].1 + big_r * t.sin()).collect();
            let on = if sm.is_empty() {
                0.0
            } else {
                let hit = (0..th.len())
                    .filter(|&a| {
                        sm.iter()
                            .any(|&k| (px[a] - xy[k].0).hypot(py[a] - xy[k].1) < ro[k] + 1.0)
                    })
                    .count();
                hit as f64 / th.len() as f64
            };
            let pc: Vec<f64> = (0..th.len())
                .map(|a| linear_at(pb, px[a], py[a], Mode::Constant))
                .collect();
            let max_in = inside
                .iter()
                .map(|&k| pr[k])
                .fold(f64::NEG_INFINITY, f64::max);
            let pn: Vec<f64> = neigh.iter().map(|&k| pr[k]).collect();
            [
                inside.len() as f64,
                if inside.is_empty() { 0.0 } else { max_in },
                on,
                np_mean(&pc),
                neigh.len() as f64,
                if neigh.is_empty() { 0.0 } else { np_mean(&pn) },
            ]
        })
        .collect();
    for (c, v) in cands.iter_mut().zip(ctx) {
        c.feat[18..24].copy_from_slice(&v);
    }
}

/// j.py `ring_matrix`: one float32 row of the 89 candidate features.
fn ring_row(c: &Cand) -> Vec<f32> {
    let mut row: Vec<f32> = c.feat.iter().map(|&v| v as f32).collect();
    row.extend_from_slice(&c.px);
    debug_assert_eq!(row.len(), N_RING_FEATURES);
    row
}

/// j.py `detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)` with all of its output.
pub fn detect_full(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> JResult {
    let f = nm_per_px;
    assert!(f > 0.0, "nm_per_px が正でない");
    let sigma = sigma.max(1e-6);
    let jm = model();
    let mut rejected = vec![];
    let (mut cands, prob, _pb) = candidates(zs, sigma, f, jm, p, p.p_cand, &mut rejected);
    let q: Vec<f64> = cands
        .par_iter()
        .map(|c| jm.ring.predict_proba(&ring_row(c)))
        .collect();
    let mut acc: Vec<JRing> = vec![];
    for (c, &qi) in cands.iter_mut().zip(&q) {
        c.ring.det.score = qi;
        if qi >= p.p_accept {
            acc.push(c.ring.clone());
        } else {
            let xy = (c.ring.det.x_px, c.ring.det.y_px);
            rejected.push((
                Some(c.ring.clone()),
                xy,
                format!("候補の確率 {qi:.2} < {}", p.p_accept),
            ));
        }
    }
    acc.sort_by(|a, b| b.det.score.partial_cmp(&a.det.score).unwrap());
    let mut kept: Vec<JRing> = vec![];
    for g in acc {
        let rg = g.det.d_center_nm / 2.0 / f;
        let dup = kept.iter().any(|k| {
            (g.det.x_px - k.det.x_px).hypot(g.det.y_px - k.det.y_px)
                < 0.6 * rg.max(k.det.d_center_nm / 2.0 / f)
        });
        if dup {
            let xy = (g.det.x_px, g.det.y_px);
            rejected.push((Some(g), xy, "重複".to_string()));
        } else {
            kept.push(g);
        }
    }
    kept.sort_by(|a, b| {
        (a.det.y_px, a.det.x_px)
            .partial_cmp(&(b.det.y_px, b.det.x_px))
            .unwrap()
    });
    JResult {
        rings: kept,
        rejected,
        sigma_nm: sigma,
        prob,
    }
}

/// `j.detect_rings(zs, nm_per_px, params, preprocessed=True, sigma_nm=sigma)`.
pub fn detect(zs: &Grid, sigma: f64, nm_per_px: f64, p: &Params) -> MethodResult {
    let r = detect_full(zs, sigma, nm_per_px, p);
    MethodResult {
        rings: r.rings.into_iter().map(|g| g.det).collect(),
        rejected: r
            .rejected
            .into_iter()
            .map(|(g, (x, y), reason)| Rejected {
                ring: g.map(|g| g.det),
                x_px: x,
                y_px: y,
                reason,
            })
            .collect(),
        sigma_nm: r.sigma_nm,
        warnings: vec![],
    }
}
