#![allow(clippy::type_complexity)]
//! The pick stage: run the methods on one front end, merge their detections into candidates, and compute the
//! method-independent features (rings.py `run_methods`, `match_detections`, `_merge`, `channel_evidence`,
//! `ring_features`, `rescore_features`, the lateral scale of `_detect_scaled`).

use crate::core::evidence::{grad_ncc, ring_contrast};
use crate::front::{self, Channel, Dir, Front, FrontParams};
use crate::grid::{Grid, Mode};
use crate::methods::{a, b, c, d, e, f as mf, h, j};
use crate::ndimage::gaussian::gaussian_filter;
use crate::ndimage::spline::linear_at;
use crate::spatial::PointIndex;
use crate::stats::{median, percentile};
use crate::types::{at_edge, Candidate, Detection, Method, MethodResult};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// How to scale lateral lengths before detection (rings.py `RingParams.scale`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Scale {
    /// detect at the image's own scale
    None,
    /// estimate the typical ring diameter from the image and scale when the rings are much larger than ~9 nm
    Auto,
    /// scale lateral lengths by `1/k`
    Fixed(f64),
}

/// Settings of the pick stage.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PickParams {
    pub methods: Vec<Method>,
    pub scale: Scale,
    /// diameter range searched (rim centre line), nm. When scaled and left at 6–40, the range becomes 6k–40k.
    pub d_min_nm: f64,
    pub d_max_nm: f64,
    pub smooth_nm: f64,
    pub match_frac: f64,
    pub max_radius_ratio: f64,
    /// methods also run on the unaveraged Retrace when Trace and Retrace were fused
    pub dual_input: Vec<Method>,
    pub n_rays: usize,
}

impl Default for PickParams {
    fn default() -> Self {
        Self {
            methods: Method::ALL.to_vec(),
            scale: Scale::None,
            d_min_nm: 6.0,
            d_max_nm: 40.0,
            smooth_nm: 1.0,
            match_frac: 0.5,
            max_radius_ratio: 1.6,
            dual_input: vec![Method::A, Method::D],
            n_rays: 48,
        }
    }
}

/// Progress of [`pick`] for the UI.
#[derive(Clone, Debug)]
pub enum Progress {
    Stage(String),
    MethodStarted(Method),
    MethodDone {
        method: Method,
        n: usize,
        seconds: f64,
    },
}

/// Output of [`pick`]. Pixel coordinates refer to the (square-pixel) front-end image `zs`.
#[derive(Clone, Debug)]
pub struct PickResult {
    pub candidates: Vec<Candidate>,
    /// one row per candidate, columns [`PickResult::feature_names`]
    pub features: Vec<Vec<f64>>,
    pub feature_names: Vec<String>,
    pub methods: Vec<Method>,
    /// detections per method (lengths in real nm)
    pub per_method: Vec<(Method, MethodResult, f64)>,
    /// smoothed fused height (nm) on which the candidates were measured
    pub zs: Grid,
    pub sigma: f64,
    /// real nm per (square) pixel of `zs`
    pub nm_per_px: f64,
    /// lateral scale k used (1 = none)
    pub lateral_scale: f64,
    /// σ (px) of the smoothing applied to `zs`
    pub psf_px: f64,
    pub warnings: Vec<String>,
    pub seconds_front: f64,
}

/// Scales below this are treated as 1 (rings.py `MIN_SCALE`).
pub const MIN_SCALE: f64 = 1.5;

fn report(progress: Option<&(dyn Fn(Progress) + Sync)>, p: Progress) {
    if let Some(f) = progress {
        f(p);
    }
}

/// Run every selected method, merge the detections, and compute the features. Nothing is accepted or rejected.
pub fn pick(
    channels: &[Channel],
    nm_per_px: (f64, f64),
    p: &PickParams,
    progress: Option<&(dyn Fn(Progress) + Sync)>,
    cancel: &AtomicBool,
) -> Result<PickResult, String> {
    if channels.is_empty() {
        return Err("no channel".into());
    }
    let f0 = (nm_per_px.0 * nm_per_px.1).sqrt();
    let (k, note) = match p.scale {
        Scale::None => (1.0, String::new()),
        Scale::Fixed(k) => (if k < MIN_SCALE { 1.0 } else { k }, String::new()),
        Scale::Auto => {
            report(progress, Progress::Stage("estimating the ring size".into()));
            front::lateral_scale_auto(&first_height(channels).image, f0)
        }
    };
    if k == 1.0 {
        let mut r = pick_unscaled(channels, nm_per_px, p, progress, cancel)?;
        if !note.is_empty() {
            r.warnings.push(note);
        }
        return Ok(r);
    }
    let mut ps = p.clone();
    let base = PickParams::default();
    if p.d_min_nm != base.d_min_nm {
        ps.d_min_nm = p.d_min_nm / k;
    }
    if p.d_max_nm != base.d_max_nm {
        ps.d_max_nm = p.d_max_nm / k;
    }
    let mut r = pick_unscaled(
        channels,
        (nm_per_px.0 / k, nm_per_px.1 / k),
        &ps,
        progress,
        cancel,
    )?;
    rescale(&mut r, k);
    r.warnings.push(format!("lateral scale ×{k:.2} ({note})"));
    Ok(r)
}

fn first_height(channels: &[Channel]) -> &Channel {
    channels
        .iter()
        .find(|c| !c.label.contains("Error") && !c.label.contains("Sensor"))
        .unwrap_or(&channels[0])
}

fn rescale(r: &mut PickResult, k: f64) {
    r.nm_per_px *= k;
    r.lateral_scale = k;
    let det = |d: &mut Detection| {
        d.d_center_nm *= k;
        d.d_outer_nm = d.d_outer_nm.map(|v| v * k);
        d.d_inner_nm = d.d_inner_nm.map(|v| v * k);
        d.resid_nm *= k;
    };
    for (_, mr, _) in r.per_method.iter_mut() {
        mr.rings.iter_mut().for_each(det);
    }
    for c in r.candidates.iter_mut() {
        c.x_nm *= k;
        c.y_nm *= k;
        c.d_center_nm *= k;
        c.d_outer_nm = c.d_outer_nm.map(|v| v * k);
        c.d_inner_nm = c.d_inner_nm.map(|v| v * k);
        c.d_center_spread_nm *= k;
        c.resid_nm *= k;
        for v in c.d_center_by.iter_mut() {
            v.1 *= k;
        }
        for v in c.d_outer_by.iter_mut() {
            v.1 = v.1.map(|x| x * k);
        }
    }
}

fn pick_unscaled(
    channels: &[Channel],
    nm_per_px: (f64, f64),
    p: &PickParams,
    progress: Option<&(dyn Fn(Progress) + Sync)>,
    cancel: &AtomicBool,
) -> Result<PickResult, String> {
    report(progress, Progress::Stage("front end".into()));
    let t0 = Instant::now();
    let fp = FrontParams {
        d_min_nm: p.d_min_nm,
        d_max_nm: p.d_max_nm,
        smooth_nm: p.smooth_nm,
        ..FrontParams::default()
    };
    let fe = front::prepare(channels, nm_per_px, &fp)?;
    let seconds_front = t0.elapsed().as_secs_f64();
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let per_method = run_methods(&fe, p, progress, cancel)?;
    report(progress, Progress::Stage("merging".into()));
    let f = fe.nm_per_px;
    let mut warnings = fe.warnings.clone();
    for (m, r, _) in &per_method {
        warnings.extend(r.warnings.iter().map(|w| format!("{m}: {w}")));
    }
    let groups = match_detections(&per_method, f, p.match_frac, p.max_radius_ratio);
    let mut candidates: Vec<Candidate> = groups
        .iter()
        .enumerate()
        .map(|(i, g)| merge(g, f, fe.zs.w, fe.zs.h, i))
        .collect();
    candidates.par_iter_mut().for_each(|c| {
        let r = c.d_center_nm / 2.0 / f;
        let ro = c.d_outer_nm.map(|v| v / 2.0 / f);
        let (g, a, b) = channel_evidence(&fe, c.x_px, c.y_px, r, ro);
        c.grad_ncc = Some(g);
        c.contrast_trace_nm = a;
        c.contrast_retrace_nm = b;
    });
    report(progress, Progress::Stage("features".into()));
    let features = rescore_features(&candidates, &fe, &p.methods, p.n_rays);
    let feature_names = rescore_feature_names(&p.methods);
    Ok(PickResult {
        candidates,
        features,
        feature_names,
        methods: p.methods.clone(),
        per_method,
        zs: fe.zs.clone(),
        sigma: fe.sigma.max(1e-6),
        nm_per_px: f,
        lateral_scale: 1.0,
        psf_px: fe.s_px,
        warnings,
        seconds_front,
    })
}

/// One method on the front end, as rings.py `_run_one` runs it. `img` is the image for the methods that take
/// one (the fused height, or the unaveraged Retrace for the dual input), `sigma_ratio` the σ correction.
pub fn run_one(
    m: Method,
    fe: &Front,
    img: &Grid,
    sigma_ratio: f64,
    d_min_nm: f64,
    d_max_nm: f64,
) -> MethodResult {
    let f = fe.nm_per_px;
    match m {
        Method::A => {
            let mp = a::Params {
                d_min_nm,
                d_max_nm,
                ..a::Params::default()
            };
            let (zs, s) = a::preprocess(img, f, &mp);
            a::detect(&zs, s * sigma_ratio, f, &mp)
        }
        Method::C => {
            let mp = c::Params {
                d_min_nm,
                d_max_nm,
                ..c::Params::default()
            };
            let (zs, s) = c::preprocess(img, f, &mp);
            c::detect(&zs, s * sigma_ratio, f, &mp)
        }
        Method::D => {
            let mp = d::Params {
                d_min_nm,
                d_max_nm,
                ..d::Params::default()
            };
            let (zs, s) = d::preprocess(img, f, &mp);
            d::detect(&zs, s * sigma_ratio, f, &mp)
        }
        Method::E => {
            let mp = e::Params {
                d_min_nm,
                d_max_nm,
                ..e::Params::default()
            };
            let (zs, s) = e::preprocess(img, f, &mp);
            e::detect(&zs, s * sigma_ratio, f, &mp)
        }
        Method::J => {
            let mp = j::Params {
                d_min_nm,
                d_max_nm,
                ..j::Params::default()
            };
            let (zs, s) = j::preprocess(img, f, &mp);
            j::detect(&zs, s * sigma_ratio, f, &mp)
        }
        Method::B => b::detect(
            img,
            f,
            &b::Params {
                d_min_nm,
                d_max_nm,
                ..b::Params::default()
            },
        ),
        Method::F => mf::detect_prepared(
            fe,
            &mf::Params {
                d_min_nm,
                d_max_nm,
                ..mf::Params::default()
            },
        ),
        Method::H => h::detect_prepared(
            fe,
            &h::Params {
                d_min_nm,
                d_max_nm,
                ..h::Params::default()
            },
        ),
    }
}

fn takes_image(m: Method) -> bool {
    !matches!(m, Method::F | Method::H)
}

/// Run the methods (in parallel); the dual-input methods also run on the unaveraged Retrace and their
/// Retrace-only rings are added (`_union`).
pub fn run_methods(
    fe: &Front,
    p: &PickParams,
    progress: Option<&(dyn Fn(Progress) + Sync)>,
    cancel: &AtomicBool,
) -> Result<Vec<(Method, MethodResult, f64)>, String> {
    let single = if fe.dirs.len() >= 2 {
        fe.aligned_dir(Dir::Retrace)
    } else {
        None
    };
    let mut jobs: Vec<(Method, bool)> = p.methods.iter().map(|&m| (m, false)).collect();
    if single.is_some() {
        jobs.extend(
            p.methods
                .iter()
                .filter(|m| p.dual_input.contains(m) && takes_image(**m))
                .map(|&m| (m, true)),
        );
    }
    // slow methods first
    let cost = |m: Method| match m {
        Method::E => 5.0,
        Method::H | Method::F => 4.0,
        Method::B => 3.0,
        Method::J => 2.5,
        Method::D => 2.0,
        _ => 1.0,
    };
    jobs.sort_by(|x, y| cost(y.0).partial_cmp(&cost(x.0)).unwrap());
    let results: Vec<((Method, bool), Option<(MethodResult, f64)>)> = jobs
        .par_iter()
        .map(|&(m, is_single)| {
            if cancel.load(Ordering::Relaxed) {
                return ((m, is_single), None);
            }
            if !is_single {
                report(progress, Progress::MethodStarted(m));
            }
            let t = Instant::now();
            let r = if is_single {
                run_one(m, fe, single.unwrap(), 1.0, p.d_min_nm, p.d_max_nm)
            } else {
                run_one(m, fe, &fe.fused, fe.sigma_ratio, p.d_min_nm, p.d_max_nm)
            };
            ((m, is_single), Some((r, t.elapsed().as_secs_f64())))
        })
        .collect();
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let mut out = vec![];
    for &m in &p.methods {
        let (mut r, mut secs) = results
            .iter()
            .find(|x| x.0 == (m, false))
            .and_then(|x| x.1.clone())
            .unwrap();
        if let Some((r2, s2)) = results
            .iter()
            .find(|x| x.0 == (m, true))
            .and_then(|x| x.1.clone())
        {
            r = union(r, &r2, fe.nm_per_px);
            secs += s2;
        }
        report(
            progress,
            Progress::MethodDone {
                method: m,
                n: r.rings.len(),
                seconds: secs,
            },
        );
        out.push((m, r, secs));
    }
    Ok(out)
}

/// Add the rings found only on the unaveraged Retrace (`_union`).
fn union(mut fused: MethodResult, single: &MethodResult, f: f64) -> MethodResult {
    let mut extra = vec![];
    for g in &single.rings {
        let rg = g.r_px(f);
        if fused
            .rings
            .iter()
            .all(|k| (g.x_px - k.x_px).hypot(g.y_px - k.y_px) >= 0.5 * rg.max(k.r_px(f)))
        {
            extra.push(g.clone());
        }
    }
    if !extra.is_empty() {
        fused.warnings.push(format!(
            "added {} ring(s) found on the Retrace alone (dual input)",
            extra.len()
        ));
    }
    fused.rings.extend(extra);
    fused
}

/// Group the detections of the methods that describe the same ring (at most one per method): pairs closer than
/// `match_frac·max(r)` with radius ratio ≤ `max_radius_ratio`, joined greedily nearest first.
pub fn match_detections(
    dets: &[(Method, MethodResult, f64)],
    f: f64,
    match_frac: f64,
    max_radius_ratio: f64,
) -> Vec<Vec<(Method, Detection)>> {
    let mut items: Vec<(Method, Detection)> = vec![];
    for (m, r, _) in dets {
        for g in &r.rings {
            items.push((*m, g.clone()));
        }
    }
    let n = items.len();
    if n == 0 {
        return vec![];
    }
    let xy: Vec<(f64, f64)> = items.iter().map(|d| (d.1.x_px, d.1.y_px)).collect();
    let r: Vec<f64> = items.iter().map(|d| d.1.r_px(f)).collect();
    let rmax = r.iter().cloned().fold(0.0, f64::max);
    let idx = PointIndex::new(xy.clone(), match_frac * rmax + 1e-9);
    let mut pairs = vec![];
    for (i, jx) in idx.pairs(match_frac * rmax + 1e-9) {
        if items[i].0 == items[jx].0 {
            continue;
        }
        let dist = (xy[i].0 - xy[jx].0).hypot(xy[i].1 - xy[jx].1);
        let rr = r[i].max(r[jx]);
        if dist < match_frac * rr && rr / r[i].min(r[jx]).max(1e-9) <= max_radius_ratio {
            pairs.push((dist, i, jx));
        }
    }
    pairs.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap()
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let mut parent: Vec<usize> = (0..n).collect();
    // members: root → list of (method, item) in insertion order; None once merged away
    let mut members: Vec<Option<Vec<(Method, usize)>>> =
        (0..n).map(|i| Some(vec![(items[i].0, i)])).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for (_, i, jx) in pairs {
        let (ra, rb) = (find(&mut parent, i), find(&mut parent, jx));
        if ra == rb {
            continue;
        }
        let ma = members[ra].as_ref().unwrap();
        let mb = members[rb].as_ref().unwrap();
        if ma.iter().any(|(m, _)| mb.iter().any(|(m2, _)| m == m2)) {
            continue;
        }
        let centre = |v: &Vec<(Method, usize)>| {
            let k = v.len() as f64;
            (
                v.iter().map(|t| xy[t.1].0).sum::<f64>() / k,
                v.iter().map(|t| xy[t.1].1).sum::<f64>() / k,
            )
        };
        let (ca, cb) = (centre(ma), centre(mb));
        let rra = median(&ma.iter().map(|t| r[t.1]).collect::<Vec<_>>());
        let rrb = median(&mb.iter().map(|t| r[t.1]).collect::<Vec<_>>());
        if (ca.0 - cb.0).hypot(ca.1 - cb.1) >= match_frac * rra.max(rrb) {
            continue;
        }
        parent[rb] = ra;
        let mb = members[rb].take().unwrap();
        members[ra].as_mut().unwrap().extend(mb);
    }
    members
        .into_iter()
        .flatten()
        .map(|v| v.into_iter().map(|(_, i)| items[i].clone()).collect())
        .collect()
}

fn median_opt(v: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let a: Vec<f64> = v.flatten().filter(|x| x.is_finite()).collect();
    if a.is_empty() {
        None
    } else {
        Some(median(&a))
    }
}

/// (support = sum over families of the largest weight, anchored).
pub fn support_of(methods: &[Method]) -> (f64, bool) {
    let mut fam: Vec<(&str, f64)> = vec![];
    let mut anchor = false;
    for m in methods {
        let (w, a, family) = m.vote();
        anchor |= a;
        match fam.iter_mut().find(|x| x.0 == family) {
            Some(x) => x.1 = x.1.max(w),
            None => fam.push((family, w)),
        }
    }
    (fam.iter().map(|x| x.1).sum(), anchor)
}

/// Merge one group into a candidate (`_merge`).
pub fn merge(group: &[(Method, Detection)], f: f64, w: usize, h: usize, id: usize) -> Candidate {
    let mut order: Vec<&(Method, Detection)> = group.iter().collect();
    order.sort_by_key(|d| d.0);
    let x = median(&order.iter().map(|d| d.1.x_px).collect::<Vec<_>>());
    let y = median(&order.iter().map(|d| d.1.y_px).collect::<Vec<_>>());
    let dc_by: Vec<(Method, f64)> = order.iter().map(|d| (d.0, d.1.d_center_nm)).collect();
    let do_by: Vec<(Method, Option<f64>)> = order.iter().map(|d| (d.0, d.1.d_outer_nm)).collect();
    let dcs: Vec<f64> = dc_by.iter().map(|v| v.1).collect();
    let dc = median(&dcs);
    let dout = median_opt(do_by.iter().map(|v| v.1));
    let r_out = dout.unwrap_or(dc) / 2.0 / f;
    let methods: Vec<Method> = order.iter().map(|d| d.0).collect();
    let (sup, anchored) = support_of(&methods);
    let g = |fun: &dyn Fn(&Detection) -> f64| median_opt(order.iter().map(|d| Some(fun(&d.1))));
    Candidate {
        id,
        x_px: x,
        y_px: y,
        x_nm: x * f,
        y_nm: y * f,
        d_center_nm: dc,
        d_outer_nm: dout,
        d_inner_nm: median_opt(order.iter().map(|d| d.1.d_inner_nm)),
        rim_height_nm: g(&|d| d.rim_height_nm).unwrap_or(0.0),
        dip_nm: g(&|d| d.dip_nm).unwrap_or(0.0),
        axis_ratio: g(&|d| d.axis_ratio).unwrap_or(1.0),
        completeness: g(&|d| d.completeness).unwrap_or(0.0),
        resid_nm: g(&|d| d.resid_nm).unwrap_or(0.0),
        score: sup,
        at_edge: at_edge(x, y, r_out, w, h),
        votes: order.len(),
        d_center_spread_nm: dcs.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - dcs.iter().cloned().fold(f64::INFINITY, f64::min),
        methods,
        d_center_by: dc_by,
        d_outer_by: do_by,
        support: sup,
        anchored,
        grad_ncc: None,
        contrast_trace_nm: None,
        contrast_retrace_nm: None,
    }
}

/// σ (px) of the rim cross-section (`_rim_width_px`).
pub fn rim_width_px(r: f64, r_out: Option<f64>) -> f64 {
    let w = match r_out {
        Some(ro) if ro != 0.0 => (ro - r) / 1.1774,
        _ => 0.35 * r,
    };
    w.max(0.7).min((0.5 * r).max(0.7))
}

/// (grad_ncc, contrast on Trace, contrast on Retrace); the contrasts only when both directions exist.
pub fn channel_evidence(
    fe: &Front,
    x: f64,
    y: f64,
    r: f64,
    r_out: Option<f64>,
) -> (f64, Option<f64>, Option<f64>) {
    let g = grad_ncc(&fe.gx, x, y, r, rim_width_px(r, r_out));
    match (fe.per_dir(Dir::Trace), fe.per_dir(Dir::Retrace)) {
        (Some(t), Some(rt)) => (
            g,
            Some(ring_contrast(t, x, y, r)),
            Some(ring_contrast(rt, x, y, r)),
        ),
        _ => (g, None, None),
    }
}

const U_PROFILE: [f64; 6] = [0.4, 0.6, 0.8, 1.2, 1.5, 2.0];

/// Names of the method-independent features (`FEATURE_NAMES`).
pub fn feature_names() -> Vec<String> {
    let mut v: Vec<String> = [
        "hole_sigma",
        "prom_sigma",
        "rim_sigma_surround",
        "out_sigma_surround",
        "hole_frac",
        "rim_cv",
        "rim_cover",
        "harm1",
        "harm2",
        "harm3",
        "rim_pos_sd",
        "rim_at_window_edge",
        "inner_bump",
        "log_r_rel",
        "level_global",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for u in U_PROFILE {
        v.push(format!("prof_u{u}"));
    }
    v.push("grad_ncc".into());
    v.push("tr_ratio".into());
    v
}

/// All feature names of [`rescore_features`].
pub fn rescore_feature_names(methods: &[Method]) -> Vec<String> {
    let mut v = feature_names();
    v.extend(methods.iter().map(|m| format!("vote_{m}")));
    v.extend(
        ["support", "anchored", "grad_ncc", "d_spread_rel", "d_rel"]
            .iter()
            .map(|s| s.to_string()),
    );
    v
}

fn slog(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// Method-independent features of one candidate (`ring_features`, one row).
#[allow(clippy::too_many_arguments)]
fn ring_feature_row(
    zs: &Grid,
    sigma: f64,
    cx: f64,
    cy: f64,
    rr: f64,
    ro: f64,
    n_rays: usize,
    r_ref: f64,
    surround: &Grid,
    p2_98: (f64, f64),
    fe: &Front,
) -> Vec<f64> {
    // u = round(arange(0, 2.21, 0.1), 2)
    let u: Vec<f64> = (0..23)
        .map(|i| (i as f64 * 0.1 * 100.0).round() / 100.0)
        .collect();
    let nu = u.len();
    let th = crate::stats::linspace(0.0, std::f64::consts::TAU, n_rays, false);
    let mut v = vec![0.0; n_rays * nu];
    for (i, t) in th.iter().enumerate() {
        let (c, s) = (t.cos(), t.sin());
        for (k, &uk) in u.iter().enumerate() {
            v[i * nu + k] = linear_at(zs, cx + rr * uk * c, cy + rr * uk * s, Mode::Nearest);
        }
    }
    let prof: Vec<f64> = (0..nu)
        .map(|k| (0..n_rays).map(|i| v[i * nu + k]).sum::<f64>() / n_rays as f64)
        .collect();
    let iu = |x: f64| u.iter().position(|&a| (a - x).abs() < 1e-9).unwrap();
    let c0 = prof[..=iu(0.2)].iter().sum::<f64>() / (iu(0.2) + 1) as f64;
    let w_idx: Vec<usize> = (0..nu).filter(|&k| u[k] >= 0.7 && u[k] <= 1.3).collect();
    let mut rim_a = vec![0.0; n_rays];
    let mut pos_a = vec![0.0; n_rays];
    let mut kk = vec![0usize; n_rays];
    for i in 0..n_rays {
        let mut best = 0;
        for (q, &k) in w_idx.iter().enumerate() {
            if v[i * nu + k] > v[i * nu + w_idx[best]] {
                best = q;
            }
        }
        kk[i] = best;
        rim_a[i] = v[i * nu + w_idx[best]];
        pos_a[i] = u[w_idx[best]];
    }
    let rim = rim_a.iter().sum::<f64>() / n_rays as f64;
    let outs: Vec<f64> = (0..nu).filter(|&k| u[k] >= 1.6).map(|k| prof[k]).collect();
    let out = outs.iter().sum::<f64>() / outs.len() as f64;
    let hole = rim - c0;
    let prom = rim - out;
    let sur = linear_at(surround, cx, cy, Mode::Nearest);
    let rel: Vec<f64> = rim_a.iter().map(|a| a - c0).collect();
    let mrel = (rel.iter().sum::<f64>() / n_rays as f64).max(1e-9);
    let rim_cv = crate::stats::std(&rel) / mrel;
    let thr = (0.5 * median(&rel)).max(2.0 * sigma);
    let rim_cover = rel.iter().filter(|&&x| x > thr).count() as f64 / n_rays as f64;
    // harmonics of the rim position: 2|rfft(pos_a)[k]| / n / mean
    let mean_pos = (pos_a.iter().sum::<f64>() / n_rays as f64).max(1e-9);
    let harm: Vec<f64> = (1..4)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &pv) in pos_a.iter().enumerate() {
                let a = -std::f64::consts::TAU * (k * i) as f64 / n_rays as f64;
                re += pv * a.cos();
                im += pv * a.sin();
            }
            2.0 * (re.hypot(im) / n_rays as f64) / mean_pos
        })
        .collect();
    let rim_pos_sd = crate::stats::std(&pos_a);
    let at_win = kk
        .iter()
        .filter(|&&q| q == 0 || q == w_idx.len() - 1)
        .count() as f64
        / n_rays as f64;
    let in_idx: Vec<usize> = (0..nu).filter(|&k| u[k] >= 0.2 && u[k] <= 0.6).collect();
    let inner_bump = (0..n_rays)
        .filter(|&i| {
            let m = in_idx
                .iter()
                .map(|&k| v[i * nu + k])
                .fold(f64::NEG_INFINITY, f64::max);
            m > c0 + 0.6 * rel[i].max(0.0)
        })
        .count() as f64
        / n_rays as f64;
    let (lo, hi) = p2_98;
    let level = (out - lo) / (hi - lo).max(1e-9);
    let mut row = vec![
        slog(hole / sigma),
        slog(prom / sigma),
        slog((rim - sur) / sigma),
        slog((out - sur) / sigma),
        hole / (hole.abs() + prom.abs() + sigma),
        rim_cv.clamp(0.0, 5.0),
        rim_cover,
        harm[0],
        harm[1],
        harm[2],
        rim_pos_sd,
        at_win,
        inner_bump,
        (rr / r_ref.max(1e-9)).ln(),
        level,
    ];
    for uu in U_PROFILE {
        row.push(((prof[iu(uu)] - c0) / (hole.abs() + sigma)).clamp(-5.0, 5.0));
    }
    let (g, a, b) = channel_evidence(fe, cx, cy, rr, Some(ro));
    row.push(g);
    let trr = match (a, b) {
        (Some(a), Some(b)) if a.max(b) > 0.0 => (a.min(b) / a.max(b)).clamp(-1.0, 1.0),
        _ => 1.0,
    };
    row.push(trr);
    row
}

/// Features of every candidate (`rescore_features`): [`feature_names`] + votes + extras.
pub fn rescore_features(
    cands: &[Candidate],
    fe: &Front,
    methods: &[Method],
    n_rays: usize,
) -> Vec<Vec<f64>> {
    if cands.is_empty() {
        return vec![];
    }
    let f = fe.nm_per_px;
    let (zs, sigma) = (&fe.zs, fe.sigma.max(1e-6));
    let rs: Vec<f64> = cands.iter().map(|g| g.d_center_nm / 2.0 / f).collect();
    let r_ref = median(&rs);
    let surround = gaussian_filter(zs, 4.0 * r_ref, Mode::Nearest);
    let mut sorted = zs.data.clone();
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let p2_98 = (
        crate::stats::percentile_sorted(&sorted, 2.0),
        crate::stats::percentile_sorted(&sorted, 98.0),
    );
    let _ = percentile; // (same convention as numpy)
    cands
        .par_iter()
        .zip(rs.par_iter())
        .map(|(g, &rr)| {
            let ro = g.d_outer_nm.unwrap_or(1.5 * g.d_center_nm) / 2.0 / f;
            let mut row = ring_feature_row(
                zs, sigma, g.x_px, g.y_px, rr, ro, n_rays, r_ref, &surround, p2_98, fe,
            );
            row.extend(
                methods
                    .iter()
                    .map(|m| if g.methods.contains(m) { 1.0 } else { 0.0 }),
            );
            row.extend([
                g.support,
                if g.anchored { 1.0 } else { 0.0 },
                g.grad_ncc.unwrap_or(0.0),
                g.d_center_spread_nm / g.d_center_nm.max(1e-6),
                g.d_center_nm / (2.0 * r_ref * f),
            ]);
            row
        })
        .collect()
}
