#![allow(clippy::type_complexity)]
//! Ring tune after the pick stage (ringtune/core.py): score → accept → the user's edits → finalize
//! (centre fit on the rim ridge, then the shape fit).

use crate::core::rays::{measure, RayFit};
use crate::ensemble::support_of;
use crate::grid::{Grid, Mode};
use crate::ndimage::spline::Spline;
use crate::shape::{self, ShapeParams};
use crate::stats::median;
use crate::types::{at_edge, Candidate, FinalRing, Method};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Strength of agreement: support of the methods that found the candidate divided by the support if every
/// method had found it (0..1). The score used when no molecule model is chosen.
pub fn rule_score(cands: &[Candidate], methods: &[Method]) -> Vec<f64> {
    let (top, _) = support_of(methods);
    cands.iter().map(|c| support_of(&c.methods).0 / top.max(1e-9)).collect()
}

/// Accept the candidates with `score ≥ threshold`, then drop duplicates (the higher score stays) and large circles
/// that hold smaller accepted rings (`rings._dedupe`). Returns (accepted ids sorted, id → reason for the rest).
pub fn accept(cands: &[Candidate], score: &[f64], threshold: f64, nm_per_px: f64) -> (Vec<usize>, HashMap<usize, String>) {
    let mut why = HashMap::new();
    let mut keep: Vec<(Candidate, f64)> = vec![];
    for (c, &s) in cands.iter().zip(score) {
        if s >= threshold {
            keep.push((c.clone(), s));
        } else {
            why.insert(c.id, format!("score {s:.2} < {threshold:.2}"));
        }
    }
    let (kept, rejected) = dedupe(keep, nm_per_px, 0.5);
    for (id, r) in rejected {
        why.insert(id, r);
    }
    let mut ids: Vec<usize> = kept;
    ids.sort_unstable();
    (ids, why)
}

/// `rings._dedupe` on (candidate, score) with support = score = s. Returns (kept ids, rejected (id, reason)).
fn dedupe(mut items: Vec<(Candidate, f64)>, f: f64, match_frac: f64) -> (Vec<usize>, Vec<(usize, String)>) {
    // sort by (-support, -votes, -score); support = score = s here (stable)
    items.sort_by(|a, b| {
        b.1.partial_cmp(&a.1).unwrap().then(b.0.votes.cmp(&a.0.votes)).then(b.1.partial_cmp(&a.1).unwrap())
    });
    let r_of = |c: &Candidate| c.d_center_nm / 2.0 / f;
    let mut rejected = vec![];
    let mut keep: Vec<(Candidate, f64)> = vec![];
    for (g, s) in items {
        let rg = r_of(&g);
        let hit = keep.iter().any(|(k, _)| (g.x_px - k.x_px).hypot(g.y_px - k.y_px) < match_frac * rg.max(r_of(k)));
        if hit {
            rejected.push((g.id, "重複(別の群と重なる)".to_string()));
        } else {
            keep.push((g, s));
        }
    }
    let rk: Vec<f64> = keep.iter().map(|(k, _)| r_of(k)).collect();
    let ro: Vec<f64> = keep.iter().map(|(k, _)| k.d_outer_nm.unwrap_or(k.d_center_nm) / 2.0 / f).collect();
    let mut out = vec![];
    for (i, (g, s)) in keep.iter().enumerate() {
        let rg = rk[i];
        let inner = keep.iter().enumerate().any(|(j, (k, sk))| {
            j != i && *sk >= *s && rk[j] < 0.75 * rg && (k.x_px - g.x_px).hypot(k.y_px - g.y_px) < 0.8 * rg
        });
        let others: Vec<(f64, f64, f64, f64)> = keep
            .iter()
            .enumerate()
            .filter(|(j, (_, sk))| *j != i && *sk >= s.min(2.0))
            .map(|(j, (k, _))| (k.x_px, k.y_px, rk[j], ro[j]))
            .collect();
        let frac = on_smaller_rims(g.x_px, g.y_px, rg, &others, 72);
        if inner {
            rejected.push((g.id, "内側に別のリングを抱える(偽の大円)".into()));
        } else if frac >= 0.5 {
            rejected.push((g.id, format!("稜線の {:.0}% が小さいリングの上(隙間の偽の大円)", frac * 100.0)));
        } else {
            out.push(g.id);
        }
    }
    (out, rejected)
}

/// Fraction of the circle of radius `R` lying inside the outer circle (+1 px) of a smaller ring (`r < 0.75 R`).
/// `others`: (x, y, r, r_out).
fn on_smaller_rims(x: f64, y: f64, rr: f64, others: &[(f64, f64, f64, f64)], n: usize) -> f64 {
    let sel: Vec<&(f64, f64, f64, f64)> = others
        .iter()
        .filter(|o| o.2 < 0.75 * rr && (o.0 - x).hypot(o.1 - y) < rr + o.3 + 1.0)
        .collect();
    if sel.is_empty() {
        return 0.0;
    }
    let mut hit = 0;
    for i in 0..n {
        let t = i as f64 * std::f64::consts::TAU / n as f64;
        let (px, py) = (x + rr * t.cos(), y + rr * t.sin());
        if sel.iter().any(|o| (px - o.0).hypot(py - o.1) < o.3 + 1.0) {
            hit += 1;
        }
    }
    hit as f64 / n as f64
}

/// The user's corrections. Kept separately from the automatic decision, so changing the threshold keeps them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Edits {
    /// candidates turned off
    pub off: BTreeSet<usize>,
    /// candidates turned on
    pub on: BTreeSet<usize>,
    /// moved centres (px)
    pub moved: BTreeMap<usize, (f64, f64)>,
    /// rings added by hand (centre in px; the diameter is set by the final correction)
    pub added: Vec<(f64, f64)>,
}

impl Edits {
    pub fn is_empty(&self) -> bool {
        self.off.is_empty() && self.on.is_empty() && self.moved.is_empty() && self.added.is_empty()
    }

    /// Whether candidate `id` is in the final list, given the automatic decision.
    pub fn is_on(&self, id: usize, auto_accepted: bool) -> bool {
        if self.on.contains(&id) {
            return true;
        }
        auto_accepted && !self.off.contains(&id)
    }

    /// Flip candidate `id` relative to the automatic decision.
    pub fn toggle(&mut self, id: usize, auto_accepted: bool) {
        if self.is_on(id, auto_accepted) {
            self.on.remove(&id);
            if auto_accepted {
                self.off.insert(id);
            }
        } else {
            self.off.remove(&id);
            if !auto_accepted {
                self.on.insert(id);
            }
        }
    }
}

/// A ring of the final list before the final correction.
#[derive(Clone, Debug)]
pub struct FinalItem {
    /// candidate (None for an added ring)
    pub cand: Option<Candidate>,
    pub x_px: f64,
    pub y_px: f64,
    pub manual_moved: bool,
}

impl FinalItem {
    pub fn d_center_nm(&self) -> Option<f64> {
        self.cand.as_ref().map(|c| c.d_center_nm)
    }
}

/// The automatic decision with the user's edits applied. Added rings come last.
pub fn apply_edits(cands: &[Candidate], accepted: &[usize], e: &Edits) -> Vec<FinalItem> {
    let by_id: HashMap<usize, &Candidate> = cands.iter().map(|c| (c.id, c)).collect();
    let mut ids: BTreeSet<usize> = accepted.iter().filter(|i| !e.off.contains(i)).copied().collect();
    ids.extend(e.on.iter().filter(|i| by_id.contains_key(i)));
    let mut out = vec![];
    for i in ids {
        let c = by_id[&i];
        let mv = e.moved.get(&i);
        out.push(FinalItem {
            cand: Some(c.clone()),
            x_px: mv.map(|m| m.0).unwrap_or(c.x_px),
            y_px: mv.map(|m| m.1).unwrap_or(c.y_px),
            manual_moved: mv.is_some(),
        });
    }
    for &(x, y) in &e.added {
        out.push(FinalItem { cand: None, x_px: x, y_px: y, manual_moved: false });
    }
    out
}

/// Settings of the final correction.
#[derive(Clone, Debug)]
pub struct FinalizeParams {
    pub d_max_nm: f64,
    pub n_rays: usize,
    pub shape: bool,
    pub shape_params: ShapeParams,
}

impl Default for FinalizeParams {
    fn default() -> Self {
        Self { d_max_nm: 200.0, n_rays: 48, shape: true, shape_params: ShapeParams::default() }
    }
}

/// Output of [`finalize`].
#[derive(Clone, Debug, Default)]
pub struct FinalResult {
    pub rings: Vec<FinalRing>,
    /// added rings whose diameter could not be determined (dropped), px
    pub dropped: Vec<(f64, f64)>,
    /// candidate rings whose centre fit failed (kept at the given position, `resid_nm = -1`)
    pub center_fit_failed: usize,
    pub nm_per_px: f64,
}

/// Fit a circle to the rim ridge around `(x, y)` (d.py `measure`). Without `r_px`, start from the first peak of the
/// direction-averaged profile (j.py `profile_radius`).
#[allow(clippy::too_many_arguments)]
pub fn center_fit(
    coef: &Spline,
    zs: &Grid,
    sigma: f64,
    x: f64,
    y: f64,
    r_px: Option<f64>,
    r_max_px: f64,
    n_rays: usize,
) -> Option<RayFit> {
    let r0 = match r_px {
        Some(r) => r,
        None => crate::methods::j::profile_radius(zs, x, y, r_max_px, 48)?,
    };
    measure(coef, x, y, r0, r_max_px, sigma, n_rays).ok()
}

/// Centre fit and shape fit of the final list. `zs`, `sigma`, `nm_per_px` as in the pick result.
pub fn finalize(items: &[FinalItem], zs: &Grid, nm_per_px: f64, sigma: f64, p: &FinalizeParams) -> FinalResult {
    let f = nm_per_px;
    let coef = Spline::from_filtered(zs, Mode::Nearest);
    // an added ring (diameter unknown) starts from the median diameter of the others: in a packed layer the first
    // peak of the averaged profile may span the neighbouring holes
    let known: Vec<f64> = items.iter().filter_map(|it| it.d_center_nm()).collect();
    let r_typ = if known.is_empty() { None } else { Some(median(&known) / 2.0 / f) };
    let fits: Vec<(Option<FinalRing>, Option<(f64, f64)>, bool)> = items
        .par_iter()
        .map(|it| {
            let r0 = it.d_center_nm().map(|d| d / 2.0 / f);
            let r_hint = r0.or(r_typ);
            let r_max = match r_hint {
                Some(r) => 1.6 * r + 2.0,
                None => p.d_max_nm / 2.0 / f,
            };
            let fit = center_fit(&coef, zs, sigma, it.x_px, it.y_px, r_hint, r_max, p.n_rays);
            let methods = |c: &Option<Candidate>| match c {
                Some(c) => c.methods.iter().map(|m| m.name().to_string()).collect(),
                None => vec!["manual".to_string()],
            };
            let mut g = match (fit, &it.cand) {
                (None, None) => return (None, Some((it.x_px, it.y_px)), false),
                (None, Some(c)) => FinalRing {
                    id: Some(c.id),
                    x_px: it.x_px,
                    y_px: it.y_px,
                    d_center_nm: c.d_center_nm,
                    d_outer_nm: c.d_outer_nm,
                    d_inner_nm: c.d_inner_nm,
                    rim_height_nm: c.rim_height_nm,
                    dip_nm: c.dip_nm,
                    axis_ratio: c.axis_ratio,
                    completeness: c.completeness,
                    resid_nm: -1.0,
                    methods: methods(&it.cand),
                    manual_moved: it.manual_moved,
                    ..FinalRing::default()
                },
                (Some(fit), cand) => FinalRing {
                    id: cand.as_ref().map(|c| c.id),
                    x_px: fit.cx,
                    y_px: fit.cy,
                    d_center_nm: 2.0 * fit.r * f,
                    d_outer_nm: fit.r_outer.map(|r| 2.0 * r * f),
                    d_inner_nm: fit.r_inner.map(|r| 2.0 * r * f),
                    rim_height_nm: fit.rim - fit.bg,
                    dip_nm: fit.rim - fit.center,
                    axis_ratio: fit.axis_ratio,
                    completeness: fit.completeness,
                    resid_nm: fit.resid * f,
                    methods: methods(cand),
                    manual_moved: it.manual_moved,
                    added: cand.is_none(),
                    ..FinalRing::default()
                },
            };
            let failed = g.resid_nm < 0.0;
            let r_out = g.d_outer_nm.unwrap_or(g.d_center_nm) / 2.0 / f;
            g.x_nm = g.x_px * f;
            g.y_nm = g.y_px * f;
            g.at_edge = at_edge(g.x_px, g.y_px, r_out, zs.w, zs.h);
            (Some(g), None, failed)
        })
        .collect();
    let mut out = FinalResult { nm_per_px: f, ..FinalResult::default() };
    for (g, d, failed) in fits {
        if let Some(g) = g {
            out.rings.push(g);
        }
        if let Some(d) = d {
            out.dropped.push(d);
        }
        if failed {
            out.center_fit_failed += 1;
        }
    }
    if p.shape && !out.rings.is_empty() {
        let shapes = shape::refine(&out.rings, zs, f, sigma, &p.shape_params);
        for (g, s) in out.rings.iter_mut().zip(shapes) {
            g.shape = s;
        }
    }
    out
}

/// Candidates ordered by how close their score is to the threshold (most ambiguous first), for the "next
/// ambiguous" key of the UI.
pub fn ambiguous_order(score: &[f64], threshold: f64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| (score[a] - threshold).abs().partial_cmp(&(score[b] - threshold).abs()).unwrap());
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(id: usize, x: f64, y: f64, d: f64, methods: &[Method]) -> Candidate {
        Candidate { id, x_px: x, y_px: y, d_center_nm: d, methods: methods.to_vec(), votes: methods.len(), ..Default::default() }
    }

    #[test]
    fn edits_toggle_and_apply() {
        let cands = vec![cand(0, 10.0, 10.0, 8.0, &[Method::A]), cand(1, 30.0, 10.0, 8.0, &[Method::C, Method::D])];
        let accepted = vec![1];
        let mut e = Edits::default();
        e.toggle(0, false);
        e.toggle(1, true);
        assert!(e.is_on(0, false) && !e.is_on(1, true));
        e.moved.insert(0, (11.0, 12.0));
        e.added.push((50.0, 50.0));
        let items = apply_edits(&cands, &accepted, &e);
        assert_eq!(items.len(), 2);
        assert_eq!((items[0].x_px, items[0].y_px), (11.0, 12.0));
        assert!(items[1].cand.is_none());
        e.toggle(1, true);
        assert!(e.off.is_empty());
    }

    #[test]
    fn accept_removes_duplicates_and_inner_circles() {
        let all = Method::ALL.to_vec();
        let cands = vec![
            cand(0, 20.0, 20.0, 10.0, &[Method::A, Method::C, Method::D]),
            cand(1, 21.0, 20.0, 10.0, &[Method::A]),                // duplicate of 0, lower score
            cand(2, 20.0, 20.0, 30.0, &[Method::E, Method::B]),     // big circle holding ring 0
            cand(3, 60.0, 20.0, 10.0, &[Method::C]),
        ];
        let s = rule_score(&cands, &all);
        let (acc, why) = accept(&cands, &s, 0.0, 1.0);
        assert_eq!(acc, vec![0, 3]);
        assert!(why[&1].contains("重複"));
        assert!(why.contains_key(&2));
        let (acc, _) = accept(&cands, &s, 0.4, 1.0);
        assert_eq!(acc, vec![0]);
    }
}
