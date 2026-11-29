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
    cands
        .iter()
        .map(|c| support_of(&c.methods).0 / top.max(1e-9))
        .collect()
}

/// Accept the candidates with `score ≥ threshold`, then drop duplicates (the higher score stays) and large circles
/// that hold smaller accepted rings (`rings._dedupe`). Returns (accepted ids sorted, id → reason for the rest).
pub fn accept(
    cands: &[Candidate],
    score: &[f64],
    threshold: f64,
    nm_per_px: f64,
) -> (Vec<usize>, HashMap<usize, String>) {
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
fn dedupe(
    mut items: Vec<(Candidate, f64)>,
    f: f64,
    match_frac: f64,
) -> (Vec<usize>, Vec<(usize, String)>) {
    // sort by (-support, -votes, -score); support = score = s here (stable)
    items.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap()
            .then(b.0.votes.cmp(&a.0.votes))
            .then(b.1.partial_cmp(&a.1).unwrap())
    });
    let r_of = |c: &Candidate| c.d_center_nm / 2.0 / f;
    let mut rejected = vec![];
    let mut keep: Vec<(Candidate, f64)> = vec![];
    for (g, s) in items {
        let rg = r_of(&g);
        let hit = keep
            .iter()
            .any(|(k, _)| (g.x_px - k.x_px).hypot(g.y_px - k.y_px) < match_frac * rg.max(r_of(k)));
        if hit {
            rejected.push((g.id, "重複(別の群と重なる)".to_string()));
        } else {
            keep.push((g, s));
        }
    }
    let rk: Vec<f64> = keep.iter().map(|(k, _)| r_of(k)).collect();
    let ro: Vec<f64> = keep
        .iter()
        .map(|(k, _)| k.d_outer_nm.unwrap_or(k.d_center_nm) / 2.0 / f)
        .collect();
    let mut out = vec![];
    for (i, (g, s)) in keep.iter().enumerate() {
        let rg = rk[i];
        let inner = keep.iter().enumerate().any(|(j, (k, sk))| {
            j != i
                && *sk >= *s
                && rk[j] < 0.75 * rg
                && (k.x_px - g.x_px).hypot(k.y_px - g.y_px) < 0.8 * rg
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
            rejected.push((
                g.id,
                format!(
                    "稜線の {:.0}% が小さいリングの上(隙間の偽の大円)",
                    frac * 100.0
                ),
            ));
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

/// A ring added by hand.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AddedRing {
    /// identifies the ring across edits (unique within one [`Edits`])
    pub uid: usize,
    pub x_px: f64,
    pub y_px: f64,
    /// diameter drawn by hand; `None` = let the final correction find it
    pub d_nm: Option<f64>,
}

impl<'de> Deserialize<'de> for AddedRing {
    /// Also reads the old form `[x, y]` (uid 0; [`Edits::fix_uids`] renumbers).
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Old(f64, f64),
            New {
                uid: usize,
                x_px: f64,
                y_px: f64,
                d_nm: Option<f64>,
            },
        }
        Ok(match Repr::deserialize(d)? {
            Repr::Old(x, y) => AddedRing {
                uid: 0,
                x_px: x,
                y_px: y,
                d_nm: None,
            },
            Repr::New {
                uid,
                x_px,
                y_px,
                d_nm,
            } => AddedRing {
                uid,
                x_px,
                y_px,
                d_nm,
            },
        })
    }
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
    /// diameters set by hand (nm)
    #[serde(default)]
    pub resized: BTreeMap<usize, f64>,
    /// rings added by hand
    pub added: Vec<AddedRing>,
}

impl Edits {
    pub fn is_empty(&self) -> bool {
        self.off.is_empty()
            && self.on.is_empty()
            && self.moved.is_empty()
            && self.resized.is_empty()
            && self.added.is_empty()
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

    /// Add a ring; returns its uid.
    pub fn add(&mut self, x_px: f64, y_px: f64, d_nm: Option<f64>) -> usize {
        let uid = self.added.iter().map(|a| a.uid + 1).max().unwrap_or(1);
        self.added.push(AddedRing {
            uid,
            x_px,
            y_px,
            d_nm,
        });
        uid
    }

    pub fn remove_added(&mut self, uid: usize) {
        self.added.retain(|a| a.uid != uid);
    }

    pub fn added_mut(&mut self, uid: usize) -> Option<&mut AddedRing> {
        self.added.iter_mut().find(|a| a.uid == uid)
    }

    /// Give every added ring a distinct non-zero uid (sessions written before uids existed).
    pub fn fix_uids(&mut self) {
        let mut seen = BTreeSet::new();
        let mut next = self
            .added
            .iter()
            .map(|a| a.uid + 1)
            .max()
            .unwrap_or(1)
            .max(1);
        for a in &mut self.added {
            if a.uid == 0 || !seen.insert(a.uid) {
                a.uid = next;
                seen.insert(next);
                next += 1;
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
    /// diameter set by hand (resized candidate, or an added ring drawn with a size)
    pub d_hand_nm: Option<f64>,
    /// uid of the added ring
    pub added_uid: Option<usize>,
}

impl FinalItem {
    pub fn d_center_nm(&self) -> Option<f64> {
        self.d_hand_nm.or(self.cand.as_ref().map(|c| c.d_center_nm))
    }

    /// Placed by hand: moved, resized, or added with a size. Kept as drawn unless `refit_hand`.
    pub fn is_hand(&self) -> bool {
        self.manual_moved || self.d_hand_nm.is_some()
    }
}

/// The automatic decision with the user's edits applied. Added rings come last.
pub fn apply_edits(cands: &[Candidate], accepted: &[usize], e: &Edits) -> Vec<FinalItem> {
    let by_id: HashMap<usize, &Candidate> = cands.iter().map(|c| (c.id, c)).collect();
    let mut ids: BTreeSet<usize> = accepted
        .iter()
        .filter(|i| !e.off.contains(i))
        .copied()
        .collect();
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
            d_hand_nm: e.resized.get(&i).copied(),
            added_uid: None,
        });
    }
    for a in &e.added {
        out.push(FinalItem {
            cand: None,
            x_px: a.x_px,
            y_px: a.y_px,
            manual_moved: false,
            d_hand_nm: a.d_nm,
            added_uid: Some(a.uid),
        });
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
    /// also fit the rings placed by hand (moved / resized / drawn); otherwise they are kept as drawn
    pub refit_hand: bool,
}

impl Default for FinalizeParams {
    fn default() -> Self {
        Self {
            d_max_nm: 200.0,
            n_rays: 48,
            shape: true,
            shape_params: ShapeParams::default(),
            refit_hand: false,
        }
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

/// A ring exactly as drawn by hand (no fit; the rim measures are unknown, NaN).
pub fn hand_ring(
    id: Option<usize>,
    added_uid: Option<usize>,
    x_px: f64,
    y_px: f64,
    d_nm: f64,
    zs: &Grid,
    nm_per_px: f64,
) -> FinalRing {
    let f = nm_per_px;
    FinalRing {
        id,
        x_px,
        y_px,
        x_nm: x_px * f,
        y_nm: y_px * f,
        d_center_nm: d_nm,
        rim_height_nm: f64::NAN,
        dip_nm: f64::NAN,
        axis_ratio: f64::NAN,
        completeness: f64::NAN,
        resid_nm: f64::NAN,
        at_edge: at_edge(x_px, y_px, d_nm / 2.0 / f, zs.w, zs.h),
        methods: vec!["manual".to_string()],
        manual_moved: true,
        added: id.is_none(),
        hand: true,
        added_uid,
        ..FinalRing::default()
    }
}

/// Typical radius (px) for added rings of unknown size: the median of the known diameters.
pub fn typical_radius_px(items: &[FinalItem], nm_per_px: f64) -> Option<f64> {
    let known: Vec<f64> = items.iter().filter_map(|it| it.d_center_nm()).collect();
    if known.is_empty() {
        None
    } else {
        Some(median(&known) / 2.0 / nm_per_px)
    }
}

/// Outcome of [`finalize_one`].
#[allow(clippy::large_enum_variant)]
pub enum OneFit {
    Ring {
        ring: FinalRing,
        fit_failed: bool,
    },
    /// an added ring whose size could not be found
    Dropped(f64, f64),
}

/// Centre fit of one item (no shape fit). `r_typ`: see [`typical_radius_px`].
#[allow(clippy::too_many_arguments)]
pub fn finalize_one(
    it: &FinalItem,
    coef: &Spline,
    zs: &Grid,
    nm_per_px: f64,
    sigma: f64,
    r_typ: Option<f64>,
    p: &FinalizeParams,
) -> OneFit {
    let f = nm_per_px;
    let id = it.cand.as_ref().map(|c| c.id);
    if it.is_hand() && !p.refit_hand {
        if let Some(d) = it.d_center_nm() {
            return OneFit::Ring {
                ring: hand_ring(id, it.added_uid, it.x_px, it.y_px, d, zs, f),
                fit_failed: false,
            };
        }
    }
    let r0 = it.d_center_nm().map(|d| d / 2.0 / f);
    let r_hint = r0.or(r_typ);
    let r_max = match r_hint {
        Some(r) => 1.6 * r + 2.0,
        None => p.d_max_nm / 2.0 / f,
    };
    let fit = center_fit(coef, zs, sigma, it.x_px, it.y_px, r_hint, r_max, p.n_rays);
    let methods = |c: &Option<Candidate>| match c {
        Some(c) => c.methods.iter().map(|m| m.name().to_string()).collect(),
        None => vec!["manual".to_string()],
    };
    let mut g = match (fit, &it.cand) {
        (None, None) => return OneFit::Dropped(it.x_px, it.y_px),
        (None, Some(c)) => FinalRing {
            id: Some(c.id),
            x_px: it.x_px,
            y_px: it.y_px,
            d_center_nm: it.d_center_nm().unwrap_or(c.d_center_nm),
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
            id,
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
    g.added_uid = it.added_uid;
    OneFit::Ring {
        ring: g,
        fit_failed: failed,
    }
}

/// Centre fit and shape fit of the final list. `zs`, `sigma`, `nm_per_px` as in the pick result.
/// Rings placed by hand are kept as drawn (no fit, no shape) unless `p.refit_hand`.
pub fn finalize(
    items: &[FinalItem],
    zs: &Grid,
    nm_per_px: f64,
    sigma: f64,
    p: &FinalizeParams,
) -> FinalResult {
    let f = nm_per_px;
    let coef = Spline::from_filtered(zs, Mode::Nearest);
    // an added ring (diameter unknown) starts from the median diameter of the others: in a packed layer the first
    // peak of the averaged profile may span the neighbouring holes
    let r_typ = typical_radius_px(items, f);
    let fits: Vec<OneFit> = items
        .par_iter()
        .map(|it| finalize_one(it, &coef, zs, f, sigma, r_typ, p))
        .collect();
    let mut out = FinalResult {
        nm_per_px: f,
        ..FinalResult::default()
    };
    for r in fits {
        match r {
            OneFit::Ring { ring, fit_failed } => {
                out.rings.push(ring);
                if fit_failed {
                    out.center_fit_failed += 1;
                }
            }
            OneFit::Dropped(x, y) => out.dropped.push((x, y)),
        }
    }
    if p.shape {
        let idx: Vec<usize> = (0..out.rings.len())
            .filter(|&i| !out.rings[i].hand)
            .collect();
        if !idx.is_empty() {
            let sub: Vec<FinalRing> = idx.iter().map(|&i| out.rings[i].clone()).collect();
            let shapes = shape::refine(&sub, zs, f, sigma, &p.shape_params);
            for (&i, s) in idx.iter().zip(shapes) {
                out.rings[i].shape = s;
            }
        }
    }
    out
}

/// Candidates ordered by how close their score is to the threshold (most ambiguous first), for the "next
/// ambiguous" key of the UI.
pub fn ambiguous_order(score: &[f64], threshold: f64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| {
        (score[a] - threshold)
            .abs()
            .partial_cmp(&(score[b] - threshold).abs())
            .unwrap()
    });
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(id: usize, x: f64, y: f64, d: f64, methods: &[Method]) -> Candidate {
        Candidate {
            id,
            x_px: x,
            y_px: y,
            d_center_nm: d,
            methods: methods.to_vec(),
            votes: methods.len(),
            ..Default::default()
        }
    }

    #[test]
    fn hand_rings_are_kept_as_drawn() {
        // a flat image: nothing can be fitted, so only hand geometry survives
        let zs = Grid::new(64, 64);
        let cands = vec![
            cand(0, 20.0, 20.0, 8.0, &[Method::A]),
            cand(1, 40.0, 40.0, 8.0, &[Method::C]),
        ];
        let mut e = Edits::default();
        e.moved.insert(0, (22.0, 21.0));
        e.resized.insert(1, 12.0);
        let uid = e.add(10.0, 50.0, Some(6.0));
        e.add(50.0, 10.0, None);
        let items = apply_edits(&cands, &[0, 1], &e);
        assert!(items.iter().take(3).all(|it| it.is_hand()));
        let p = FinalizeParams {
            shape: false,
            ..Default::default()
        };
        let r = finalize(&items, &zs, 1.0, 0.1, &p);
        assert_eq!(
            r.rings.len(),
            3,
            "the unsized added ring has nothing to fit on"
        );
        assert_eq!(r.dropped, vec![(50.0, 10.0)]);
        let g0 = r.rings.iter().find(|g| g.id == Some(0)).unwrap();
        assert!(g0.hand && (g0.x_px, g0.y_px, g0.d_center_nm) == (22.0, 21.0, 8.0));
        let g1 = r.rings.iter().find(|g| g.id == Some(1)).unwrap();
        assert_eq!((g1.x_px, g1.d_center_nm), (40.0, 12.0));
        let ga = r.rings.iter().find(|g| g.added_uid == Some(uid)).unwrap();
        assert!(ga.added && ga.hand && ga.d_center_nm == 6.0);
    }

    #[test]
    fn edits_toggle_and_apply() {
        let cands = vec![
            cand(0, 10.0, 10.0, 8.0, &[Method::A]),
            cand(1, 30.0, 10.0, 8.0, &[Method::C, Method::D]),
        ];
        let accepted = vec![1];
        let mut e = Edits::default();
        e.toggle(0, false);
        e.toggle(1, true);
        assert!(e.is_on(0, false) && !e.is_on(1, true));
        e.moved.insert(0, (11.0, 12.0));
        e.add(50.0, 50.0, None);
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
            cand(1, 21.0, 20.0, 10.0, &[Method::A]), // duplicate of 0, lower score
            cand(2, 20.0, 20.0, 30.0, &[Method::E, Method::B]), // big circle holding ring 0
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
