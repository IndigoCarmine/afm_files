//! "Rings" tab: ring (toroid) detection with oignon_frit — pick candidates with several methods, reject by a
//! sensitivity threshold and by hand, then refine (centre fit + shape fit) and look at the diameters.

use crate::imagej::{self, Roi};
use afm_files::calibration::Calibration;
use afm_files::colormap::{to_color_image, to_rgba_bytes, Colormap};
use afm_files::export::{ask_save_path, export_stem};
use afm_files::parser::load_spm_channels;
use afm_files::view::{zoom_toward, WARN_RED};
use egui::{Color32, Key, Pos2, Stroke, TextureHandle, TextureOptions, Vec2};
use egui_plot::{Bar, BarChart, Plot};
use oignon_frit::ensemble::{self, PickParams, PickResult, Progress, Scale};
use oignon_frit::front::Channel;
use oignon_frit::ndimage::spline::Spline;
use oignon_frit::session::Session;
use oignon_frit::tune::{self, Edits, FinalItem, FinalResult, FinalizeParams, OneFit};
use oignon_frit::{Candidate, FinalRing, Grid, Method, Mode};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;

const GREEN: Color32 = Color32::from_rgb(60, 220, 90);
const RED: Color32 = Color32::from_rgb(230, 70, 70);
const CYAN: Color32 = Color32::from_rgb(80, 210, 240);
const YELLOW: Color32 = Color32::from_rgb(250, 220, 60);

/// A ring the user can edit.
#[derive(Clone, Copy, PartialEq, Debug)]
enum RingRef {
    /// candidate, by index
    Cand(usize),
    /// ring added by hand, by uid
    Added(usize),
    /// ring of the final result, by index
    Final(usize),
}

/// Where on a ring the pointer is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Grip {
    Centre,
    Rim,
    Inside,
}

/// What a drag on the image does.
#[derive(Clone, Copy, PartialEq, Debug)]
enum DragOp {
    Pan,
    /// keeps the offset between the pointer and the centre
    Move {
        r: RingRef,
        dx: f64,
        dy: f64,
    },
    Resize(RingRef),
    /// Shift+drag: draw a new ring from its centre
    Draw {
        cx: f64,
        cy: f64,
        r: f64,
    },
}

/// Undo step: the edits, and the final rings when they were edited directly.
struct UndoState {
    edits: Edits,
    final_rings: Option<Vec<FinalRing>>,
}

enum JobMsg {
    Progress(String),
    Picked(Box<Result<PickResult, String>>),
    Finalized(Box<FinalResult>),
}

struct Job {
    rx: Receiver<JobMsg>,
    cancel: Arc<AtomicBool>,
    what: &'static str,
    log: Vec<String>,
    started: std::time::Instant,
    /// `Tune::edit_gen` when the job took its copy of the edits
    edit_gen: u64,
}

/// What was picked, plus the user's decisions.
struct Tune {
    source: Option<PathBuf>,
    params: PickParams,
    candidates: Vec<Candidate>,
    features: Vec<Vec<f64>>,
    feature_names: Vec<String>,
    methods: Vec<Method>,
    method_counts: Vec<(String, usize)>,
    zs: Grid,
    sigma: f64,
    nm_per_px: f64,
    lateral_scale: f64,
    psf_px: f64,
    warnings: Vec<String>,
    score: Vec<f64>,
    threshold: f64,
    accepted: Vec<usize>,
    why: HashMap<usize, String>,
    edits: Edits,
    undo: Vec<UndoState>,
    highlight: Option<usize>,
    amb_pos: usize,
    final_result: Option<FinalResult>,
    final_stale: bool,
    /// counts every change to the edits or the threshold
    edit_gen: u64,
    /// the image, and the colormap it was drawn with
    texture: Option<(Colormap, TextureHandle)>,
    z_range: (f32, f32),
    /// spline of `zs`, for fitting single rings while editing the final result
    spline: Option<Spline>,
}

impl Tune {
    fn from_pick(
        source: Option<PathBuf>,
        params: PickParams,
        r: PickResult,
        threshold: f64,
    ) -> Self {
        let score = tune::rule_score(&r.candidates, &r.methods);
        let mut t = Self {
            source,
            params,
            method_counts: r
                .per_method
                .iter()
                .map(|(m, mr, _)| (m.name().to_string(), mr.rings.len()))
                .collect(),
            candidates: r.candidates,
            features: r.features,
            feature_names: r.feature_names,
            methods: r.methods,
            zs: r.zs,
            sigma: r.sigma,
            nm_per_px: r.nm_per_px,
            lateral_scale: r.lateral_scale,
            psf_px: r.psf_px,
            warnings: r.warnings,
            score,
            threshold,
            accepted: vec![],
            why: HashMap::new(),
            edits: Edits::default(),
            undo: vec![],
            highlight: None,
            amb_pos: 0,
            final_result: None,
            final_stale: false,
            edit_gen: 0,
            texture: None,
            z_range: (0.0, 1.0),
            spline: None,
        };
        t.reaccept();
        t.reset_range();
        t
    }

    fn from_session(s: Session) -> Result<Self, String> {
        let zs = s.zs()?;
        let methods = s.pick_params.methods.clone();
        let score = tune::rule_score(&s.candidates, &methods);
        let final_result = s.final_rings.clone().map(|rings| FinalResult {
            rings,
            nm_per_px: s.nm_per_px,
            ..Default::default()
        });
        let mut t = Self {
            source: s.source.as_ref().map(PathBuf::from),
            params: s.pick_params,
            candidates: s.candidates,
            features: s.features,
            feature_names: s.feature_names,
            methods,
            method_counts: s.method_counts,
            zs,
            sigma: s.sigma,
            nm_per_px: s.nm_per_px,
            lateral_scale: s.lateral_scale,
            psf_px: s.psf_px,
            warnings: s.warnings,
            score,
            threshold: s.threshold,
            accepted: vec![],
            why: HashMap::new(),
            edits: s.edits,
            undo: vec![],
            highlight: None,
            amb_pos: 0,
            final_result,
            final_stale: false,
            edit_gen: 0,
            texture: None,
            z_range: (0.0, 1.0),
            spline: None,
        };
        t.reaccept();
        t.reset_range();
        Ok(t)
    }

    fn to_session(&self) -> Session {
        let r = PickResult {
            candidates: self.candidates.clone(),
            features: self.features.clone(),
            feature_names: self.feature_names.clone(),
            methods: self.methods.clone(),
            per_method: vec![],
            zs: self.zs.clone(),
            sigma: self.sigma,
            nm_per_px: self.nm_per_px,
            lateral_scale: self.lateral_scale,
            psf_px: self.psf_px,
            warnings: self.warnings.clone(),
            seconds_front: 0.0,
        };
        let mut s = Session::new(
            self.source.as_ref().map(|p| p.display().to_string()),
            &self.params,
            &r,
            self.threshold,
        );
        s.method_counts = self.method_counts.clone();
        s.edits = self.edits.clone();
        s.final_rings = self.final_result.as_ref().map(|f| f.rings.clone());
        s
    }

    fn reset_range(&mut self) {
        let data: Vec<f32> = self.zs.data.iter().map(|&v| v as f32).collect();
        let lo = data.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        self.z_range = afm_files::analysis::judge_display_range(&data, lo, hi);
        self.texture = None;
    }

    fn reaccept(&mut self) {
        let (acc, why) = tune::accept(
            &self.candidates,
            &self.score,
            self.threshold,
            self.nm_per_px,
        );
        self.accepted = acc;
        self.why = why;
    }

    fn auto_on(&self, id: usize) -> bool {
        self.accepted.binary_search(&id).is_ok()
    }

    fn is_on(&self, id: usize) -> bool {
        self.edits.is_on(id, self.auto_on(id))
    }

    /// Record the state before an edit. `direct` = the final rings are edited in place (kept in sync with the
    /// edits); otherwise the final result becomes stale.
    fn push_undo(&mut self, direct: bool) {
        self.edit_gen += 1;
        let final_rings = if direct {
            self.final_result.as_ref().map(|f| f.rings.clone())
        } else {
            None
        };
        self.undo.push(UndoState {
            edits: self.edits.clone(),
            final_rings,
        });
        if self.undo.len() > 100 {
            self.undo.remove(0);
        }
        if !direct {
            self.final_stale = self.final_result.is_some();
        }
    }

    fn undo(&mut self) {
        let Some(u) = self.undo.pop() else { return };
        self.edit_gen += 1;
        self.edits = u.edits;
        match (u.final_rings, &mut self.final_result) {
            (Some(r), Some(f)) => f.rings = r,
            _ => self.final_stale = self.final_result.is_some(),
        }
    }

    /// Turn candidate `i` off / on. With `direct`, the final rings follow at once (a candidate turned on is fitted).
    fn flip_candidate(&mut self, i: usize, direct: bool) {
        self.push_undo(direct);
        let id = self.candidates[i].id;
        let auto = self.auto_on(id);
        self.edits.toggle(id, auto);
        if !direct {
            return;
        }
        let on = self.is_on(id);
        let Some(fr) = self.final_result.as_mut() else {
            return;
        };
        fr.rings.retain(|g| g.id != Some(id));
        if on {
            let c = &self.candidates[i];
            let mv = self.edits.moved.get(&id);
            let item = FinalItem {
                cand: Some(c.clone()),
                x_px: mv.map(|m| m.0).unwrap_or(c.x_px),
                y_px: mv.map(|m| m.1).unwrap_or(c.y_px),
                manual_moved: mv.is_some(),
                d_hand_nm: self.edits.resized.get(&id).copied(),
                added_uid: None,
            };
            if let OneFit::Ring { ring, .. } = self.fit_one(&item) {
                if let Some(fr) = self.final_result.as_mut() {
                    fr.rings.push(ring);
                }
            }
        }
    }

    /// Centre fit of one ring against `zs` (no shape fit).
    fn fit_one(&mut self, item: &FinalItem) -> OneFit {
        let r_typ = Some(self.typical_r_px());
        let coef = self
            .spline
            .get_or_insert_with(|| Spline::from_filtered(&self.zs, Mode::Nearest));
        tune::finalize_one(
            item,
            coef,
            &self.zs,
            self.nm_per_px,
            self.sigma,
            r_typ,
            &FinalizeParams::default(),
        )
    }

    /// Median radius (px) of the rings that are on; the size given to a ring added without one.
    fn typical_r_px(&self) -> f64 {
        let d: Vec<f64> = match &self.final_result {
            Some(f) if !f.rings.is_empty() => f.rings.iter().map(|g| g.d_center_nm).collect(),
            _ => self
                .candidates
                .iter()
                .filter(|c| self.is_on(c.id))
                .map(|c| self.cand_d_nm(c))
                .collect(),
        };
        let d: Vec<f64> = d
            .into_iter()
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        if d.is_empty() {
            (self.params.d_min_nm + self.params.d_max_nm) / 4.0 / self.nm_per_px
        } else {
            oignon_frit::stats::median(&d) / 2.0 / self.nm_per_px
        }
    }

    fn cand_d_nm(&self, c: &Candidate) -> f64 {
        self.edits
            .resized
            .get(&c.id)
            .copied()
            .unwrap_or(c.d_center_nm)
    }

    /// Centre and radius (px) of a ring; `None` if it no longer exists.
    fn geom(&self, r: RingRef) -> Option<(f64, f64, f64)> {
        match r {
            RingRef::Cand(i) => {
                let c = self.candidates.get(i)?;
                let (x, y) = self.center(c);
                Some((x, y, self.r_px(self.cand_d_nm(c))))
            }
            RingRef::Added(uid) => {
                let a = self.edits.added.iter().find(|a| a.uid == uid)?;
                Some((
                    a.x_px,
                    a.y_px,
                    a.d_nm
                        .map(|d| self.r_px(d))
                        .unwrap_or_else(|| self.typical_r_px()),
                ))
            }
            RingRef::Final(k) => {
                let g = self.final_result.as_ref()?.rings.get(k)?;
                Some((g.x_px, g.y_px, self.r_px(g.d_center_nm)))
            }
        }
    }

    /// Whether the ring counts (rejected candidates are shown but are "off").
    fn ref_on(&self, r: RingRef) -> bool {
        match r {
            RingRef::Cand(i) => self.is_on(self.candidates[i].id),
            _ => true,
        }
    }

    /// The rings shown on the image. `direct` = the final result is shown and edited.
    fn visible(&self, direct: bool, show_rejected: bool) -> Vec<RingRef> {
        let mut out = vec![];
        for (i, c) in self.candidates.iter().enumerate() {
            let on = self.is_on(c.id);
            if (on && !direct) || (!on && show_rejected) {
                out.push(RingRef::Cand(i));
            }
        }
        if direct {
            if let Some(f) = &self.final_result {
                out.extend((0..f.rings.len()).map(RingRef::Final));
            }
        } else {
            out.extend(self.edits.added.iter().map(|a| RingRef::Added(a.uid)));
        }
        out
    }

    /// Move / resize a ring (px). Edits of a final ring are written to the edits as well, so a later Finalize
    /// keeps them (rings placed by hand are kept as drawn).
    fn set_geom(&mut self, r: RingRef, x: f64, y: f64, rad: f64) {
        let f = self.nm_per_px;
        let d = 2.0 * rad.max(0.5) * f;
        match r {
            RingRef::Cand(i) => {
                let c = &self.candidates[i];
                let id = c.id;
                let (moved, resized) =
                    ((x, y) != (c.x_px, c.y_px), (d - c.d_center_nm).abs() > 1e-9);
                if moved || self.edits.moved.contains_key(&id) {
                    self.edits.moved.insert(id, (x, y));
                }
                if resized || self.edits.resized.contains_key(&id) {
                    self.edits.resized.insert(id, d);
                }
            }
            RingRef::Added(uid) => {
                let typical = 2.0 * self.typical_r_px() * f;
                if let Some(a) = self.edits.added_mut(uid) {
                    a.x_px = x;
                    a.y_px = y;
                    if a.d_nm.is_some() || (d - typical).abs() > 1e-9 {
                        a.d_nm = Some(d);
                    }
                }
            }
            RingRef::Final(k) => {
                let Some(fr) = self.final_result.as_mut() else {
                    return;
                };
                let Some(g) = fr.rings.get_mut(k) else { return };
                *g = tune::hand_ring(g.id, g.added_uid, x, y, d, &self.zs, f);
                if let Some(id) = g.id {
                    self.edits.moved.insert(id, (x, y));
                    self.edits.resized.insert(id, d);
                } else if let Some(uid) = g.added_uid {
                    if let Some(a) = self.edits.added_mut(uid) {
                        a.x_px = x;
                        a.y_px = y;
                        a.d_nm = Some(d);
                    }
                }
            }
        }
    }

    /// Remove a ring (click or Delete). A rejected candidate is turned back on instead.
    fn delete(&mut self, r: RingRef, direct: bool) {
        match r {
            RingRef::Cand(i) => {
                self.flip_candidate(i, direct);
                self.highlight = Some(i);
            }
            RingRef::Added(uid) => {
                self.push_undo(direct);
                self.edits.remove_added(uid);
            }
            RingRef::Final(k) => {
                if self
                    .final_result
                    .as_ref()
                    .is_none_or(|f| k >= f.rings.len())
                {
                    return;
                }
                self.push_undo(true);
                let g = self.final_result.as_mut().unwrap().rings.remove(k);
                if let Some(id) = g.id {
                    if self.is_on(id) {
                        let auto = self.auto_on(id);
                        self.edits.toggle(id, auto);
                    }
                    if let Some(i) = self.candidates.iter().position(|c| c.id == id) {
                        self.highlight = Some(i);
                    }
                } else if let Some(uid) = g.added_uid {
                    self.edits.remove_added(uid);
                }
            }
        }
    }

    /// Add a ring at `(x, y)` px. Without a diameter it is found by the fit (now when editing the final result,
    /// at Finalize otherwise). Returns a message for the status line.
    fn add(&mut self, x: f64, y: f64, d_nm: Option<f64>, direct: bool) -> Option<String> {
        self.push_undo(direct);
        if !direct {
            self.edits.add(x, y, d_nm);
            return None;
        }
        let f = self.nm_per_px;
        let mut msg = None;
        let ring = match d_nm {
            Some(d) => {
                let uid = self.edits.add(x, y, Some(d));
                tune::hand_ring(None, Some(uid), x, y, d, &self.zs, f)
            }
            None => {
                let item = FinalItem {
                    cand: None,
                    x_px: x,
                    y_px: y,
                    manual_moved: false,
                    d_hand_nm: None,
                    added_uid: None,
                };
                match self.fit_one(&item) {
                    OneFit::Ring { mut ring, .. } => {
                        // keep the fitted geometry as drawn, so a later Finalize gives the same ring
                        let d = ring.d_center_nm;
                        let uid = self.edits.add(ring.x_px, ring.y_px, Some(d));
                        ring.added_uid = Some(uid);
                        ring
                    }
                    OneFit::Dropped(..) => {
                        let d = 2.0 * self.typical_r_px() * f;
                        let uid = self.edits.add(x, y, Some(d));
                        msg = Some("No rim found there: added with the median diameter (drag its rim to size it).".to_string());
                        tune::hand_ring(None, Some(uid), x, y, d, &self.zs, f)
                    }
                }
            }
        };
        if let Some(fr) = self.final_result.as_mut() {
            fr.rings.push(ring);
        }
        msg
    }

    fn final_items(&self) -> Vec<FinalItem> {
        tune::apply_edits(&self.candidates, &self.accepted, &self.edits)
    }

    fn center(&self, c: &Candidate) -> (f64, f64) {
        self.edits
            .moved
            .get(&c.id)
            .copied()
            .unwrap_or((c.x_px, c.y_px))
    }

    fn r_px(&self, d_nm: f64) -> f64 {
        d_nm / 2.0 / self.nm_per_px
    }
}

/// State of the Rings tab.
pub struct RingsTab {
    params: PickParams,
    scale_mode: usize, // 0 none, 1 auto, 2 fixed
    scale_k: f64,
    threshold: f64,
    tune: Option<Tune>,
    job: Option<Job>,
    status: String,
    show_rejected: bool,
    show_final: bool,
    hist_mean: bool,
    hist_include_edge: bool,
    zoom: f32,
    pan: Vec2,
    drag: Option<DragOp>,
    /// Shift was held when the mouse button last went down
    press_shift: bool,
    /// file read by the running pick job
    pending_source: Option<PathBuf>,
    shape_fit: bool,
    refit_hand: bool,
    roi_contour: bool,
    roi_tif: bool,
}

impl Default for RingsTab {
    fn default() -> Self {
        Self {
            params: PickParams::default(),
            scale_mode: 1,
            scale_k: 4.0,
            threshold: 0.3,
            tune: None,
            job: None,
            status: String::new(),
            show_rejected: true,
            show_final: true,
            hist_mean: false,
            hist_include_edge: false,
            zoom: 1.0,
            pan: Vec2::ZERO,
            drag: None,
            press_shift: false,
            pending_source: None,
            shape_fit: true,
            refit_hand: false,
            roi_contour: true,
            roi_tif: true,
        }
    }
}

fn session_path_for(spm: &Path) -> PathBuf {
    let mut s = spm.as_os_str().to_owned();
    s.push(".rings.json");
    PathBuf::from(s)
}

impl RingsTab {
    pub fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn start_pick(&mut self, ctx: &egui::Context, path: PathBuf, cal: Option<Calibration>) {
        let params = self.params_for_session();
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel2 = cancel.clone();
        let path_for_job = path.clone();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            let path = path_for_job;
            let send = |m: JobMsg| {
                let _ = tx.send(m);
                ctx2.request_repaint();
            };
            let result = (|| -> Result<PickResult, String> {
                let spm = load_spm_channels(&path)?;
                let cal = cal.unwrap_or(Calibration::UNITY);
                let mut channels = vec![];
                for c in &spm.channels {
                    let mut g = Grid::from_f32(c.cols, c.rows, &c.data);
                    if c.is_height && (cal.z - 1.0).abs() > f32::EPSILON {
                        g = g.map(|v| v * cal.z as f64);
                    }
                    channels.push(Channel {
                        label: c.label.clone(),
                        image: g,
                    });
                }
                let first = &spm.channels[0];
                let sx = (spm.scan_size_x_nm * cal.x) as f64 / first.cols as f64;
                let sy = (spm.scan_size_y_nm * cal.y) as f64 / first.rows as f64;
                let labels: Vec<&str> = channels.iter().map(|c| c.label.as_str()).collect();
                send(JobMsg::Progress(format!("channels: {}", labels.join(", "))));
                let progress = |p: Progress| {
                    let s = match p {
                        Progress::Stage(s) => s,
                        Progress::MethodStarted(m) => format!("{m}: running"),
                        Progress::MethodDone { method, n, seconds } => {
                            format!("{method}: {n} rings ({seconds:.1} s)")
                        }
                    };
                    let _ = tx.send(JobMsg::Progress(s));
                    ctx2.request_repaint();
                };
                ensemble::pick(&channels, (sx, sy), &params, Some(&progress), &cancel2)
            })();
            send(JobMsg::Picked(Box::new(result)));
        });
        self.job = Some(Job {
            rx,
            cancel,
            what: "Pick",
            log: vec![format!("reading {}", path.display())],
            started: std::time::Instant::now(),
            edit_gen: 0,
        });
        self.pending_source = Some(path);
    }

    fn start_finalize(&mut self, ctx: &egui::Context) {
        let Some(t) = &self.tune else { return };
        let items = t.final_items();
        let edit_gen = t.edit_gen;
        let n_items = items.len();
        let zs = t.zs.clone();
        let (f, sigma) = (t.nm_per_px, t.sigma);
        let mut fp = FinalizeParams::default();
        fp.shape_params.psf_px = Some(t.psf_px);
        fp.shape = self.shape_fit;
        fp.refit_hand = self.refit_hand;
        let (tx, rx) = channel();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            let r = tune::finalize(&items, &zs, f, sigma, &fp);
            let _ = tx.send(JobMsg::Finalized(Box::new(r)));
            ctx2.request_repaint();
        });
        let log = vec![if self.shape_fit {
            format!("centre fit + shape fit of {} rings", n_items)
        } else {
            format!("centre fit of {} rings", n_items)
        }];
        self.job = Some(Job {
            rx,
            cancel: Arc::new(AtomicBool::new(false)),
            what: "Finalize",
            log,
            started: std::time::Instant::now(),
            edit_gen,
        });
    }

    fn poll_job(&mut self) {
        let Some(job) = &mut self.job else { return };
        let mut done: Option<JobMsg> = None;
        let mut died = false;
        loop {
            match job.rx.try_recv() {
                Ok(JobMsg::Progress(s)) => job.log.push(s),
                Ok(other) => {
                    done = Some(other);
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    died = true;
                    break;
                }
            }
        }
        let (what, job_edit_gen) = (job.what, job.edit_gen);
        if died {
            // The worker panicked: without this the tab would stay busy forever.
            self.job = None;
            self.pending_source = None;
            self.status = format!("{what} failed: internal error");
            return;
        }
        let Some(msg) = done else { return };
        self.job = None;
        match msg {
            JobMsg::Picked(r) => match *r {
                Ok(r) => {
                    let n = r.candidates.len();
                    let src = self.pending_source.take();
                    let mut t = Tune::from_pick(src, self.params_for_session(), r, self.threshold);
                    t.highlight = None;
                    self.status = format!(
                        "{n} candidates, {} accepted at {:.2}",
                        t.accepted.len(),
                        t.threshold
                    );
                    self.tune = Some(t);
                    self.reset_view();
                }
                Err(e) => self.status = format!("{what} failed: {e}"),
            },
            JobMsg::Finalized(r) => {
                if let Some(t) = &mut self.tune {
                    self.status = format!(
                        "final: {} rings ({} centre fits failed, {} added rings dropped)",
                        r.rings.len(),
                        r.center_fit_failed,
                        r.dropped.len()
                    );
                    t.final_result = Some(*r);
                    // Edits made while it ran are not in this result.
                    t.final_stale = t.edit_gen != job_edit_gen;
                }
            }
            JobMsg::Progress(_) => {}
        }
    }

    fn params_for_session(&self) -> PickParams {
        let mut p = self.params.clone();
        p.scale = match self.scale_mode {
            0 => Scale::None,
            1 => Scale::Auto,
            _ => Scale::Fixed(self.scale_k),
        };
        p
    }
}

impl RingsTab {
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        current: Option<&Path>,
        cal: Option<Calibration>,
        colormap: Colormap,
    ) {
        self.poll_job();
        egui::Panel::left("rings_controls")
            .min_size(250.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .show(ui, |ui| self.controls(ui, ctx, current, cal, colormap));
            });
        egui::CentralPanel::default()
            .show(ui, |ui| self.image_and_results(ui, ctx, current, colormap));
    }

    fn controls(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        current: Option<&Path>,
        cal: Option<Calibration>,
        colormap: Colormap,
    ) {
        ui.heading("1. Pick");
        ui.label("Methods");
        ui.horizontal_wrapped(|ui| {
            for m in Method::ALL {
                let mut on = self.params.methods.contains(&m);
                if ui
                    .checkbox(&mut on, m.name())
                    .on_hover_text(m.describe())
                    .changed()
                {
                    if on {
                        self.params.methods.push(m);
                        self.params.methods.sort();
                    } else {
                        self.params.methods.retain(|&x| x != m);
                    }
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("Lateral scale");
            egui::ComboBox::from_id_salt("rings_scale")
                .selected_text(["None", "Auto", "Fixed"][self.scale_mode])
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.scale_mode, 0, "None");
                    ui.selectable_value(&mut self.scale_mode, 1, "Auto");
                    ui.selectable_value(&mut self.scale_mode, 2, "Fixed");
                });
            if self.scale_mode == 2 {
                ui.add(egui::DragValue::new(&mut self.scale_k).range(1.0..=20.0).speed(0.05).prefix("k "));
            }
        })
        .response
        .on_hover_text(
            "The methods are tuned for rings of ~10 nm. Larger rings are detected with lateral lengths shown 1/k \
             as long and the result scaled back. Auto estimates k from the image.",
        );
        ui.horizontal(|ui| {
            ui.label("Diameter");
            ui.add(
                egui::DragValue::new(&mut self.params.d_min_nm)
                    .range(1.0..=1000.0)
                    .speed(0.2)
                    .suffix(" nm"),
            );
            ui.label("–");
            ui.add(
                egui::DragValue::new(&mut self.params.d_max_nm)
                    .range(2.0..=2000.0)
                    .speed(0.5)
                    .suffix(" nm"),
            );
        });
        let range_ok = self.params.d_min_nm < self.params.d_max_nm;
        if !range_ok {
            ui.colored_label(WARN_RED, "The minimum diameter must be below the maximum.");
        }
        let can_pick =
            current.is_some() && range_ok && !self.busy() && !self.params.methods.is_empty();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(can_pick, egui::Button::new("Pick (current file)"))
                .clicked()
            {
                self.start_pick(ctx, current.unwrap().to_path_buf(), cal);
            }
            if let Some(job) = &self.job {
                if job.what == "Pick" && ui.button("Cancel").clicked() {
                    job.cancel.store(true, Ordering::Relaxed);
                }
                ui.spinner();
                ui.label(format!(
                    "{} {:.0} s",
                    job.what,
                    job.started.elapsed().as_secs_f64()
                ));
                ctx.request_repaint_after(std::time::Duration::from_millis(500));
            }
        });
        if let Some(job) = &self.job {
            for l in job
                .log
                .iter()
                .rev()
                .take(12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
            {
                ui.small(l);
            }
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.busy(), egui::Button::new("Load session…"))
                .clicked()
            {
                let mut d = rfd::FileDialog::new().add_filter("Ring session", &["json"]);
                if let Some(p) = current {
                    if let Some(dir) = p.parent() {
                        d = d.set_directory(dir);
                    }
                }
                if let Some(p) = d.pick_file() {
                    match Session::load(&p).and_then(Tune::from_session) {
                        Ok(t) => {
                            self.threshold = t.threshold;
                            self.status = format!("loaded {}", p.display());
                            self.tune = Some(t);
                            self.reset_view();
                        }
                        Err(e) => self.status = e,
                    }
                }
            }
            let has = self.tune.is_some();
            if ui
                .add_enabled(has, egui::Button::new("Save session…"))
                .clicked()
            {
                self.save_session();
            }
        });
        if !self.status.is_empty() {
            ui.label(&self.status);
        }

        let Some(t) = &mut self.tune else { return };
        ui.separator();
        ui.heading("2. Reject");
        let counts: Vec<String> = t
            .method_counts
            .iter()
            .map(|(m, n)| format!("{m} {n}"))
            .collect();
        ui.small(format!("detections: {}", counts.join(", ")));
        if t.lateral_scale != 1.0 {
            ui.small(format!("lateral scale ×{:.2}", t.lateral_scale));
        }
        let mut th = t.threshold;
        if ui
            .add(egui::Slider::new(&mut th, 0.0..=1.0).text("sensitivity").step_by(0.01))
            .on_hover_text("Score threshold. The score is the strength of agreement between methods (0–1). 0.3 ≈ two votes.")
            .changed()
        {
            t.threshold = th;
            self.threshold = th;
            t.reaccept();
            t.edit_gen += 1;
            t.final_stale = t.final_result.is_some();
        }
        let n_on = t.candidates.iter().filter(|c| t.is_on(c.id)).count();
        ui.label(format!(
            "{} candidates · {} on ({} auto, {} turned off, {} turned on, {} added, {} moved, {} resized)",
            t.candidates.len(),
            n_on + t.edits.added.len(),
            t.accepted.len(),
            t.edits.off.len(),
            t.edits.on.len(),
            t.edits.added.len(),
            t.edits.moved.len(),
            t.edits.resized.len()
        ));
        ui.checkbox(&mut self.show_rejected, "Show rejected candidates");
        ui.small(
            "Click a ring (or Del over it): remove · click a red one: turn it back on\n\
             Drag the centre: move · drag the rim: resize\n\
             Shift+drag: draw a ring · Shift+click: add one (size found by the fit)\n\
             N: next ambiguous · X: flip it · Z: undo\n\
             With \"Show final\" on, these edit the final rings directly.",
        );
        if let Some(i) = t.highlight {
            if let Some(c) = t.candidates.get(i) {
                ui.group(|ui| {
                    ui.label(format!("candidate #{}  score {:.2}", c.id, t.score[i]));
                    let ms: Vec<&str> = c.methods.iter().map(|m| m.name()).collect();
                    ui.small(format!("methods {}", ms.join(" ")));
                    ui.small(format!(
                        "d_center {:.2} nm · d_outer {}",
                        c.d_center_nm,
                        opt_nm(c.d_outer_nm)
                    ));
                    if let Some(w) = t.why.get(&c.id) {
                        ui.small(format!("auto: rejected ({w})"));
                    } else {
                        ui.small("auto: accepted");
                    }
                    ui.small(if t.is_on(c.id) { "now: on" } else { "now: off" });
                });
            }
        }

        ui.separator();
        ui.heading("3. Finalize");
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.job.is_some(), egui::Button::new("Finalize")).on_hover_text("Centre fit on the rim ridge, then shape fit (circle + harmonics)").clicked() {
                self.start_finalize(ctx);
            }
            ui.checkbox(&mut self.shape_fit, "shape fit").on_hover_text(
                "Fit the rim ridge as circle + harmonic distortion (slower: tens of seconds for hundreds of large rings)",
            );
            ui.checkbox(&mut self.show_final, "Show final");
        });
        ui.checkbox(&mut self.refit_hand, "refit rings placed by hand").on_hover_text(
            "Off: rings you moved, resized or drew are kept exactly as drawn (cyan). On: they are fitted to the rim like the others.",
        );
        let Some(t) = &self.tune else { return };
        if let Some(fr) = &t.final_result {
            if t.final_stale {
                ui.colored_label(YELLOW, "Edits changed since the last Finalize.");
            }
            ui.label(format!("{} rings", fr.rings.len()));
            ui.horizontal(|ui| {
                if ui.button("Export CSV…").clicked() {
                    self.export_csv();
                }
                if ui.button("Save overlay PNG…").clicked() {
                    self.export_png(colormap);
                }
            });
        }
        ui.separator();
        ui.heading("4. ImageJ / Fiji");
        ui.horizontal(|ui| {
            if ui
                .button("Export ROIs (.zip)…")
                .on_hover_text("ROI set for the ROI Manager: the final rings, or the current selection before Finalize")
                .clicked()
            {
                self.export_roi();
            }
        });
        ui.checkbox(
            &mut self.roi_contour,
            "shape contour as polygon (else circle)",
        );
        ui.checkbox(
            &mut self.roi_tif,
            "also save the image (.tif, calibrated in nm)",
        );
    }

    fn save_session(&mut self) {
        let Some(t) = &self.tune else { return };
        let mut d = rfd::FileDialog::new().add_filter("Ring session", &["json"]);
        if let Some(src) = &t.source {
            let p = session_path_for(src);
            if let Some(dir) = p.parent() {
                d = d.set_directory(dir);
            }
            if let Some(name) = p.file_name() {
                d = d.set_file_name(name.to_string_lossy());
            }
        }
        if let Some(p) = d.save_file() {
            self.status = match t.to_session().save(&p) {
                Ok(()) => format!("saved {}", p.display()),
                Err(e) => e,
            };
        }
    }

    fn export_csv(&mut self) {
        let Some(t) = &self.tune else { return };
        let Some(fr) = &t.final_result else { return };
        let Some(p) = ask_save_path(t.source.as_deref(), "_rings", "CSV", "csv") else {
            return;
        };
        let mut s = String::from(
            "id,x_nm,y_nm,d_center_nm,d_outer_nm,d_inner_nm,rim_height_nm,dip_nm,axis_ratio,completeness,resid_nm,\
             at_edge,methods,manual_moved,added,hand,shape_order,d_mean_nm,d_area_nm,perimeter_nm,feret_max_nm,feret_min_nm\n",
        );
        for g in &fr.rings {
            let sh = g.shape.as_ref();
            s += &format!(
                "{},{:.4},{:.4},{:.4},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
                g.id.map(|i| i.to_string()).unwrap_or_default(),
                g.x_nm,
                g.y_nm,
                g.d_center_nm,
                opt_csv(g.d_outer_nm),
                opt_csv(g.d_inner_nm),
                num(g.rim_height_nm),
                num(g.dip_nm),
                num(g.axis_ratio),
                num(g.completeness),
                num(g.resid_nm),
                g.at_edge,
                g.methods.join(" "),
                g.manual_moved,
                g.added,
                g.hand,
                sh.map(|s| s.order.to_string()).unwrap_or_default(),
                opt_csv(sh.map(|s| s.d_mean_nm)),
                opt_csv(sh.map(|s| s.d_area_nm)),
                opt_csv(sh.map(|s| s.perimeter_nm)),
                opt_csv(sh.map(|s| s.feret_max_nm)),
                opt_csv(sh.map(|s| s.feret_min_nm)),
            );
        }
        self.status = match std::fs::write(&p, s) {
            Ok(()) => format!("wrote {}", p.display()),
            Err(e) => format!("{}: {e}", p.display()),
        };
    }

    /// ImageJ ROI set (zip of .roi): the final rings, or before Finalize the rings that are on (added rings
    /// without a size are skipped). Optionally the image as a calibrated 32-bit TIFF next to it.
    fn export_roi(&mut self) {
        let Some(t) = &self.tune else { return };
        let rois = roi_list(t, self.roi_contour);
        let skipped = if t.final_result.is_none() {
            t.edits.added.iter().filter(|a| a.d_nm.is_none()).count()
        } else {
            0
        };
        if rois.is_empty() {
            self.status = "No rings to export.".into();
            return;
        }
        let stem = t
            .source
            .as_deref()
            .map_or_else(|| "rings".into(), export_stem);
        let Some(p) = ask_save_path(t.source.as_deref(), "_RoiSet", "ImageJ ROI set", "zip") else {
            return;
        };
        let entries: Vec<(String, Vec<u8>)> = rois
            .iter()
            .map(|(n, r)| (format!("{n}.roi"), r.encode_named(n)))
            .collect();
        if let Err(e) = std::fs::write(&p, imagej::zip_stored(&entries)) {
            self.status = format!("{}: {e}", p.display());
            return;
        }
        let mut msg = format!("wrote {} ROIs to {}", rois.len(), p.display());
        if self.roi_tif {
            let zip_stem = p
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| stem.clone());
            let tif_name = format!(
                "{}.tif",
                zip_stem.strip_suffix("_RoiSet").unwrap_or(&zip_stem)
            );
            let tif = p.with_file_name(tif_name);
            let data: Vec<f32> = t.zs.data.iter().map(|&v| v as f32).collect();
            match std::fs::write(&tif, imagej::float_tiff(t.zs.w, t.zs.h, &data, t.nm_per_px)) {
                Ok(()) => msg += &format!(" and the image to {}", tif.display()),
                Err(e) => msg += &format!("; {}: {e}", tif.display()),
            }
        }
        if skipped > 0 {
            msg += &format!(
                " ({skipped} added ring(s) without a size skipped: run Finalize or draw them)"
            );
        }
        if t.final_stale {
            msg += " — edits changed since the last Finalize; these are the finalized rings";
        }
        self.status = msg;
    }

    fn export_png(&mut self, colormap: Colormap) {
        let Some(t) = &self.tune else { return };
        let Some(fr) = &t.final_result else { return };
        let Some(p) = ask_save_path(t.source.as_deref(), "_rings", "PNG", "png") else {
            return;
        };
        self.status = match overlay_png(t, &fr.rings, colormap, &p) {
            Ok(()) => format!("wrote {}", p.display()),
            Err(e) => e,
        };
    }

    fn image_and_results(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        current: Option<&Path>,
        colormap: Colormap,
    ) {
        let Some(t) = &mut self.tune else {
            ui.label("Open a file and press Pick, or load a saved session.");
            return;
        };
        ui.horizontal_wrapped(|ui| {
            let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
            let shown = t.source.as_deref().and_then(name);
            ui.label("Rings of:");
            ui.strong(shown.as_deref().unwrap_or("(unknown file)"));
            // Compared by name: a session may have been moved with its data.
            if current.is_some() && current.and_then(name) != shown {
                ui.colored_label(
                    WARN_RED,
                    "⚠ Not the selected file — press Pick to detect rings in that one.",
                );
            }
        });
        for w in t.warnings.iter().take(4) {
            ui.small(w);
        }
        if t.texture.as_ref().is_none_or(|(c, _)| *c != colormap) {
            let data: Vec<f32> = t.zs.data.iter().map(|&v| v as f32).collect();
            let ci = to_color_image(&data, t.zs.h, t.zs.w, colormap, t.z_range.0, t.z_range.1);
            let tex = ctx.load_texture("rings_zs", ci, TextureOptions::NEAREST);
            t.texture = Some((colormap, tex));
        }
        let has_final = t.final_result.is_some();
        let avail = ui.available_size();
        let hist_h = if has_final { 180.0 } else { 0.0 };
        let side = (avail.x.min(avail.y - hist_h) - 10.0).max(100.0);
        let aspect = t.zs.w as f32 / t.zs.h as f32;
        let size = if aspect >= 1.0 {
            Vec2::new(side, side / aspect)
        } else {
            Vec2::new(side * aspect, side)
        };
        let (response, painter) = ui.allocate_painter(size, egui::Sense::click_and_drag());
        let rect = response.rect;
        let (w, h) = (t.zs.w as f32, t.zs.h as f32);
        let origin = Pos2::new(
            rect.center().x + self.pan.x - rect.width() * self.zoom * 0.5,
            rect.center().y + self.pan.y - rect.height() * self.zoom * 0.5,
        );
        let scale = rect.width() * self.zoom / w;
        let to_screen = |x: f64, y: f64| {
            Pos2::new(
                origin.x + (x as f32 + 0.5) * scale,
                origin.y + (y as f32 + 0.5) * scale,
            )
        };
        let to_px = |p: Pos2| {
            (
                ((p.x - origin.x) / scale - 0.5) as f64,
                ((p.y - origin.y) / scale - 0.5) as f64,
            )
        };

        // zoom
        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 && response.hovered() {
            let factor = (1.0 + scroll * 0.001).clamp(0.8, 1.25);
            let cursor = response.hover_pos().unwrap_or(rect.center()) - rect.center();
            zoom_toward(&mut self.zoom, &mut self.pan, cursor, factor, 0.2..=60.0);
        }

        // editing: before Finalize the candidates and added rings, after it (with "Show final") the final rings
        let direct = self.show_final && t.final_result.is_some();
        let show_rejected = self.show_rejected;
        let tol = (5.0 / scale as f64).max(0.5);
        let refs = t.visible(direct, show_rejected);
        let hover = if self.drag.is_none() {
            response
                .hover_pos()
                .and_then(|p| hit_test(t, &refs, to_px(p), tol))
        } else {
            None
        };
        if let Some((r, g)) = hover {
            ctx.set_cursor_icon(match (t.ref_on(r), g) {
                (true, Grip::Centre) => egui::CursorIcon::Move,
                (true, Grip::Rim) => egui::CursorIcon::ResizeNwSe,
                _ => egui::CursorIcon::PointingHand,
            });
        }
        // Shift as it was when the button went down / up (a quick Shift+click may be released before this frame)
        let mut shift = ctx.input(|i| i.modifiers.shift);
        ctx.input(|i| {
            for e in &i.events {
                if let egui::Event::PointerButton {
                    pressed, modifiers, ..
                } = e
                {
                    if *pressed {
                        self.press_shift = modifiers.shift;
                    }
                    shift |= modifiers.shift;
                }
            }
        });
        shift |= self.press_shift;
        if response.drag_started() {
            let start = ctx
                .input(|i| i.pointer.press_origin())
                .or(response.interact_pointer_pos());
            if let Some(p) = start {
                let px = to_px(p);
                self.drag = Some(if shift {
                    DragOp::Draw {
                        cx: px.0,
                        cy: px.1,
                        r: 0.0,
                    }
                } else {
                    match hit_test(t, &refs, px, tol) {
                        Some((r, Grip::Centre)) if t.ref_on(r) => {
                            t.push_undo(direct);
                            let (cx, cy, _) = t.geom(r).unwrap();
                            DragOp::Move {
                                r,
                                dx: cx - px.0,
                                dy: cy - px.1,
                            }
                        }
                        Some((r, Grip::Rim)) if t.ref_on(r) => {
                            t.push_undo(direct);
                            DragOp::Resize(r)
                        }
                        _ => DragOp::Pan,
                    }
                });
            }
        }
        if response.dragged() {
            let cur = response.interact_pointer_pos().map(to_px);
            match (&mut self.drag, cur) {
                (Some(DragOp::Move { r, dx, dy }), Some(px)) => {
                    if let Some((_, _, rad)) = t.geom(*r) {
                        t.set_geom(*r, px.0 + *dx, px.1 + *dy, rad);
                    }
                }
                (Some(DragOp::Resize(r)), Some(px)) => {
                    if let Some((cx, cy, _)) = t.geom(*r) {
                        t.set_geom(*r, cx, cy, (px.0 - cx).hypot(px.1 - cy));
                    }
                }
                (Some(DragOp::Draw { cx, cy, r }), Some(px)) => *r = (px.0 - *cx).hypot(px.1 - *cy),
                _ => self.pan += response.drag_delta(),
            }
        }
        if response.drag_stopped() {
            if let Some(DragOp::Draw { cx, cy, r }) = self.drag {
                if r * scale as f64 >= 4.0 {
                    let d = 2.0 * r * t.nm_per_px;
                    if let Some(m) = t.add(cx, cy, Some(d), direct) {
                        self.status = m;
                    }
                }
            }
            self.drag = None;
        }
        if response.clicked() {
            if let Some(p) = response.interact_pointer_pos() {
                let px = to_px(p);
                if shift {
                    if let Some(m) = t.add(px.0, px.1, None, direct) {
                        self.status = m;
                    }
                } else if let Some((r, _)) = hit_test(t, &refs, px, tol) {
                    t.delete(r, direct);
                }
            }
        }
        // keys (only when no text field has focus)
        let typing = ctx.memory(|m| m.focused().is_some());
        if !typing && ui.ui_contains_pointer() {
            if ctx.input(|i| i.key_pressed(Key::N)) && !t.candidates.is_empty() {
                let order = tune::ambiguous_order(&t.score, t.threshold);
                t.amb_pos %= order.len();
                let i = order[t.amb_pos];
                t.amb_pos += 1;
                t.highlight = Some(i);
                let (cx, cy) = t.center(&t.candidates[i]);
                // bring it into view
                let sp = to_screen(cx, cy);
                if !rect.contains(sp) {
                    self.pan += rect.center() - sp;
                }
            }
            if ctx.input(|i| i.key_pressed(Key::X)) {
                if let Some(i) = t.highlight {
                    t.flip_candidate(i, direct);
                }
            }
            if ctx.input(|i| i.key_pressed(Key::Z)) {
                t.undo();
            }
            if ctx.input(|i| i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace)) {
                if let Some((r, _)) = hover {
                    t.delete(r, direct);
                }
            }
        }

        // draw
        let painter = painter.with_clip_rect(rect);
        if let Some((_, tex)) = &t.texture {
            painter.image(
                tex.id(),
                egui::Rect::from_min_size(origin, Vec2::new(w * scale, h * scale)),
                egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let refs = t.visible(direct, show_rejected);
        let hl_id = t.highlight.and_then(|i| t.candidates.get(i)).map(|c| c.id);
        for &r in &refs {
            let Some((cx, cy, rad)) = t.geom(r) else {
                continue;
            };
            let sp = to_screen(cx, cy);
            let rs = rad as f32 * scale;
            let mut dashed = false;
            let mut shape = None;
            let mut is_hl = false;
            let (col, mut width): (Color32, f32) = match r {
                RingRef::Cand(i) => {
                    let c = &t.candidates[i];
                    is_hl = hl_id == Some(c.id);
                    if !t.is_on(c.id) {
                        (RED.gamma_multiply(0.85), 1.2)
                    } else if t.edits.moved.contains_key(&c.id)
                        || t.edits.resized.contains_key(&c.id)
                    {
                        (CYAN, 1.5)
                    } else {
                        (GREEN, 1.5)
                    }
                }
                RingRef::Added(uid) => {
                    dashed = t
                        .edits
                        .added
                        .iter()
                        .any(|a| a.uid == uid && a.d_nm.is_none());
                    (CYAN, 1.5)
                }
                RingRef::Final(k) => {
                    let g = &t.final_result.as_ref().unwrap().rings[k];
                    is_hl = g.id.is_some() && g.id == hl_id;
                    shape = g.shape.as_ref();
                    if g.hand {
                        (CYAN, 1.4)
                    } else if g.resid_nm < 0.0 {
                        (YELLOW, 1.2)
                    } else {
                        (GREEN, 1.2)
                    }
                }
            };
            let hovered = hover.filter(|h| h.0 == r);
            if hovered.is_some() {
                width += 1.2;
            }
            let rim_col = if matches!(hovered, Some((_, Grip::Rim))) {
                Color32::WHITE
            } else {
                col
            };
            if dashed {
                let pts: Vec<Pos2> = (0..=48)
                    .map(|k| sp + rs * Vec2::angled(k as f32 * std::f32::consts::TAU / 48.0))
                    .collect();
                painter.extend(egui::Shape::dashed_line(
                    &pts,
                    Stroke::new(width, rim_col),
                    4.0,
                    3.0,
                ));
            } else {
                painter.circle_stroke(sp, rs, Stroke::new(width, rim_col));
            }
            if matches!(r, RingRef::Added(_)) || matches!(hovered, Some((_, Grip::Centre))) {
                let s = 4.0;
                let cc = if hovered.is_some() {
                    Color32::WHITE
                } else {
                    col
                };
                painter.line_segment(
                    [sp - Vec2::splat(s), sp + Vec2::splat(s)],
                    Stroke::new(2.0_f32, cc),
                );
                painter.line_segment(
                    [sp + Vec2::new(-s, s), sp + Vec2::new(s, -s)],
                    Stroke::new(2.0_f32, cc),
                );
            }
            if let Some(s) = shape {
                let pts: Vec<Pos2> = (0..=72)
                    .map(|k| {
                        let th = k as f64 * std::f64::consts::TAU / 72.0;
                        let r = s.radius_at(th);
                        to_screen(s.x_px + r * th.cos(), s.y_px + r * th.sin())
                    })
                    .collect();
                painter.add(egui::Shape::line(pts, Stroke::new(1.0_f32, Color32::WHITE)));
            }
            if is_hl {
                painter.circle_stroke(sp, rs + 3.0, Stroke::new(2.0_f32, YELLOW));
            }
        }
        if let Some(DragOp::Draw { cx, cy, r }) = self.drag {
            let sp = to_screen(cx, cy);
            painter.circle_stroke(sp, r as f32 * scale, Stroke::new(1.5_f32, Color32::WHITE));
            if r > 0.0 {
                painter.text(
                    sp,
                    egui::Align2::CENTER_CENTER,
                    format!("{:.1} nm", 2.0 * r * t.nm_per_px),
                    egui::FontId::proportional(12.0),
                    Color32::WHITE,
                );
            }
        }
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0_f32, Color32::BLACK),
            egui::StrokeKind::Inside,
        );
        // hover tooltip
        if let Some((r, grip)) = hover {
            let on = t.ref_on(r);
            let what = match r {
                RingRef::Cand(i) => {
                    let c = &t.candidates[i];
                    let ms: Vec<&str> = c.methods.iter().map(|m| m.name()).collect();
                    let why = t
                        .why
                        .get(&c.id)
                        .map(|w| format!("\nauto: {w}"))
                        .unwrap_or_default();
                    format!(
                        "#{}  score {:.2}\n{}\nd = {:.2} nm{}",
                        c.id,
                        t.score[i],
                        ms.join(" "),
                        t.cand_d_nm(c),
                        why
                    )
                }
                RingRef::Added(uid) => match t
                    .edits
                    .added
                    .iter()
                    .find(|a| a.uid == uid)
                    .and_then(|a| a.d_nm)
                {
                    Some(d) => format!("added by hand\nd = {d:.2} nm"),
                    None => "added by hand\nsize found at Finalize".to_string(),
                },
                RingRef::Final(k) => {
                    let g = &t.final_result.as_ref().unwrap().rings[k];
                    let name =
                        g.id.map(|i| format!("#{i}"))
                            .unwrap_or_else(|| "added".into());
                    let how = if g.hand {
                        "placed by hand"
                    } else if g.resid_nm < 0.0 {
                        "centre fit failed"
                    } else {
                        "fitted"
                    };
                    format!("{name}  {how}\nd = {:.2} nm", g.d_center_nm)
                }
            };
            let hint = match (on, grip) {
                (false, _) => "click: turn on",
                (true, Grip::Centre) => "drag: move · click / Del: remove",
                (true, Grip::Rim) => "drag: resize · click / Del: remove",
                (true, Grip::Inside) => "click / Del: remove",
            };
            response.clone().on_hover_text(format!("{what}\n{hint}"));
        }

        if let Some(fr) = &t.final_result {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.hist_mean, "shape mean diameter (else rim circle)");
                ui.checkbox(&mut self.hist_include_edge, "include rings at the edge");
            });
            histogram(ui, &fr.rings, self.hist_mean, self.hist_include_edge);
        }
    }
}

/// The ring under `px` and where on it: a centre first, then a rim, then an inside; rings that are on before
/// rejected candidates.
fn hit_test(t: &Tune, refs: &[RingRef], px: (f64, f64), tol: f64) -> Option<(RingRef, Grip)> {
    let mut best: Option<(RingRef, Grip, f64)> = None;
    for &r in refs {
        let Some((cx, cy, rad)) = t.geom(r) else {
            continue;
        };
        let on = t.ref_on(r);
        let d = (px.0 - cx).hypot(px.1 - cy);
        let rim_tol = tol.max(0.12 * rad);
        let centre = (0.4 * rad).max(tol);
        let (grip, key) = if d < centre {
            (Grip::Centre, 0.4 * d / centre)
        } else if on && (d - rad).abs() <= rim_tol {
            // where rims touch, prefer the ring the pointer is inside
            (
                Grip::Rim,
                0.4 + 0.1 * (d - rad).abs() / rim_tol + if d > rad { 0.1 } else { 0.0 },
            )
        } else if d < rad {
            (Grip::Inside, 0.6 + d / rad)
        } else {
            continue;
        };
        let key = key + if on { 0.0 } else { 10.0 };
        if best.is_none_or(|b| key < b.2) {
            best = Some((r, grip, key));
        }
    }
    best.map(|b| (b.0, b.1))
}

/// Named ImageJ ROIs (ImageJ pixel coordinates: centre of pixel `i` at `i + 0.5`).
fn roi_list(t: &Tune, contour: bool) -> Vec<(String, Roi)> {
    let mut out = vec![];
    let circle = |x: f64, y: f64, r: f64| Roi::circle(x + 0.5, y + 0.5, r);
    if let Some(fr) = &t.final_result {
        for (k, g) in fr.rings.iter().enumerate() {
            let name = match (g.id, g.added_uid) {
                (Some(id), _) => format!("{:04}-c{id}", k + 1),
                (None, Some(u)) => format!("{:04}-m{u}", k + 1),
                _ => format!("{:04}-m", k + 1),
            };
            let roi = match (&g.shape, contour) {
                (Some(s), true) => Roi::Polygon(
                    (0..72)
                        .map(|i| {
                            let th = i as f64 * std::f64::consts::TAU / 72.0;
                            let r = s.radius_at(th);
                            (s.x_px + 0.5 + r * th.cos(), s.y_px + 0.5 + r * th.sin())
                        })
                        .collect(),
                ),
                _ => circle(g.x_px, g.y_px, t.r_px(g.d_center_nm)),
            };
            out.push((name, roi));
        }
    } else {
        for c in &t.candidates {
            if t.is_on(c.id) {
                let (x, y) = t.center(c);
                out.push((
                    format!("{:04}-c{}", out.len() + 1, c.id),
                    circle(x, y, t.r_px(t.cand_d_nm(c))),
                ));
            }
        }
        for a in &t.edits.added {
            if let Some(d) = a.d_nm {
                out.push((
                    format!("{:04}-m{}", out.len() + 1, a.uid),
                    circle(a.x_px, a.y_px, t.r_px(d)),
                ));
            }
        }
    }
    out
}

fn opt_nm(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.2} nm"))
        .unwrap_or_else(|| "—".into())
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        String::new()
    }
}

fn opt_csv(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.4}")).unwrap_or_default()
}

fn histogram(ui: &mut egui::Ui, rings: &[FinalRing], mean: bool, include_edge: bool) {
    let d: Vec<f64> = rings
        .iter()
        .filter(|g| include_edge || !g.at_edge)
        .map(|g| {
            if mean {
                g.shape
                    .as_ref()
                    .map(|s| s.d_mean_nm)
                    .unwrap_or(g.d_center_nm)
            } else {
                g.d_center_nm
            }
        })
        .filter(|v| v.is_finite())
        .collect();
    if d.is_empty() {
        return;
    }
    let med = oignon_frit::stats::median(&d);
    let q1 = oignon_frit::stats::percentile(&d, 25.0);
    let q3 = oignon_frit::stats::percentile(&d, 75.0);
    ui.small(format!(
        "n = {} · median {med:.2} nm · IQR {q1:.2}–{q3:.2} nm",
        d.len()
    ));
    let lo = d.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let nb = ((d.len() as f64).sqrt().ceil() as usize).clamp(8, 40);
    let bw = ((hi - lo) / nb as f64).max(1e-3);
    let mut counts = vec![0usize; nb];
    for v in &d {
        let k = (((v - lo) / bw) as usize).min(nb - 1);
        counts[k] += 1;
    }
    let bars: Vec<Bar> = counts
        .iter()
        .enumerate()
        .map(|(k, &c)| Bar::new(lo + (k as f64 + 0.5) * bw, c as f64).width(bw * 0.95))
        .collect();
    Plot::new("rings_hist")
        .height(150.0)
        .allow_scroll(false)
        .x_axis_label("diameter (nm)")
        .y_axis_label("count")
        .show(ui, |p| {
            p.bar_chart(BarChart::new("diameter", bars).color(GREEN))
        });
}

/// Image with the final rings drawn (2× nearest upscale, at least 1024 px wide).
fn overlay_png(
    t: &Tune,
    rings: &[FinalRing],
    colormap: Colormap,
    path: &Path,
) -> Result<(), String> {
    let (w, h) = (t.zs.w, t.zs.h);
    let k = (1024 / w.max(1)).max(2);
    let data: Vec<f32> = t.zs.data.iter().map(|&v| v as f32).collect();
    let rgba = to_rgba_bytes(&data, h, w, colormap, t.z_range.0, t.z_range.1);
    let (ow, oh) = (w * k, h * k);
    let mut img = image::RgbaImage::new(ow as u32, oh as u32);
    for y in 0..oh {
        for x in 0..ow {
            let i = ((y / k) * w + x / k) * 4;
            img.put_pixel(
                x as u32,
                y as u32,
                image::Rgba([rgba[i], rgba[i + 1], rgba[i + 2], 255]),
            );
        }
    }
    let mut plot = |x: f64, y: f64, c: [u8; 4]| {
        let (xi, yi) = (x.round() as i64, y.round() as i64);
        if xi >= 0 && yi >= 0 && (xi as usize) < ow && (yi as usize) < oh {
            img.put_pixel(xi as u32, yi as u32, image::Rgba(c));
        }
    };
    let kf = k as f64;
    for g in rings {
        let c = if g.hand {
            [80, 210, 240, 255]
        } else if g.resid_nm < 0.0 {
            [250, 220, 60, 255]
        } else {
            [60, 220, 90, 255]
        };
        let r = t.r_px(g.d_center_nm) * kf;
        let n = (r * 8.0).max(64.0) as usize;
        for i in 0..n {
            let th = i as f64 * std::f64::consts::TAU / n as f64;
            plot(
                (g.x_px + 0.5) * kf + r * th.cos(),
                (g.y_px + 0.5) * kf + r * th.sin(),
                c,
            );
        }
        if let Some(s) = &g.shape {
            for i in 0..n {
                let th = i as f64 * std::f64::consts::TAU / n as f64;
                let rr = s.radius_at(th) * kf;
                plot(
                    (s.x_px + 0.5) * kf + rr * th.cos(),
                    (s.y_px + 0.5) * kf + rr * th.sin(),
                    [255, 255, 255, 255],
                );
            }
        }
    }
    img.save(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tab_with_job(rx: Receiver<JobMsg>) -> RingsTab {
        let r = PickResult {
            candidates: vec![],
            features: vec![],
            feature_names: vec![],
            methods: vec![],
            per_method: vec![],
            zs: Grid::from_f32(4, 4, &[0.0; 16]),
            sigma: 1.0,
            nm_per_px: 1.0,
            lateral_scale: 1.0,
            psf_px: 1.0,
            warnings: vec![],
            seconds_front: 0.0,
        };
        RingsTab {
            tune: Some(Tune::from_pick(None, PickParams::default(), r, 0.3)),
            job: Some(Job {
                rx,
                cancel: Arc::new(AtomicBool::new(false)),
                what: "Finalize",
                log: vec![],
                started: std::time::Instant::now(),
                edit_gen: 0,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn a_crashed_worker_frees_the_tab() {
        let (tx, rx) = channel();
        let mut tab = tab_with_job(rx);
        tab.poll_job();
        assert!(tab.busy(), "still running");
        drop(tx);
        tab.poll_job();
        assert!(!tab.busy());
        assert!(tab.status.contains("failed"), "{}", tab.status);
    }

    #[test]
    fn edits_made_during_finalize_leave_the_result_stale() {
        for edited in [false, true] {
            let (tx, rx) = channel();
            let mut tab = tab_with_job(rx);
            if edited {
                tab.tune.as_mut().unwrap().add(1.0, 1.0, Some(2.0), false);
            }
            tx.send(JobMsg::Finalized(Box::default())).unwrap();
            // The worker's sender is gone by the time its result is read.
            drop(tx);
            tab.poll_job();
            let t = tab.tune.as_ref().unwrap();
            assert!(!tab.busy() && t.final_result.is_some());
            assert_eq!(t.final_stale, edited);
        }
    }
}
