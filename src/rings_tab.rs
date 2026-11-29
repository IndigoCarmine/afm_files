//! "Rings" tab: ring (toroid) detection with oignon_frit — pick candidates with several methods, reject by a
//! sensitivity threshold and by hand, then refine (centre fit + shape fit) and look at the diameters.

use crate::calibration::Calibration;
use crate::colormap::{to_color_image, to_rgba_bytes, Colormap};
use crate::parser::load_spm_channels;
use egui::{Color32, Key, Pos2, Stroke, TextureHandle, TextureOptions, Vec2};
use egui_plot::{Bar, BarChart, Plot};
use oignon_frit::ensemble::{self, PickParams, PickResult, Progress, Scale};
use oignon_frit::front::Channel;
use oignon_frit::session::Session;
use oignon_frit::tune::{self, Edits, FinalItem, FinalResult, FinalizeParams};
use oignon_frit::{Candidate, FinalRing, Grid, Method};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

const GREEN: Color32 = Color32::from_rgb(60, 220, 90);
const RED: Color32 = Color32::from_rgb(230, 70, 70);
const CYAN: Color32 = Color32::from_rgb(80, 210, 240);
const YELLOW: Color32 = Color32::from_rgb(250, 220, 60);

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
    undo: Vec<Edits>,
    highlight: Option<usize>,
    amb_pos: usize,
    final_result: Option<FinalResult>,
    final_stale: bool,
    texture: Option<TextureHandle>,
    z_range: (f32, f32),
}

impl Tune {
    fn from_pick(source: Option<PathBuf>, params: PickParams, r: PickResult, threshold: f64) -> Self {
        let score = tune::rule_score(&r.candidates, &r.methods);
        let mut t = Self {
            source,
            params,
            method_counts: r.per_method.iter().map(|(m, mr, _)| (m.name().to_string(), mr.rings.len())).collect(),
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
            texture: None,
            z_range: (0.0, 1.0),
        };
        t.reaccept();
        t.reset_range();
        t
    }

    fn from_session(s: Session) -> Result<Self, String> {
        let zs = s.zs()?;
        let methods = s.pick_params.methods.clone();
        let score = tune::rule_score(&s.candidates, &methods);
        let final_result = s.final_rings.clone().map(|rings| FinalResult { rings, nm_per_px: s.nm_per_px, ..Default::default() });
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
            texture: None,
            z_range: (0.0, 1.0),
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
        let mut s = Session::new(self.source.as_ref().map(|p| p.display().to_string()), &self.params, &r, self.threshold);
        s.method_counts = self.method_counts.clone();
        s.edits = self.edits.clone();
        s.final_rings = self.final_result.as_ref().map(|f| f.rings.clone());
        s
    }

    fn reset_range(&mut self) {
        let data: Vec<f32> = self.zs.data.iter().map(|&v| v as f32).collect();
        let lo = data.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        self.z_range = crate::analysis::judge_display_range(&data, lo, hi);
        self.texture = None;
    }

    fn reaccept(&mut self) {
        let (acc, why) = tune::accept(&self.candidates, &self.score, self.threshold, self.nm_per_px);
        self.accepted = acc;
        self.why = why;
    }

    fn auto_on(&self, id: usize) -> bool {
        self.accepted.binary_search(&id).is_ok()
    }

    fn is_on(&self, id: usize) -> bool {
        self.edits.is_on(id, self.auto_on(id))
    }

    fn push_undo(&mut self) {
        self.undo.push(self.edits.clone());
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
        self.final_stale = self.final_result.is_some();
    }

    fn toggle(&mut self, id: usize) {
        self.push_undo();
        let auto = self.auto_on(id);
        self.edits.toggle(id, auto);
    }

    fn final_items(&self) -> Vec<FinalItem> {
        tune::apply_edits(&self.candidates, &self.accepted, &self.edits)
    }

    fn center(&self, c: &Candidate) -> (f64, f64) {
        self.edits.moved.get(&c.id).copied().unwrap_or((c.x_px, c.y_px))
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
    drag_ring: Option<usize>,
    /// file read by the running pick job
    pending_source: Option<PathBuf>,
    shape_fit: bool,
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
            drag_ring: None,
            pending_source: None,
            shape_fit: true,
        }
    }
}

fn session_path_for(spm: &Path) -> PathBuf {
    let mut s = spm.as_os_str().to_owned();
    s.push(".rings.json");
    PathBuf::from(s)
}

impl RingsTab {
    fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn start_pick(&mut self, ctx: &egui::Context, path: PathBuf, cal: Option<Calibration>) {
        let mut params = self.params.clone();
        params.scale = match self.scale_mode {
            0 => Scale::None,
            1 => Scale::Auto,
            _ => Scale::Fixed(self.scale_k),
        };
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
                    channels.push(Channel { label: c.label.clone(), image: g });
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
                        Progress::MethodDone { method, n, seconds } => format!("{method}: {n} rings ({seconds:.1} s)"),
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
        });
        self.pending_source = Some(path);
    }

    fn start_finalize(&mut self, ctx: &egui::Context) {
        let Some(t) = &self.tune else { return };
        let items = t.final_items();
        let n_items = items.len();
        let zs = t.zs.clone();
        let (f, sigma) = (t.nm_per_px, t.sigma);
        let mut fp = FinalizeParams::default();
        fp.shape_params.psf_px = Some(t.psf_px);
        fp.shape = self.shape_fit;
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
        });
    }

    fn poll_job(&mut self) {
        let Some(job) = &mut self.job else { return };
        let mut done: Option<JobMsg> = None;
        while let Ok(m) = job.rx.try_recv() {
            match m {
                JobMsg::Progress(s) => job.log.push(s),
                other => {
                    done = Some(other);
                    break;
                }
            }
        }
        let Some(msg) = done else { return };
        let what = job.what;
        self.job = None;
        match msg {
            JobMsg::Picked(r) => match *r {
                Ok(r) => {
                    let n = r.candidates.len();
                    let src = self.pending_source.take();
                    let mut t = Tune::from_pick(src, self.params_for_session(), r, self.threshold);
                    t.highlight = None;
                    self.status = format!("{n} candidates, {} accepted at {:.2}", t.accepted.len(), t.threshold);
                    self.tune = Some(t);
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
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
                    t.final_stale = false;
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
        egui::Panel::left("rings_controls").min_size(250.0).show_inside(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui, ctx, current, cal));
        });
        egui::CentralPanel::default().show_inside(ui, |ui| self.image_and_results(ui, ctx, colormap));
    }

    fn controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, current: Option<&Path>, cal: Option<Calibration>) {
        ui.heading("1. Pick");
        ui.label("Methods");
        ui.horizontal_wrapped(|ui| {
            for m in Method::ALL {
                let mut on = self.params.methods.contains(&m);
                if ui.checkbox(&mut on, m.name()).on_hover_text(m.describe()).changed() {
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
            ui.add(egui::DragValue::new(&mut self.params.d_min_nm).range(1.0..=1000.0).speed(0.2).suffix(" nm"));
            ui.label("–");
            ui.add(egui::DragValue::new(&mut self.params.d_max_nm).range(2.0..=2000.0).speed(0.5).suffix(" nm"));
        });
        let can_pick = current.is_some() && !self.busy() && !self.params.methods.is_empty();
        ui.horizontal(|ui| {
            if ui.add_enabled(can_pick, egui::Button::new("Pick (current file)")).clicked() {
                self.start_pick(ctx, current.unwrap().to_path_buf(), cal);
            }
            if let Some(job) = &self.job {
                if job.what == "Pick" && ui.button("Cancel").clicked() {
                    job.cancel.store(true, Ordering::Relaxed);
                }
                ui.spinner();
                ui.label(format!("{} {:.0} s", job.what, job.started.elapsed().as_secs_f64()));
                ctx.request_repaint_after(std::time::Duration::from_millis(500));
            }
        });
        if let Some(job) = &self.job {
            for l in job.log.iter().rev().take(12).collect::<Vec<_>>().into_iter().rev() {
                ui.small(l);
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.busy(), egui::Button::new("Load session…")).clicked() {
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
                        }
                        Err(e) => self.status = e,
                    }
                }
            }
            let has = self.tune.is_some();
            if ui.add_enabled(has, egui::Button::new("Save session…")).clicked() {
                self.save_session();
            }
        });
        if !self.status.is_empty() {
            ui.label(&self.status);
        }

        let Some(t) = &mut self.tune else { return };
        ui.separator();
        ui.heading("2. Reject");
        let counts: Vec<String> = t.method_counts.iter().map(|(m, n)| format!("{m} {n}")).collect();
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
            t.final_stale = t.final_result.is_some();
        }
        let n_on = t.candidates.iter().filter(|c| t.is_on(c.id)).count();
        ui.label(format!(
            "{} candidates · {} on ({} auto, {} turned off, {} turned on, {} added, {} moved)",
            t.candidates.len(),
            n_on + t.edits.added.len(),
            t.accepted.len(),
            t.edits.off.len(),
            t.edits.on.len(),
            t.edits.added.len(),
            t.edits.moved.len()
        ));
        ui.checkbox(&mut self.show_rejected, "Show rejected candidates");
        ui.small("Click: turn off / on · drag a centre: move\nShift+click: add a ring (click it again to remove)\nN: next ambiguous · X: flip it · Z: undo");
        if let Some(i) = t.highlight {
            if let Some(c) = t.candidates.get(i) {
                ui.group(|ui| {
                    ui.label(format!("candidate #{}  score {:.2}", c.id, t.score[i]));
                    let ms: Vec<&str> = c.methods.iter().map(|m| m.name()).collect();
                    ui.small(format!("methods {}", ms.join(" ")));
                    ui.small(format!("d_center {:.2} nm · d_outer {}", c.d_center_nm, opt_nm(c.d_outer_nm)));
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
                    self.export_png();
                }
            });
        }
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
        let Some(p) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).save_file() else { return };
        let mut s = String::from(
            "id,x_nm,y_nm,d_center_nm,d_outer_nm,d_inner_nm,rim_height_nm,dip_nm,axis_ratio,completeness,resid_nm,\
             at_edge,methods,manual_moved,added,shape_order,d_mean_nm,d_area_nm,perimeter_nm,feret_max_nm,feret_min_nm\n",
        );
        for g in &fr.rings {
            let sh = g.shape.as_ref();
            s += &format!(
                "{},{:.4},{:.4},{:.4},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{},{},{},{},{}\n",
                g.id.map(|i| i.to_string()).unwrap_or_default(),
                g.x_nm,
                g.y_nm,
                g.d_center_nm,
                opt_csv(g.d_outer_nm),
                opt_csv(g.d_inner_nm),
                g.rim_height_nm,
                g.dip_nm,
                g.axis_ratio,
                g.completeness,
                g.resid_nm,
                g.at_edge,
                g.methods.join(" "),
                g.manual_moved,
                g.added,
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

    fn export_png(&mut self) {
        let Some(t) = &self.tune else { return };
        let Some(fr) = &t.final_result else { return };
        let Some(p) = rfd::FileDialog::new().add_filter("PNG", &["png"]).save_file() else { return };
        self.status = match overlay_png(t, &fr.rings, &p) {
            Ok(()) => format!("wrote {}", p.display()),
            Err(e) => e,
        };
    }

    fn image_and_results(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, colormap: Colormap) {
        let Some(t) = &mut self.tune else {
            ui.label("Open a file and press Pick, or load a saved session.");
            return;
        };
        for w in t.warnings.iter().take(4) {
            ui.small(w);
        }
        if t.texture.is_none() {
            let data: Vec<f32> = t.zs.data.iter().map(|&v| v as f32).collect();
            let ci = to_color_image(&data, t.zs.h, t.zs.w, colormap, t.z_range.0, t.z_range.1);
            t.texture = Some(ctx.load_texture("rings_zs", ci, TextureOptions::NEAREST));
        }
        let has_final = t.final_result.is_some();
        let avail = ui.available_size();
        let hist_h = if has_final { 180.0 } else { 0.0 };
        let side = (avail.x.min(avail.y - hist_h) - 10.0).max(100.0);
        let aspect = t.zs.w as f32 / t.zs.h as f32;
        let size = if aspect >= 1.0 { Vec2::new(side, side / aspect) } else { Vec2::new(side * aspect, side) };
        let (response, painter) = ui.allocate_painter(size, egui::Sense::click_and_drag());
        let rect = response.rect;
        let (w, h) = (t.zs.w as f32, t.zs.h as f32);
        let origin = Pos2::new(
            rect.center().x + self.pan.x - rect.width() * self.zoom * 0.5,
            rect.center().y + self.pan.y - rect.height() * self.zoom * 0.5,
        );
        let scale = rect.width() * self.zoom / w;
        let to_screen = |x: f64, y: f64| Pos2::new(origin.x + (x as f32 + 0.5) * scale, origin.y + (y as f32 + 0.5) * scale);
        let to_px = |p: Pos2| (((p.x - origin.x) / scale - 0.5) as f64, ((p.y - origin.y) / scale - 0.5) as f64);

        // zoom
        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 && response.hovered() {
            let factor = (1.0 + scroll * 0.001).clamp(0.8, 1.25);
            if let Some(cursor) = ctx.input(|i| i.pointer.hover_pos()) {
                let before = cursor - rect.center().to_vec2() - self.pan;
                self.zoom = (self.zoom * factor).clamp(0.2, 60.0);
                self.pan = cursor - rect.center().to_vec2() - before * factor;
            }
        }

        // hit test
        let hit = |t: &Tune, px: (f64, f64), centre_only: bool| -> Option<usize> {
            let mut best: Option<(usize, f64)> = None;
            for (i, c) in t.candidates.iter().enumerate() {
                let visible = t.is_on(c.id) || self.show_rejected;
                if !visible {
                    continue;
                }
                let (cx, cy) = t.center(c);
                let r = t.r_px(c.d_center_nm);
                let d = (px.0 - cx).hypot(px.1 - cy);
                let lim = if centre_only { (0.4 * r).max(1.5) } else { r };
                if d < lim && best.map(|b| d < b.1).unwrap_or(true) {
                    best = Some((i, d));
                }
            }
            best.map(|b| b.0)
        };
        let shift = ctx.input(|i| i.modifiers.shift);
        if response.drag_started() {
            if let Some(p) = response.interact_pointer_pos() {
                self.drag_ring = if shift { None } else { hit(t, to_px(p), true) };
                if let Some(i) = self.drag_ring {
                    if !t.is_on(t.candidates[i].id) {
                        self.drag_ring = None;
                    } else {
                        t.push_undo();
                    }
                }
            }
        }
        if response.dragged() {
            match self.drag_ring {
                Some(i) => {
                    if let Some(p) = response.interact_pointer_pos() {
                        let id = t.candidates[i].id;
                        let (x, y) = to_px(p);
                        t.edits.moved.insert(id, (x, y));
                    }
                }
                None => self.pan += response.drag_delta(),
            }
        }
        if response.drag_stopped() {
            self.drag_ring = None;
        }
        if response.clicked() {
            if let Some(p) = response.interact_pointer_pos() {
                let px = to_px(p);
                if shift {
                    let near = t.edits.added.iter().position(|a| (a.0 - px.0).hypot(a.1 - px.1) < 3.0_f64.max(4.0 / scale as f64));
                    t.push_undo();
                    match near {
                        Some(k) => {
                            t.edits.added.remove(k);
                        }
                        None => t.edits.added.push(px),
                    }
                } else if let Some(i) = hit(t, px, false) {
                    let id = t.candidates[i].id;
                    t.toggle(id);
                    t.highlight = Some(i);
                }
            }
        }
        // keys (only when no text field has focus)
        let typing = ctx.memory(|m| m.focused().is_some());
        if !typing && response.hovered() || !typing && ui.ui_contains_pointer() {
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
                    let id = t.candidates[i].id;
                    t.toggle(id);
                }
            }
            if ctx.input(|i| i.key_pressed(Key::Z)) {
                if let Some(e) = t.undo.pop() {
                    t.edits = e;
                    t.final_stale = t.final_result.is_some();
                }
            }
        }

        // draw
        let painter = painter.with_clip_rect(rect);
        if let Some(tex) = &t.texture {
            painter.image(
                tex.id(),
                egui::Rect::from_min_size(origin, Vec2::new(w * scale, h * scale)),
                egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let show_final = self.show_final && t.final_result.is_some();
        for (i, c) in t.candidates.iter().enumerate() {
            let on = t.is_on(c.id);
            let (cx, cy) = t.center(c);
            let r = t.r_px(c.d_center_nm) as f32 * scale;
            let sp = to_screen(cx, cy);
            if on {
                if !show_final {
                    painter.circle_stroke(sp, r, Stroke::new(1.5_f32, GREEN));
                }
            } else if self.show_rejected {
                painter.circle_stroke(sp, r, Stroke::new(1.2_f32, RED.gamma_multiply(0.85)));
            }
            if t.highlight == Some(i) {
                painter.circle_stroke(sp, r + 3.0, Stroke::new(2.0_f32, YELLOW));
            }
        }
        for &(x, y) in &t.edits.added {
            let sp = to_screen(x, y);
            let s = 4.0;
            painter.line_segment([sp - Vec2::splat(s), sp + Vec2::splat(s)], Stroke::new(2.0_f32, CYAN));
            painter.line_segment([sp + Vec2::new(-s, s), sp + Vec2::new(s, -s)], Stroke::new(2.0_f32, CYAN));
        }
        if show_final {
            if let Some(fr) = &t.final_result {
                for g in &fr.rings {
                    let sp = to_screen(g.x_px, g.y_px);
                    let col = if g.resid_nm < 0.0 { YELLOW } else { GREEN };
                    painter.circle_stroke(sp, t.r_px(g.d_center_nm) as f32 * scale, Stroke::new(1.2_f32, col));
                    if let Some(s) = &g.shape {
                        let pts: Vec<Pos2> = (0..=72)
                            .map(|k| {
                                let th = k as f64 * std::f64::consts::TAU / 72.0;
                                let r = s.radius_at(th);
                                to_screen(s.x_px + r * th.cos(), s.y_px + r * th.sin())
                            })
                            .collect();
                        painter.add(egui::Shape::line(pts, Stroke::new(1.0_f32, Color32::WHITE)));
                    }
                }
            }
        }
        painter.rect_stroke(rect, 0.0, Stroke::new(1.0_f32, Color32::BLACK), egui::StrokeKind::Inside);
        // hover tooltip
        if let Some(p) = response.hover_pos() {
            if let Some(i) = hit(t, to_px(p), false) {
                let c = &t.candidates[i];
                let ms: Vec<&str> = c.methods.iter().map(|m| m.name()).collect();
                let why = t.why.get(&c.id).map(|w| format!("\nauto: {w}")).unwrap_or_default();
                response.clone().on_hover_text(format!(
                    "#{}  score {:.2}\n{}\nd = {:.2} nm{}",
                    c.id,
                    t.score[i],
                    ms.join(" "),
                    c.d_center_nm,
                    why
                ));
            }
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

fn opt_nm(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.2} nm")).unwrap_or_else(|| "—".into())
}

fn opt_csv(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.4}")).unwrap_or_default()
}

fn histogram(ui: &mut egui::Ui, rings: &[FinalRing], mean: bool, include_edge: bool) {
    let d: Vec<f64> = rings
        .iter()
        .filter(|g| include_edge || !g.at_edge)
        .map(|g| if mean { g.shape.as_ref().map(|s| s.d_mean_nm).unwrap_or(g.d_center_nm) } else { g.d_center_nm })
        .filter(|v| v.is_finite())
        .collect();
    if d.is_empty() {
        return;
    }
    let med = oignon_frit::stats::median(&d);
    let q1 = oignon_frit::stats::percentile(&d, 25.0);
    let q3 = oignon_frit::stats::percentile(&d, 75.0);
    ui.small(format!("n = {} · median {med:.2} nm · IQR {q1:.2}–{q3:.2} nm", d.len()));
    let lo = d.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let nb = ((d.len() as f64).sqrt().ceil() as usize).clamp(8, 40);
    let bw = ((hi - lo) / nb as f64).max(1e-3);
    let mut counts = vec![0usize; nb];
    for v in &d {
        let k = (((v - lo) / bw) as usize).min(nb - 1);
        counts[k] += 1;
    }
    let bars: Vec<Bar> = counts.iter().enumerate().map(|(k, &c)| Bar::new(lo + (k as f64 + 0.5) * bw, c as f64).width(bw * 0.95)).collect();
    Plot::new("rings_hist")
        .height(150.0)
        .allow_scroll(false)
        .x_axis_label("diameter (nm)")
        .y_axis_label("count")
        .show(ui, |p| p.bar_chart(BarChart::new("diameter", bars).color(GREEN)));
}

/// Image with the final rings drawn (2× nearest upscale, at least 1024 px wide).
fn overlay_png(t: &Tune, rings: &[FinalRing], path: &Path) -> Result<(), String> {
    let (w, h) = (t.zs.w, t.zs.h);
    let k = (1024 / w.max(1)).max(2);
    let data: Vec<f32> = t.zs.data.iter().map(|&v| v as f32).collect();
    let rgba = to_rgba_bytes(&data, h, w, Colormap::AfmHot, t.z_range.0, t.z_range.1);
    let (ow, oh) = (w * k, h * k);
    let mut img = image::RgbaImage::new(ow as u32, oh as u32);
    for y in 0..oh {
        for x in 0..ow {
            let i = ((y / k) * w + x / k) * 4;
            img.put_pixel(x as u32, y as u32, image::Rgba([rgba[i], rgba[i + 1], rgba[i + 2], 255]));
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
        let c = if g.resid_nm < 0.0 { [250, 220, 60, 255] } else { [60, 220, 90, 255] };
        let r = t.r_px(g.d_center_nm) * kf;
        let n = (r * 8.0).max(64.0) as usize;
        for i in 0..n {
            let th = i as f64 * std::f64::consts::TAU / n as f64;
            plot((g.x_px + 0.5) * kf + r * th.cos(), (g.y_px + 0.5) * kf + r * th.sin(), c);
        }
        if let Some(s) = &g.shape {
            for i in 0..n {
                let th = i as f64 * std::f64::consts::TAU / n as f64;
                let rr = s.radius_at(th) * kf;
                plot((s.x_px + 0.5) * kf + rr * th.cos(), (s.y_px + 0.5) * kf + rr * th.sin(), [255, 255, 255, 255]);
            }
        }
    }
    img.save(path).map_err(|e| format!("{}: {e}", path.display()))
}
