use afm_files::analysis::{aspect_error, export_afm_image};
use afm_files::calibration::{Calibration, CalibrationTable};
use afm_files::colormap::{to_color_image, to_rgba_bytes};
use afm_files::name_filter::NameFilter;
use afm_files::parser::{load_spm, ChannelInfo, SpmImage};
use afm_files::view::WARN_RED;
use afm_files::view3d::{OrbitalCamera, SurfaceRenderer};
use afm_files::{AfmImageView, Colormap};
use egui::{TextureHandle, TextureOptions};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(PartialEq)]
enum Tab {
    View,
    HeightAnalysis,
    Analysis,
    View3D,
    Rings,
}

#[derive(PartialEq, Clone)]
enum ProfileFilter {
    None,
    Gaussian,
    Custom,
}

pub struct AfmViewerApp {
    // File browser
    folder: Option<PathBuf>,
    files: Vec<PathBuf>,
    selected: Option<usize>,
    name_filter: String,

    // Loaded image state. The file's metadata (instrument, calibration,
    // channels) stays here; the height grid itself is shown — together with
    // colormap, Z range, pan/zoom, the line profile and the status line — by
    // the library's reusable viewer widget.
    image: Option<SpmImage>,
    view: AfmImageView,
    load_error: Option<String>,

    // Channel selection
    channel_idx: usize,
    available_channels: Vec<ChannelInfo>,

    // Display controls
    flatten_order: Option<u32>,
    smooth_sigma: f32,
    rolling_ball: bool,
    rolling_ball_radius: u32,

    // Export options
    show_scale_bar: bool,

    // Per-instrument XY calibration. `calibration` is what is applied to loaded
    // images; `calibration_draft` holds the dialog's unsaved edits while it is
    // open, so abandoning them cannot change how the next file is scaled.
    calibration: CalibrationTable,
    calibration_draft: Option<CalibrationTable>,
    show_calibration_window: bool,

    // Tab
    tab: Tab,

    // Image filter (Analysis tab)
    profile_filter: ProfileFilter,
    filter_sigma: f32,
    custom_kernel_str: String,
    custom_kernel: Vec<f32>,
    analysis_texture: Option<TextureHandle>,
    analysis_texture_dirty: bool,

    // 3D view
    gl: Option<Arc<glow::Context>>,
    camera: OrbitalCamera,
    renderer: Option<Arc<Mutex<SurfaceRenderer>>>,
    z_exaggeration: f32,
    image_gen: u64,
    // Cheap signature of the inputs the mesh depends on; when it changes the
    // mesh is rebuilt. (z values stored as bits to keep the key Copy + Eq.)
    mesh_key: Option<(u64, Colormap, u32, u32, u32)>,
    // 3D image export: a requested save path is consumed by the paint callback
    // (where the GL context is current); the outcome is reported back here.
    export_request: Option<PathBuf>,
    export_status: Arc<Mutex<Option<(String, bool)>>>,

    // Ring detection (oignon_frit)
    rings: crate::rings_tab::RingsTab,
}

impl Default for AfmViewerApp {
    fn default() -> Self {
        Self {
            folder: None,
            files: vec![],
            selected: None,
            name_filter: String::new(),
            image: None,
            view: AfmImageView::new(),
            load_error: None,
            channel_idx: 0,
            available_channels: vec![],
            flatten_order: Some(2),
            smooth_sigma: 0.0,
            rolling_ball: false,
            rolling_ball_radius: 30,
            show_scale_bar: true,
            // Loading from disk belongs in `new`, not here: tests construct the
            // app via `Default` and must not touch the user's config file.
            calibration: CalibrationTable::default(),
            calibration_draft: None,
            show_calibration_window: false,
            tab: Tab::View,
            profile_filter: ProfileFilter::None,
            filter_sigma: 1.0,
            custom_kernel_str: "1,2,1".to_string(),
            custom_kernel: vec![1.0, 2.0, 1.0],
            analysis_texture: None,
            analysis_texture_dirty: false,
            gl: None,
            camera: OrbitalCamera::default(),
            renderer: None,
            z_exaggeration: 0.6,
            image_gen: 0,
            mesh_key: None,
            export_request: None,
            export_status: Arc::new(Mutex::new(None)),
            rings: crate::rings_tab::RingsTab::default(),
        }
    }
}

impl AfmViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            // Available when eframe runs on the glow backend (the default).
            gl: cc.gl.clone(),
            calibration: CalibrationTable::load(),
            ..Self::default()
        }
    }
}

// ── helpers ───────────────────────────────────────────────────────────────────

/// Title of the calibration dialog. The window's `Id` is derived from it, and
/// the tests look the window up by that `Id`, so both sides read it from here
/// rather than repeating the string and drifting apart.
const CALIBRATION_WINDOW_TITLE: &str = "Calibration";

const FILTER_HELP: &str = "\
Filter by file name (case-insensitive, extension included).

  *    any text not crossing '_'
  **   any text, '_' included
  {<20260808}             numeric compare: < <= > >= = !=
  {>=20260101,<20260808}  comma = AND
  {EtOH|MeOH}             one of these

Text without * or { is a plain substring search.
Example: {<20260808}_*_*_*_EtOH10_**";

const CALIBRATION_HELP: &str = "Set the XY scale factors for each instrument.

Keyed on the Serial Number line in the file header, the factors are
applied to the scan extents of every image opened. While anything
other than 1.0 is in effect the image is framed in red.";

fn file_name_of(path: &std::path::Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn is_spm_file(path: &std::path::Path) -> bool {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    match ext.as_deref() {
        Some("spm") => true,
        Some(e) => e.chars().all(|c| c.is_ascii_digit()),
        None => false,
    }
}

fn gaussian_filter_2d(data: &[f32], width: usize, height: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || data.is_empty() {
        return data.to_vec();
    }
    let radius = (3.0 * sigma).ceil() as usize;

    // horizontal pass
    let mut h = vec![0.0f32; data.len()];
    for row in 0..height {
        for col in 0..width {
            let mut sum = 0.0f32;
            let mut ws = 0.0f32;
            for c in col.saturating_sub(radius)..(col + radius + 1).min(width) {
                let d = (col as f32 - c as f32) / sigma;
                let w = (-0.5 * d * d).exp();
                sum += data[row * width + c] * w;
                ws += w;
            }
            h[row * width + col] = sum / ws;
        }
    }
    // vertical pass
    let mut out = vec![0.0f32; data.len()];
    for col in 0..width {
        for row in 0..height {
            let mut sum = 0.0f32;
            let mut ws = 0.0f32;
            for r in row.saturating_sub(radius)..(row + radius + 1).min(height) {
                let d = (row as f32 - r as f32) / sigma;
                let w = (-0.5 * d * d).exp();
                sum += h[r * width + col] * w;
                ws += w;
            }
            out[row * width + col] = sum / ws;
        }
    }
    out
}

fn custom_kernel_filter_2d(data: &[f32], width: usize, height: usize, kernel: &[f32]) -> Vec<f32> {
    if kernel.is_empty() || data.is_empty() {
        return data.to_vec();
    }
    let half = kernel.len() / 2;

    let conv1d = |src: &[f32], n: usize, stride: usize, out: &mut [f32]| {
        for i in 0..n {
            let mut sum = 0.0f32;
            let mut ws = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let s = i as isize + ki as isize - half as isize;
                if s >= 0 && s < n as isize {
                    sum += src[s as usize * stride] * kv;
                    ws += kv;
                }
            }
            out[i * stride] = if ws.abs() > f32::EPSILON {
                sum / ws
            } else {
                src[i * stride]
            };
        }
    };

    // horizontal pass (stride = 1, n = width, repeat for each row)
    let mut h = data.to_vec();
    for row in 0..height {
        let base = row * width;
        let src: Vec<f32> = (0..width).map(|c| data[base + c]).collect();
        conv1d(&src, width, 1, &mut h[base..]);
    }
    // vertical pass (stride = width, n = height, repeat for each col)
    let mut out = h.clone();
    for col in 0..width {
        let src: Vec<f32> = (0..height).map(|r| h[r * width + col]).collect();
        let mut tmp = vec![0.0f32; height];
        conv1d(&src, height, 1, &mut tmp);
        for r in 0..height {
            out[r * width + col] = tmp[r];
        }
    }
    out
}

// ── impl ──────────────────────────────────────────────────────────────────────

impl AfmViewerApp {
    fn rebuild_analysis_texture(&mut self, ctx: &egui::Context) {
        if let Some(ref img) = self.image {
            let filtered = match self.profile_filter {
                ProfileFilter::None => img.data.clone(),
                ProfileFilter::Gaussian => gaussian_filter_2d(
                    &img.data,
                    img.samps_per_line,
                    img.number_of_lines,
                    self.filter_sigma,
                ),
                ProfileFilter::Custom => custom_kernel_filter_2d(
                    &img.data,
                    img.samps_per_line,
                    img.number_of_lines,
                    &self.custom_kernel,
                ),
            };
            let (z_min, z_max) = self.view.z_range();
            let ci = to_color_image(
                &filtered,
                img.number_of_lines,
                img.samps_per_line,
                self.view.colormap(),
                z_min,
                z_max,
            );
            self.analysis_texture =
                Some(ctx.load_texture("analysis_image", ci, TextureOptions::NEAREST));
        }
        self.analysis_texture_dirty = false;
    }

    /// The non-unity calibration currently folded into the loaded image, or
    /// `None` when the header values are being used as-is.
    fn active_calibration(&self) -> Option<Calibration> {
        self.image
            .as_ref()
            .map(|i| i.calibration)
            .filter(|c| !c.is_unity())
    }

    /// Hand a freshly loaded image to the viewer widget and keep its metadata.
    /// The widget frames the image in red while a non-unity calibration is
    /// folded into it, so a silently rescaled image is never mistaken for raw
    /// data.
    fn install_image(&mut self, img: SpmImage) {
        self.view.set_image(img.to_height_image());
        self.view.set_frame_warning(!img.calibration.is_unity());
        self.image = Some(img);
        self.image_gen += 1;
    }

    /// Set the status line, flagging whether it should read as a warning. The
    /// line is the viewer widget's, so profile messages and app messages share
    /// it as before.
    fn set_status(&mut self, (msg, warn): (String, bool)) {
        self.view.set_status(msg, warn);
    }

    /// Render the status line, in the warning colour when it is one.
    fn show_status(&self, ui: &mut egui::Ui) {
        self.view.show_status(ui);
    }

    /// Note to show after writing or copying an image. Saved images keep the
    /// raw pixel grid, so when that grid does not carry the sample's true
    /// aspect the result is a warning naming the factor that is missing.
    fn raw_export_note(done: &str, img: &SpmImage) -> (String, bool) {
        match aspect_error(
            img.samps_per_line,
            img.number_of_lines,
            img.scan_size_x_nm,
            img.scan_size_y_nm,
        ) {
            Some(f) => (
                format!(
                    "{done} ⚠ Raw (uncorrected): {}x{} px — scale height ×{f:.4} for the true aspect",
                    img.samps_per_line, img.number_of_lines
                ),
                true,
            ),
            None => (done.to_string(), false),
        }
    }

    /// Standing warning shown next to the save/copy buttons, so the mismatch is
    /// visible before the image is written rather than only after.
    fn raw_export_warning(&self) -> Option<String> {
        let img = self.image.as_ref()?;
        let f = aspect_error(
            img.samps_per_line,
            img.number_of_lines,
            img.scan_size_x_nm,
            img.scan_size_y_nm,
        )?;
        Some(format!(
            "⚠ Save/copy is raw — scale height ×{f:.4} for the true aspect"
        ))
    }

    /// One-line summary of the calibration in effect, for the warning label and
    /// the settings dialog.
    fn calibration_summary(&self) -> Option<String> {
        let c = self.active_calibration()?;
        let id = self
            .image
            .as_ref()
            .and_then(|i| i.instrument_id.clone())
            .unwrap_or_else(|| "?".to_string());
        Some(format!(
            "Calibration applied: {id}  X×{:.4} / Y×{:.4} / Z×{:.4}",
            c.x, c.y, c.z
        ))
    }

    fn load_file(&mut self, idx: usize) {
        self.load_file_channel(idx, None);
    }

    fn load_file_channel(&mut self, idx: usize, channel_override: Option<Option<usize>>) {
        let path = self.files[idx].clone();
        let is_new_file = self.selected != Some(idx);
        self.selected = Some(idx);
        self.load_error = None;
        self.analysis_texture = None;
        self.analysis_texture_dirty = true;

        // For new files, auto-detect channel; for reloads use current channel
        let channel = if let Some(ch) = channel_override {
            ch
        } else if is_new_file {
            None // auto-detect
        } else {
            Some(self.channel_idx)
        };

        match load_spm(&path, self.flatten_order, self.smooth_sigma, channel) {
            Ok(mut img) => {
                if self.rolling_ball {
                    img.data = afm_files::analysis::rolling_ball_subtract(
                        &img.data,
                        img.samps_per_line,
                        img.number_of_lines,
                        self.rolling_ball_radius as usize,
                    );
                }
                // Undo the instrument's lateral distortion before anything
                // reads the scan extents.
                if let Some(id) = img.instrument_id.clone() {
                    img.apply_calibration(self.calibration.get(&id));
                }
                if is_new_file {
                    self.channel_idx = img.channel_idx;
                }
                self.available_channels = img.available_channels.clone();
                // Resets pan/zoom, the profile line and markers, and picks the
                // Z window from the data.
                self.install_image(img);
            }
            Err(e) => {
                self.load_error = Some(e);
                self.image = None;
                self.view.clear_image();
            }
        }
    }

    fn scan_folder(&mut self, folder: PathBuf) {
        self.files = std::fs::read_dir(&folder)
            .map(|rd| {
                let mut paths: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.is_file() && is_spm_file(p))
                    .collect();
                paths.sort();
                paths
            })
            .unwrap_or_default();
        self.folder = Some(folder);
        self.selected = None;
        self.image = None;
        self.view.clear_image();
        self.load_error = None;

        afm_files::parser::prefetch_cloud_files(self.files.clone());
    }

    fn show_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("📂 Open Folder").clicked() {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    self.scan_folder(folder);
                }
            }

            ui.separator();

            ui.label("Colormap:");
            self.view.colormap_combo(ui);

            ui.separator();

            ui.label("Flatten:");
            let orders: &[Option<u32>] = &[None, Some(0), Some(1), Some(2), Some(3)];
            let order_label = |o: Option<u32>| match o {
                None => "None",
                Some(0) => "0",
                Some(1) => "1",
                Some(2) => "2",
                Some(3) => "3",
                _ => "?",
            };
            let prev_order = self.flatten_order;
            egui::ComboBox::from_id_salt("flatten")
                .selected_text(order_label(self.flatten_order))
                .show_ui(ui, |ui| {
                    for &o in orders {
                        ui.selectable_value(&mut self.flatten_order, o, order_label(o));
                    }
                });
            if self.flatten_order != prev_order {
                if let Some(idx) = self.selected {
                    self.load_file(idx);
                }
            }

            ui.separator();

            ui.label("Smooth σ:");
            let prev_sigma = self.smooth_sigma;
            ui.add(
                egui::DragValue::new(&mut self.smooth_sigma)
                    .speed(0.1)
                    .range(0.0..=10.0)
                    .suffix(" px"),
            );
            if (self.smooth_sigma - prev_sigma).abs() > f32::EPSILON {
                if let Some(idx) = self.selected {
                    self.load_file(idx);
                }
            }

            ui.separator();

            let prev_rb = self.rolling_ball;
            let prev_radius = self.rolling_ball_radius;
            ui.checkbox(&mut self.rolling_ball, "Rolling ball");
            ui.add_enabled(
                self.rolling_ball,
                egui::DragValue::new(&mut self.rolling_ball_radius)
                    .speed(1.0)
                    .range(1..=300)
                    .suffix(" px"),
            );
            if self.rolling_ball != prev_rb || self.rolling_ball_radius != prev_radius {
                if let Some(idx) = self.selected {
                    self.load_file(idx);
                }
            }

            ui.separator();

            if ui.button("⟳ Reset View").clicked() {
                self.view.reset_view();
            }

            ui.separator();

            let cal_button = ui.button("⚙ Calibration");
            if cal_button.clicked() {
                self.show_calibration_window = !self.show_calibration_window;
            }
            cal_button.on_hover_text(CALIBRATION_HELP);
            if let Some(msg) = self.calibration_summary() {
                ui.colored_label(WARN_RED, msg);
            }
        });
    }

    fn show_file_list(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.files.is_empty() {
            ui.label("No SPM files found.");
            return;
        }

        // Filter box: kept outside the scroll area so it stays visible.
        //
        // The clear button is placed first in a right-to-left layout so the
        // text field can claim exactly the space that is left over. A row that
        // is even a few pixels too wide grows the whole panel — the panel takes
        // the size of its contents — which drags the divider rightwards a bit
        // more on every frame.
        ui.horizontal(|ui| {
            ui.label("🔍");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let clearable = !self.name_filter.is_empty();
                if ui
                    .add_enabled(clearable, egui::Button::new("✖").small())
                    .on_hover_text("Clear the filter")
                    .clicked()
                {
                    self.name_filter.clear();
                }
                let width = ui.available_width();
                ui.add(
                    egui::TextEdit::singleline(&mut self.name_filter)
                        .hint_text("filter…")
                        .desired_width(width),
                )
                .on_hover_text(FILTER_HELP);
            });
        });

        // An unfinished pattern shouldn't blank the list while it is typed, so
        // a parse error is reported and treated as "no filter".
        let filter = match NameFilter::parse(&self.name_filter) {
            Ok(f) => f,
            Err(e) => {
                ui.colored_label(egui::Color32::RED, e);
                None
            }
        };

        // Indices into `self.files`: `selected` and `load_file` are defined in
        // terms of those, so filtering must never renumber the list.
        let visible: Vec<usize> = self
            .files
            .iter()
            .enumerate()
            .filter(|(_, path)| match &filter {
                Some(f) => f.matches(&file_name_of(path)),
                None => true,
            })
            .map(|(i, _)| i)
            .collect();
        if filter.is_some() {
            ui.small(format!("{} / {} files", visible.len(), self.files.len()));
        }
        ui.add_space(2.0);

        let mut to_load: Option<usize> = None;
        let mut to_copy: Option<String> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            if visible.is_empty() {
                ui.label("No files match the filter.");
                return;
            }
            for i in visible {
                let name = file_name_of(&self.files[i]);
                let selected = self.selected == Some(i);
                let resp = ui
                    .selectable_label(selected, &name)
                    .on_hover_text("Double-click to copy the file name");
                if resp.double_clicked() {
                    to_copy = Some(name);
                } else if resp.clicked() && !selected {
                    to_load = Some(i);
                }
            }
        });
        if let Some(name) = to_copy {
            ctx.copy_text(name.clone());
            self.set_status((format!("Copied file name: {name}"), false));
        }
        if let Some(idx) = to_load {
            self.load_file(idx);
        }
    }

    // ── View tab ──────────────────────────────────────────────────────────────

    fn show_view_tab(&mut self, ui: &mut egui::Ui) {
        if let Some(ref err) = self.load_error.clone() {
            ui.colored_label(egui::Color32::RED, format!("Error: {err}"));
            return;
        }
        if self.view.image().is_none() {
            ui.label("Select a file to view.");
            return;
        }

        if let Some(msg) = self.calibration_summary() {
            ui.colored_label(WARN_RED, msg);
        }

        // Z range — DragValue allows values outside the data min/max
        ui.horizontal(|ui| {
            self.view.z_range_ui(ui);
        });

        let (z_min, z_max) = self.view.z_range();
        let colormap = self.view.colormap();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_scale_bar, "Scale bar");
            if ui.button("💾 Save Image").clicked() {
                if let Some(ref img) = self.image {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("PNG", &["png"])
                        .save_file()
                    {
                        let status = match export_afm_image(
                            &img.data,
                            img.number_of_lines,
                            img.samps_per_line,
                            colormap,
                            z_min,
                            z_max,
                            img.scan_size_x_nm,
                            self.show_scale_bar,
                            &path,
                        ) {
                            Ok(_) => Self::raw_export_note("Image saved.", img),
                            Err(e) => (format!("Save error: {e}"), true),
                        };
                        self.set_status(status);
                    }
                }
            }
            if ui.button("📋 Copy to Clipboard").clicked() {
                if let Some(ref img) = self.image {
                    let rgba = to_rgba_bytes(
                        &img.data,
                        img.number_of_lines,
                        img.samps_per_line,
                        colormap,
                        z_min,
                        z_max,
                    );
                    let status = match arboard::Clipboard::new() {
                        Ok(mut cb) => {
                            let img_data = arboard::ImageData {
                                width: img.samps_per_line,
                                height: img.number_of_lines,
                                bytes: std::borrow::Cow::Owned(rgba),
                            };
                            match cb.set_image(img_data) {
                                Ok(_) => Self::raw_export_note("Copied to clipboard.", img),
                                Err(e) => (format!("Clipboard error: {e}"), true),
                            }
                        }
                        Err(e) => (format!("Clipboard error: {e}"), true),
                    };
                    self.set_status(status);
                }
            }
            if let Some(warn) = self.raw_export_warning() {
                ui.colored_label(WARN_RED, warn);
            }
        });
        self.show_status(ui);

        // The image itself: pan/zoom, frame and scale bar live in the widget.
        self.view.image_ui(ui);
    }

    // ── Calibration dialog ────────────────────────────────────────────────────

    /// Per-instrument XY calibration editor. Values take effect on save, which
    /// reloads the current file so the change is visible immediately.
    ///
    /// Edits land in a draft copy rather than in `self.calibration`, because
    /// `load_file_channel` reads the applied table directly: without the copy,
    /// deleting or nudging an entry and then closing the window unsaved would
    /// still change how the *next* file is scaled, while the file on disk — and
    /// so the next session — disagreed.
    fn show_calibration_window(&mut self, ctx: &egui::Context) {
        if !self.show_calibration_window {
            self.calibration_draft = None;
            return;
        }

        let current_id = self.image.as_ref().and_then(|i| i.instrument_id.clone());
        let has_image = self.image.is_some();

        // The closure owns the draft and the action flags outright, so nothing
        // inside it has to borrow `self`.
        let mut draft = self
            .calibration_draft
            .take()
            .unwrap_or_else(|| self.calibration.clone());
        let mut to_remove: Option<String> = None;
        let mut add_current = false;
        let mut do_save = false;
        let mut open = true;

        egui::Window::new(CALIBRATION_WINDOW_TITLE)
            .id(egui::Id::unique(CALIBRATION_WINDOW_TITLE))
            .open(&mut open)
            .default_width(420.0)
            .show(ctx, |ui| {
                ui.label("Configure the X/Y and Z scale factors for each instrument.");
                ui.separator();

                ui.horizontal(|ui| {
                    ui.label("Current file:");
                    match &current_id {
                        Some(id) => {
                            ui.monospace(id);
                            if draft.contains(id) {
                                let c = draft.get(id);
                                ui.label(format!("X×{:.4} / Y×{:.4} / Z×{:.4}", c.x, c.y, c.z));
                            } else {
                                ui.label("Not registered (×1.0)");
                            }
                        }
                        // Distinguish "nothing open" from "open but the header
                        // carries no serial number" — only the latter is a problem.
                        None if !has_image => {
                            ui.weak("(No file open)");
                        }
                        None => {
                            ui.colored_label(
                                WARN_RED,
                                "Serial Number could not be read from the header",
                            );
                        }
                    }
                });

                let can_add = current_id.as_ref().is_some_and(|id| !draft.contains(id));
                if ui
                    .add_enabled(can_add, egui::Button::new("Add Current Instrument"))
                    .clicked()
                {
                    add_current = true;
                }

                ui.separator();

                if draft.is_empty() {
                    ui.label("No registered instruments.");
                } else {
                    egui::Grid::new("calibration_grid")
                        .num_columns(5)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label("Serial Number");
                            ui.label("X Scale");
                            ui.label("Y Scale");
                            ui.label("Z Scale");
                            ui.label("");
                            ui.end_row();

                            let ids: Vec<String> = draft.iter().map(|(id, _)| id.clone()).collect();
                            for id in ids {
                                let is_current = current_id.as_deref() == Some(id.as_str());
                                if is_current {
                                    ui.monospace(egui::RichText::new(&id).color(WARN_RED).strong());
                                } else {
                                    ui.monospace(&id);
                                }
                                if let Some(c) = draft.get_mut(&id) {
                                    for v in [&mut c.x, &mut c.y, &mut c.z] {
                                        ui.add(
                                            egui::DragValue::new(v)
                                                .speed(0.0001)
                                                .range(0.1..=10.0)
                                                // Bound what a *drag* can reach
                                                // without rewriting what is
                                                // already there: the file is
                                                // hand-editable and accepts any
                                                // positive factor, and egui
                                                // otherwise clamps the loaded
                                                // value on sight — merely
                                                // opening this dialog would
                                                // round it and the next save
                                                // would persist the rounding.
                                                .clamp_existing_to_range(false)
                                                .max_decimals(4),
                                        );
                                    }
                                }
                                if ui.button("🗑").on_hover_text("Delete").clicked() {
                                    to_remove = Some(id.clone());
                                }
                                ui.end_row();
                            }
                        });
                }

                ui.separator();
                if ui.button("💾 Save and Apply").clicked() {
                    do_save = true;
                }

                ui.add_space(4.0);
                if let Some(err) = draft.load_error() {
                    ui.colored_label(WARN_RED, format!("Error loading calibration file: {err}"));
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("Calibration file:");
                    let path = CalibrationTable::path().display().to_string();
                    if ui
                        .selectable_label(false, egui::RichText::new(&path).monospace())
                        .on_hover_text("Click to copy path")
                        .clicked()
                    {
                        ui.ctx().copy_text(path);
                    }
                });
            });
        self.show_calibration_window = open;

        if let Some(id) = to_remove {
            draft.remove(&id);
        }
        if add_current {
            if let Some(id) = &current_id {
                draft.set(id, Calibration::UNITY);
            }
        }
        if do_save {
            self.calibration = draft.clone();
            self.set_status(match self.calibration.save() {
                Ok(()) => ("Calibration values saved.".to_string(), false),
                Err(e) => (e, true),
            });
            // Re-read the file so the new factors are folded into the image.
            if let Some(idx) = self.selected {
                self.load_file(idx);
            }
        }
        // Keep the draft for as long as the window stays open; dropping it on
        // close means reopening starts from what is actually applied.
        self.calibration_draft = open.then_some(draft);
    }

    // ── Height Analysis tab ───────────────────────────────────────────────────

    fn show_analysis_tab(&mut self, ui: &mut egui::Ui) {
        if self.view.image().is_none() || self.image.is_none() {
            ui.label("Select a file first.");
            return;
        }
        // Line profile, A/B markers and CSV/PNG export: the library widget.
        self.view.profile_ui(ui);
    }

    // ── Analysis (Image Filter) tab ───────────────────────────────────────────

    fn show_filter_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.image.is_none() {
            ui.label("Select a file first.");
            return;
        }

        // ── filter controls ──────────────────────────────────────────────────
        let mut dirty = self.analysis_texture_dirty;

        ui.horizontal(|ui| {
            ui.label("Filter:");
            let prev = self.profile_filter.clone();
            egui::ComboBox::from_id_salt("img_filter")
                .selected_text(match self.profile_filter {
                    ProfileFilter::None => "None",
                    ProfileFilter::Gaussian => "Gaussian",
                    ProfileFilter::Custom => "Custom",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.profile_filter, ProfileFilter::None, "None");
                    ui.selectable_value(
                        &mut self.profile_filter,
                        ProfileFilter::Gaussian,
                        "Gaussian",
                    );
                    ui.selectable_value(&mut self.profile_filter, ProfileFilter::Custom, "Custom");
                });
            if self.profile_filter != prev {
                dirty = true;
            }

            match self.profile_filter {
                ProfileFilter::Gaussian => {
                    ui.label("σ:");
                    let prev_sigma = self.filter_sigma;
                    ui.add(
                        egui::DragValue::new(&mut self.filter_sigma)
                            .speed(0.1)
                            .range(0.1..=50.0)
                            .suffix(" px"),
                    );
                    if (self.filter_sigma - prev_sigma).abs() > f32::EPSILON {
                        dirty = true;
                    }
                }
                ProfileFilter::Custom => {
                    ui.label("Kernel (separable 1D):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.custom_kernel_str)
                            .desired_width(160.0),
                    );
                    if ui.button("Apply").clicked() {
                        self.custom_kernel = self
                            .custom_kernel_str
                            .split(',')
                            .filter_map(|s| s.trim().parse::<f32>().ok())
                            .collect();
                        dirty = true;
                    }
                }
                ProfileFilter::None => {}
            }

            ui.checkbox(&mut self.show_scale_bar, "Scale bar");
            if ui.button("💾 Save Image").clicked() {
                if let (Some(ref img), Some(ref tex)) = (&self.image, &self.analysis_texture) {
                    let _ = tex; // texture already built; re-derive filtered data for export
                    let filtered = match self.profile_filter {
                        ProfileFilter::None => img.data.clone(),
                        ProfileFilter::Gaussian => gaussian_filter_2d(
                            &img.data,
                            img.samps_per_line,
                            img.number_of_lines,
                            self.filter_sigma,
                        ),
                        ProfileFilter::Custom => custom_kernel_filter_2d(
                            &img.data,
                            img.samps_per_line,
                            img.number_of_lines,
                            &self.custom_kernel,
                        ),
                    };
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("PNG", &["png"])
                        .save_file()
                    {
                        let (z_min, z_max) = self.view.z_range();
                        match export_afm_image(
                            &filtered,
                            img.number_of_lines,
                            img.samps_per_line,
                            self.view.colormap(),
                            z_min,
                            z_max,
                            img.scan_size_x_nm,
                            self.show_scale_bar,
                            &path,
                        ) {
                            Ok(_) => self.set_status(Self::raw_export_note("Image saved.", img)),
                            Err(e) => self.set_status((format!("Save error: {e}"), true)),
                        }
                    }
                }
            }

            if let Some(warn) = self.raw_export_warning() {
                ui.colored_label(WARN_RED, warn);
            }
        });
        self.show_status(ui);

        // rebuild texture when dirty
        if dirty {
            self.rebuild_analysis_texture(ctx);
        }

        ui.separator();

        // ── filtered image display ────────────────────────────────────────────
        let avail = ui.available_size();
        let side = avail.x.min(avail.y) - 20.0;

        // Same pan/zoom as the View and Height Analysis tabs.
        let tex = self.analysis_texture.as_ref().map(|t| t.id());
        self.view.canvas_ui(
            ui,
            side,
            tex,
            egui::Stroke::new(5.0_f32, egui::Color32::BLACK),
            egui::StrokeKind::Inside,
        );
    }

    fn show_view3d_tab(&mut self, ui: &mut egui::Ui) {
        // Surface the result of a previous frame's export: the save runs in the
        // paint callback, so its outcome is reported back a frame later.
        // Bind first so the mutex guard is dropped before `self` is borrowed again.
        let export_status = self.export_status.lock().unwrap().take();
        if let Some(status) = export_status {
            self.set_status(status);
        }

        ui.horizontal(|ui| {
            ui.label("Z exaggeration:");
            ui.add(egui::Slider::new(&mut self.z_exaggeration, 0.05..=3.0).logarithmic(true));
            if ui.button("Reset view").clicked() {
                self.camera = OrbitalCamera::default();
            }
            if ui.button("💾 Save Image").clicked() && self.image.is_some() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("PNG", &["png"])
                    .save_file()
                {
                    self.export_request = Some(path);
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("Drag: orbit · Right-drag / Shift-drag: pan · Scroll: zoom");
            if !self.view.status().0.is_empty() {
                ui.separator();
                self.show_status(ui);
            }
        });
        ui.separator();

        let Some(gl) = self.gl.clone() else {
            ui.colored_label(
                egui::Color32::LIGHT_RED,
                "3D view requires the glow rendering backend.",
            );
            return;
        };
        if self.image.is_none() {
            ui.label("Select a file to view its surface in 3D.");
            return;
        }

        // Lazily create the GL renderer the first time the tab is shown.
        if self.renderer.is_none() {
            match SurfaceRenderer::new(&gl) {
                Ok(r) => self.renderer = Some(Arc::new(Mutex::new(r))),
                Err(e) => {
                    ui.colored_label(
                        egui::Color32::LIGHT_RED,
                        format!("Renderer init failed: {e}"),
                    );
                    return;
                }
            }
        }
        let renderer = self.renderer.clone().unwrap();

        // Rebuild the mesh only when an input it depends on has changed.
        let colormap = self.view.colormap();
        let (z_min, z_max) = self.view.z_range();
        let key = (
            self.image_gen,
            colormap,
            z_min.to_bits(),
            z_max.to_bits(),
            self.z_exaggeration.to_bits(),
        );
        if self.mesh_key != Some(key) {
            if let Some(img) = self.view.image() {
                renderer
                    .lock()
                    .unwrap()
                    .set_mesh(img, colormap, z_min, z_max, self.z_exaggeration);
                self.mesh_key = Some(key);
            }
        }

        // Camera interaction over the drawing area.
        let size = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::drag());
        if response.dragged() {
            let delta = response.drag_delta();
            let pan = response.dragged_by(egui::PointerButton::Secondary)
                || ui.input(|i| i.modifiers.shift);
            if pan {
                self.camera.pan(delta);
            } else {
                self.camera.orbit(delta);
            }
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.camera.dolly(scroll);
            }
        }

        // Resolve the camera to an MVP matrix and hand rendering to glow.
        let aspect = rect.width() / rect.height().max(1.0);
        let mvp = self.camera.view_proj(aspect);
        let light_dir = glam::Vec3::new(0.4, 1.0, 0.6);

        // A pending save is rendered off-screen inside the callback (where the
        // GL context is current). Export at ~1200 px tall, preserving the
        // on-screen aspect so the saved framing matches what's displayed.
        let export = self.export_request.take();
        let export_status = self.export_status.clone();
        let export_ctx = ui.ctx().clone();
        let export_h = 1200i32;
        let export_w = ((export_h as f32 * aspect).round() as i32).max(16);

        let cb = egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            let mut r = renderer.lock().unwrap();
            if let Some(path) = export.as_ref() {
                let status = match r.render_to_image(gl, &mvp, light_dir, export_w, export_h) {
                    Ok(img) => match img.save(path) {
                        Ok(()) => (format!("3D image saved: {}", path.display()), false),
                        Err(e) => (format!("Save error: {e}"), true),
                    },
                    Err(e) => (format!("Export error: {e}"), true),
                };
                *export_status.lock().unwrap() = Some(status);
                export_ctx.request_repaint();
            }
            let vp = info.viewport_in_pixels();
            let viewport = [vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px];
            r.paint(gl, &mvp, light_dir, viewport);
        });
        ui.painter().add(egui::PaintCallback {
            rect,
            callback: Arc::new(cb),
        });

        // Same warning as the 2D tabs: the surface's lateral aspect is scaled.
        if self.active_calibration().is_some() {
            ui.painter().rect_stroke(
                rect,
                0.0,
                egui::Stroke::new(3.0_f32, WARN_RED),
                egui::StrokeKind::Inside,
            );
        }
    }
}

impl AfmViewerApp {
    /// The whole window, laid out inside the root `Ui` that eframe 0.37 hands
    /// to `App::ui`. Split out so tests can drive a full frame without an
    /// `eframe::Frame`.
    fn show_root(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        egui::Panel::top("toolbar").show(ui, |ui| {
            self.show_toolbar(ui);
        });

        egui::Panel::left("file_panel")
            .min_size(200.0)
            .show(ui, |ui| {
                ui.heading("Files");
                if let Some(ref folder) = self.folder.clone() {
                    ui.small(folder.to_string_lossy().as_ref());
                }
                ui.separator();
                self.show_file_list(ui, ctx);
            });

        self.show_calibration_window(ctx);

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.selectable_label(self.tab == Tab::View, "View").clicked() {
                    self.tab = Tab::View;
                }
                if ui
                    .selectable_label(self.tab == Tab::HeightAnalysis, "Height Analysis")
                    .clicked()
                {
                    self.tab = Tab::HeightAnalysis;
                }
                if ui
                    .selectable_label(self.tab == Tab::Analysis, "Analysis")
                    .clicked()
                {
                    self.tab = Tab::Analysis;
                }
                if ui.selectable_label(self.tab == Tab::View3D, "3D").clicked() {
                    self.tab = Tab::View3D;
                }
                if ui
                    .selectable_label(self.tab == Tab::Rings, "Rings")
                    .clicked()
                {
                    self.tab = Tab::Rings;
                }
            });
            ui.separator();

            match self.tab {
                Tab::View => self.show_view_tab(ui),
                Tab::HeightAnalysis => self.show_analysis_tab(ui),
                Tab::Analysis => self.show_filter_tab(ui, ctx),
                Tab::View3D => self.show_view3d_tab(ui),
                Tab::Rings => {
                    let current = self.selected.and_then(|i| self.files.get(i)).cloned();
                    let cal = self.active_calibration();
                    self.rings
                        .show(ui, ctx, current.as_deref(), cal, self.view.colormap());
                }
            }
        });
    }
}

impl eframe::App for AfmViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.show_root(ui);
    }

    fn on_exit(&mut self, gl: Option<&glow::Context>) {
        if let (Some(gl), Some(renderer)) = (gl, &self.renderer) {
            renderer.lock().unwrap().destroy(gl);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_with_extents(x_nm: f32, y_nm: f32) -> SpmImage {
        SpmImage {
            data: vec![0.0; 4],
            metadata: std::collections::HashMap::new(),
            scan_size_x_nm: x_nm,
            scan_size_y_nm: y_nm,
            samps_per_line: 2,
            number_of_lines: 2,
            channel_name: "Height".into(),
            channel_idx: 0,
            available_channels: Vec::new(),
            instrument_id: Some("10396jvlr".into()),
            calibration: Calibration::UNITY,
        }
    }

    fn calibrated(cal: Calibration) -> SpmImage {
        let mut img = image_with_extents(1000.0, 1000.0);
        img.apply_calibration(cal);
        img
    }

    #[test]
    fn installed_image_reaches_the_viewer_at_its_true_aspect() {
        let mut app = AfmViewerApp::default();
        app.install_image(image_with_extents(1000.0, 1200.0));
        let shown = app.view.image().expect("viewer should hold the image");
        assert_eq!((shown.nx, shown.ny), (2, 2));
        assert_eq!(shown.scan_size_y_nm, 1200.0);
        let size = app.view.image_display_size(400.0);
        assert!(((size.x / size.y) - (1000.0 / 1200.0)).abs() < 1e-4);
    }

    #[test]
    fn frame_turns_red_only_while_a_non_unity_calibration_is_applied() {
        let black = egui::Stroke::new(1.0_f32, egui::Color32::BLACK);

        let mut app = AfmViewerApp::default();
        app.install_image(image_with_extents(1000.0, 1000.0));
        assert!(app.active_calibration().is_none());
        assert_eq!(app.view.frame_stroke(black).color, egui::Color32::BLACK);
        assert!(app.calibration_summary().is_none());

        let cal = Calibration {
            x: 1.0,
            y: 1.2,
            z: 1.0,
        };
        app.install_image(calibrated(cal));
        assert_eq!(app.active_calibration(), Some(cal));
        let stroke = app.view.frame_stroke(black);
        assert_eq!(stroke.color, WARN_RED);
        assert!(stroke.width >= 3.0, "red frame should be thicker");
        let summary = app.calibration_summary().expect("summary while calibrated");
        assert!(summary.contains("10396jvlr"), "{summary}");

        // Exactly 1.0 on both axes is not a warning.
        app.install_image(calibrated(Calibration::UNITY));
        assert!(app.active_calibration().is_none());
        assert_eq!(app.view.frame_stroke(black).color, egui::Color32::BLACK);

        // A Z-only factor changes nothing about the picture's shape, but it
        // still rescales every height, so it must go red too.
        app.install_image(calibrated(Calibration {
            x: 1.0,
            y: 1.0,
            z: 0.9,
        }));
        assert!(app.active_calibration().is_some());
        assert_eq!(app.view.frame_stroke(black).color, WARN_RED);
        let summary = app.calibration_summary().expect("summary while calibrated");
        assert!(summary.contains("Z×0.9000"), "{summary}");
    }

    /// Drive the calibration dialog through a real frame and report the rect
    /// egui gave its window, or `None` when it was not shown.
    fn run_calibration_window(app: &mut AfmViewerApp) -> Option<egui::Rect> {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200.0, 800.0),
            )),
            ..Default::default()
        };
        ctx.run_pass(input, |ctx| app.show_calibration_window(ctx))
            .drop_without_applying_deltas();
        ctx.memory(|m| m.area_rect(egui::Id::unique(CALIBRATION_WINDOW_TITLE)))
    }

    #[test]
    fn calibration_dialog_is_shown_only_when_toggled_on() {
        let mut app = AfmViewerApp::default();
        assert!(
            run_calibration_window(&mut app).is_none(),
            "dialog must stay closed until the toolbar button opens it"
        );

        app.show_calibration_window = true;
        let rect = run_calibration_window(&mut app).expect("dialog should be laid out");
        assert!(
            rect.width() > 0.0 && rect.height() > 0.0,
            "dialog rendered empty: {rect:?}"
        );
        assert!(app.show_calibration_window, "dialog should stay open");
    }

    #[test]
    fn calibration_dialog_renders_entries_and_the_current_instrument() {
        // A loaded image plus a registered instrument exercises every branch:
        // the current-file row, the grid with its DragValues, and the
        // already-registered state of the "add" button.
        let mut app = AfmViewerApp {
            image: Some(image_with_extents(1000.0, 1200.0)),
            show_calibration_window: true,
            ..Default::default()
        };
        app.calibration.set(
            "10396jvlr",
            Calibration {
                x: 1.0,
                y: 1.2,
                z: 0.9,
            },
        );
        app.calibration.set("otherscanner", Calibration::UNITY);

        let rect = run_calibration_window(&mut app).expect("dialog should be laid out");
        assert!(rect.height() > 0.0, "dialog rendered empty: {rect:?}");
        // Rendering must not disturb the table.
        assert_eq!(app.calibration.get("10396jvlr").y, 1.2);
        assert_eq!(app.calibration.iter().count(), 2);
    }

    #[test]
    fn rendering_the_dialog_leaves_hand_edited_factors_alone() {
        // The file is hand-editable and its parser takes any positive factor,
        // but the editor's DragValues are ranged 0.1..=10. egui clamps an
        // existing value to a widget's range on sight, so without opting out,
        // merely opening this dialog would round a hand-written factor and the
        // next save would write the rounding back to disk.
        let mut app = AfmViewerApp {
            show_calibration_window: true,
            ..Default::default()
        };
        let out_of_range = Calibration {
            x: 0.05,
            y: 12.0,
            z: 1.0,
        };
        app.calibration.set("scanner", out_of_range);

        run_calibration_window(&mut app).expect("dialog should be laid out");

        assert_eq!(app.calibration.get("scanner"), out_of_range);
        let draft = app
            .calibration_draft
            .as_ref()
            .expect("the draft outlives a frame while the window is open");
        assert_eq!(draft.get("scanner"), out_of_range);
    }

    #[test]
    fn abandoned_edits_never_reach_the_applied_table() {
        // `load_file_channel` scales every newly opened image by
        // `self.calibration`, so an edit that was never saved must not be able
        // to leak into it — otherwise closing the dialog would leave the app
        // disagreeing with the file on disk until the next restart.
        let mut app = AfmViewerApp {
            show_calibration_window: true,
            ..Default::default()
        };
        app.calibration.set("scanner", Calibration::UNITY);

        run_calibration_window(&mut app).expect("dialog should be laid out");
        // Stand in for the user editing a value and deleting an entry.
        let draft = app.calibration_draft.as_mut().expect("draft while open");
        draft.set(
            "scanner",
            Calibration {
                x: 2.0,
                y: 2.0,
                z: 2.0,
            },
        );
        draft.set("added-but-not-saved", Calibration::UNITY);

        assert_eq!(app.calibration.get("scanner"), Calibration::UNITY);
        assert!(!app.calibration.contains("added-but-not-saved"));

        // Closing the window drops the draft, so reopening starts from what is
        // actually applied.
        app.show_calibration_window = false;
        assert!(run_calibration_window(&mut app).is_none());
        assert!(app.calibration_draft.is_none());
        assert_eq!(app.calibration.get("scanner"), Calibration::UNITY);
    }

    #[test]
    fn raw_export_note_warns_only_when_the_pixel_grid_is_distorted() {
        // 2x2 grid, square scan: the raw grid is faithful, so no warning.
        let img = image_with_extents(1000.0, 1000.0);
        let (msg, warn) = AfmViewerApp::raw_export_note("Image saved.", &img);
        assert!(!warn, "square scan should not warn: {msg}");
        assert_eq!(msg, "Image saved.");

        // Calibrated to 1:1.3 while the grid stays square → warn, and name the
        // factor the saved file is missing.
        let mut img = image_with_extents(1000.0, 1000.0);
        img.apply_calibration(Calibration {
            x: 1.0,
            y: 1.3,
            z: 1.0,
        });
        let (msg, warn) = AfmViewerApp::raw_export_note("Image saved.", &img);
        assert!(warn, "distorted grid must warn");
        assert!(msg.starts_with("Image saved."), "{msg}");
        assert!(msg.contains("1.3000"), "factor should be named: {msg}");
        assert!(msg.contains("2x2 px"), "raw size should be named: {msg}");
    }

    #[test]
    fn raw_export_warning_stands_next_to_the_save_buttons() {
        let mut app = AfmViewerApp::default();
        assert!(app.raw_export_warning().is_none(), "no image, no warning");

        app.image = Some(image_with_extents(1000.0, 1000.0));
        assert!(
            app.raw_export_warning().is_none(),
            "faithful grid, no warning"
        );

        app.image.as_mut().unwrap().apply_calibration(Calibration {
            x: 1.0,
            y: 1.3,
            z: 1.0,
        });
        let warn = app.raw_export_warning().expect("distorted grid must warn");
        assert!(warn.contains("1.3000"), "{warn}");
    }

    #[test]
    fn status_warning_flag_does_not_leak_into_the_next_message() {
        let mut app = AfmViewerApp::default();
        app.set_status(("Save error: nope".to_string(), true));
        assert!(app.view.status().1);
        app.set_status(("CSV saved.".to_string(), false));
        assert!(
            !app.view.status().1,
            "a plain message must not inherit the warning colour"
        );
    }

    /// Every `Rect` shape emitted in a frame, flattened out of nested groups.
    fn collect_rects(shape: &egui::Shape, out: &mut Vec<egui::epaint::RectShape>) {
        match shape {
            egui::Shape::Rect(r) => out.push(r.clone()),
            egui::Shape::Vec(v) => {
                for s in v {
                    collect_rects(s, out);
                }
            }
            _ => {}
        }
    }

    /// Render the View tab for one frame and return the rects it painted.
    fn run_view_tab(img: SpmImage) -> Vec<egui::epaint::RectShape> {
        let ctx = egui::Context::default();
        let mut app = AfmViewerApp::default();
        app.install_image(img);

        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1000.0, 1000.0),
            )),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| app.show_view_tab(ui));
        });

        let mut rects = Vec::new();
        for clipped in &out.shapes {
            collect_rects(&clipped.shape, &mut rects);
        }
        // No renderer here to apply the texture uploads to.
        out.drop_without_applying_deltas();
        rects
    }

    #[test]
    fn view_tab_frames_an_uncalibrated_image_in_black_and_square() {
        let rects = run_view_tab(image_with_extents(1000.0, 1000.0));
        assert!(
            !rects.iter().any(|r| r.stroke.color == WARN_RED),
            "nothing should be red without a calibration"
        );
        let frame = rects
            .iter()
            .find(|r| r.stroke.color == egui::Color32::BLACK && r.stroke.width > 0.0)
            .expect("black image frame should be painted");
        let (w, h) = (frame.rect.width(), frame.rect.height());
        assert!(
            (w / h - 1.0).abs() < 1e-3,
            "expected a square frame: {w}x{h}"
        );
    }

    #[test]
    fn view_tab_frames_a_calibrated_image_in_red_at_the_corrected_aspect() {
        let mut img = image_with_extents(1000.0, 1000.0);
        // The instrument stretches Y by 30%: the frame must follow and go red.
        img.apply_calibration(Calibration {
            x: 1.0,
            y: 1.3,
            z: 1.0,
        });
        let rects = run_view_tab(img);

        let frame = rects
            .iter()
            .find(|r| r.stroke.color == WARN_RED && r.stroke.width > 0.0)
            .expect("calibrated image must be framed in red");
        let (w, h) = (frame.rect.width(), frame.rect.height());
        assert!(
            ((w / h) - (1.0 / 1.3)).abs() < 1e-3,
            "frame should carry the corrected 1:1.3 aspect, got {w}x{h}"
        );
        assert!(frame.stroke.width >= 3.0, "red frame should be thicker");
    }

    /// A panel takes the size of its contents, so a filter row that is even a
    /// few pixels too wide pushes the divider further right on *every* frame.
    #[test]
    fn filter_row_does_not_widen_the_file_panel() {
        let ctx = egui::Context::default();
        let mut app = AfmViewerApp {
            files: (0..5)
                .map(|i| PathBuf::from(format!("20260101_sampleA_p1_run3_EtOH10_{i}.003")))
                .collect(),
            name_filter: "{<20260808}_*_*_*_EtOH10_**".to_string(),
            ..Default::default()
        };

        let widths: Vec<f32> = (0..4)
            .map(|_| {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1200.0, 800.0),
                    )),
                    ..Default::default()
                };
                let mut panel_id = None;
                ctx.run_ui(input, |ui| {
                    let ctx = ui.ctx().clone();
                    egui::Panel::left("file_panel")
                        .min_size(200.0)
                        .show(ui, |ui| {
                            app.show_file_list(ui, &ctx);
                        });
                    // Panels are keyed on their parent `Ui` since egui 0.37.
                    panel_id = Some(ui.scope_id().with("file_panel"));
                })
                .drop_without_applying_deltas();
                egui::containers::PanelState::load(&ctx, panel_id.expect("frame ran"))
                    .expect("panel was shown")
                    .outer_rect
                    .width()
            })
            .collect();

        assert!(
            widths[1..].iter().all(|w| *w == widths[1]),
            "file panel width drifted across frames: {widths:?}"
        );
    }

    /// Every tab, laid out in the full window for a couple of frames with an
    /// image loaded: catches layout/API panics that unit tests of the pieces
    /// would miss.
    #[test]
    fn every_tab_renders_a_full_frame_with_an_image() {
        let mut app = AfmViewerApp::default();
        let mut img = image_with_extents(1000.0, 1200.0);
        img.data = vec![0.0, 1.0, 2.0, 3.0];
        app.install_image(img);
        app.view
            .set_profile_line(egui::pos2(0.1, 0.1), egui::pos2(0.9, 0.9));
        assert!(!app.view.profile().is_empty());

        let ctx = egui::Context::default();
        for tab in [
            Tab::View,
            Tab::HeightAnalysis,
            Tab::Analysis,
            Tab::View3D,
            Tab::Rings,
        ] {
            app.tab = tab;
            for _ in 0..2 {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1200.0, 800.0),
                    )),
                    ..Default::default()
                };
                ctx.run_ui(input, |ui| app.show_root(ui))
                    .drop_without_applying_deltas();
            }
        }
    }
}
