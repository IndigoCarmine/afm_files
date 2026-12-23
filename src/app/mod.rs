//! The standalone viewer window: toolbar, file panel, tabs and status bar.

mod calibration_window;
mod file_list;
mod filter_tab;
mod folder;
#[cfg(test)]
mod tests;
mod view3d_tab;

use crate::loader::{LoadRequest, Loader, Processing};
use crate::settings::Settings;
use afm_files::analysis::{aspect_error, export_afm_image};
use afm_files::calibration::{Calibration, CalibrationTable};
use afm_files::colormap::to_rgba_bytes;
use afm_files::export::ask_save_path;
use afm_files::parser::SpmImage;
use afm_files::view::WARN_RED;
use afm_files::view3d::{OrbitalCamera, SurfaceRenderer};
use afm_files::{AfmImageView, Colormap};
use folder::{file_name_of, Folder};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(PartialEq, Clone, Copy, Debug)]
enum Tab {
    View,
    Profile,
    Filter,
    View3D,
    Rings,
}

impl Tab {
    const ALL: [Tab; 5] = [
        Tab::View,
        Tab::Profile,
        Tab::Filter,
        Tab::View3D,
        Tab::Rings,
    ];

    fn name(self) -> &'static str {
        match self {
            Tab::View => "View",
            Tab::Profile => "Profile",
            Tab::Filter => "Filter",
            Tab::View3D => "3D",
            Tab::Rings => "Rings",
        }
    }
}

/// A status-bar message and whether it is a warning.
type Status = (String, bool);

pub struct AfmViewerApp {
    // File browser
    folder: Option<Folder>,
    /// The file picked in the list. Its image may still be on its way: `shown`
    /// is the file `image` came from.
    selected: Option<PathBuf>,
    scroll_to_selected: bool,
    name_filter: String,

    // Loaded image state. The file's metadata (instrument, calibration) stays
    // here; the height grid itself is shown — together with colormap, Z range,
    // pan/zoom, the line profile and the status message — by the library's
    // reusable viewer widget.
    image: Option<SpmImage>,
    shown: Option<PathBuf>,
    /// Counts installed images, so derived data knows when it is outdated.
    image_gen: u64,
    view: AfmImageView,
    load_error: Option<String>,
    loader: Loader,
    processing: Processing,

    // Export options
    show_scale_bar: bool,

    // Per-instrument calibration. `calibration` is what is applied to loaded
    // images; `calibration_draft` holds the dialog's unsaved edits while it is
    // open, so abandoning them cannot change how the next file is scaled.
    calibration: CalibrationTable,
    calibration_draft: Option<CalibrationTable>,
    show_calibration_window: bool,

    tab: Tab,
    filter: filter_tab::FilterTab,
    /// Height under the cursor, as last shown in the status bar.
    readout: String,

    // 3D view
    gl: Option<Arc<glow::Context>>,
    camera: OrbitalCamera,
    renderer: Option<Arc<Mutex<SurfaceRenderer>>>,
    z_exaggeration: f32,
    // Cheap signature of the inputs the mesh depends on; when it changes the
    // mesh is rebuilt. (z values stored as bits to keep the key Copy + Eq.)
    mesh_key: Option<(u64, Colormap, u32, u32, u32)>,
    // 3D image export: a requested save path is consumed by the paint callback
    // (where the GL context is current); the outcome is reported back here.
    export_request: Option<PathBuf>,
    export_status: Arc<Mutex<Option<Status>>>,

    // Ring detection (oignon_frit)
    rings: crate::rings_tab::RingsTab,

    /// Where the settings are kept; `None` (as in tests) keeps them nowhere.
    settings_path: Option<PathBuf>,
    saved_settings: Settings,
}

impl Default for AfmViewerApp {
    fn default() -> Self {
        let mut view = AfmImageView::new();
        view.set_inline_status(false);
        Self {
            folder: None,
            selected: None,
            scroll_to_selected: false,
            name_filter: String::new(),
            image: None,
            shown: None,
            image_gen: 0,
            view,
            load_error: None,
            loader: Loader::default(),
            processing: Processing::default(),
            show_scale_bar: true,
            // Loading from disk belongs in `new`, not here: tests construct the
            // app via `Default` and must not touch the user's config files.
            calibration: CalibrationTable::default(),
            calibration_draft: None,
            show_calibration_window: false,
            tab: Tab::View,
            filter: Default::default(),
            readout: String::new(),
            gl: None,
            camera: OrbitalCamera::default(),
            renderer: None,
            z_exaggeration: 0.6,
            mesh_key: None,
            export_request: None,
            export_status: Arc::new(Mutex::new(None)),
            rings: crate::rings_tab::RingsTab::default(),
            settings_path: None,
            saved_settings: Settings::default(),
        }
    }
}

const CALIBRATION_HELP: &str = "Set the XYZ scale factors for each instrument.

Keyed on the Serial Number line in the file header, the factors are
applied to every image opened. While anything other than 1.0 is in
effect the image is framed in red.";

impl AfmViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let path = Settings::path();
        let settings = Settings::load(&path);
        let mut app = Self {
            // Available when eframe runs on the glow backend (the default).
            gl: cc.gl.clone(),
            calibration: CalibrationTable::load(),
            processing: settings.processing.clone(),
            ..Self::default()
        };
        app.view.set_colormap(settings.colormap);
        if let Some(folder) = settings.folder.clone().filter(|f| f.is_dir()) {
            app.open_folder(folder);
        }
        app.saved_settings = settings;
        app.settings_path = Some(path);
        app
    }

    /// Write the settings if they changed. Losing them is no reason to
    /// interrupt anyone, so a failure is ignored.
    fn save_settings(&mut self) {
        let Some(path) = &self.settings_path else {
            return;
        };
        let settings = Settings {
            // No folder open: the last one may just be offline, so keep it.
            folder: match &self.folder {
                Some(f) => Some(f.path.clone()),
                None => self.saved_settings.folder.clone(),
            },
            colormap: self.view.colormap(),
            processing: self.processing.clone(),
        };
        if settings != self.saved_settings {
            let _ = settings.save(path);
            self.saved_settings = settings;
        }
    }

    // ── image ─────────────────────────────────────────────────────────────────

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
    /// data. `same_file` — the image was only reprocessed — keeps the pan/zoom,
    /// the profile line and the markers.
    fn install_image(&mut self, img: SpmImage, same_file: bool) {
        if same_file {
            self.view.update_image(img.to_height_image());
            self.view.auto_z_range();
        } else {
            self.view.set_image(img.to_height_image());
        }
        self.view.set_frame_warning(!img.calibration.is_unity());
        self.image = Some(img);
        self.image_gen += 1;
    }

    /// Drop the image and anything still loading.
    fn close_image(&mut self) {
        self.loader.cancel();
        self.selected = None;
        self.shown = None;
        self.image = None;
        self.view.clear_image();
        self.load_error = None;
    }

    fn load_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.selected = Some(path.clone());
        self.load_error = None;
        self.set_status((String::new(), false));
        self.loader.request(
            ctx,
            LoadRequest {
                path,
                processing: self.processing.clone(),
                calibration: self.calibration.clone(),
            },
        );
    }

    /// Process the selected file again, after a setting changed.
    fn reload(&mut self, ctx: &egui::Context) {
        if let Some(path) = self.selected.clone() {
            self.load_file(ctx, path);
        }
    }

    fn poll_loader(&mut self, ctx: &egui::Context) {
        let Some((path, result)) = self.loader.poll(ctx) else {
            return;
        };
        match result {
            Ok(img) => {
                let same_file = self.image.is_some() && self.shown.as_ref() == Some(&path);
                self.install_image(img, same_file);
                self.view.set_source(Some(path.clone()));
                self.shown = Some(path);
                self.load_error = None;
            }
            Err(e) => {
                self.load_error = Some(format!("{}: {e}", file_name_of(&path)));
                self.image = None;
                self.shown = None;
                self.view.clear_image();
            }
        }
    }

    /// Whether the image on screen is that of the selected file. While another
    /// file loads, the previous image stays up but must not be exported.
    fn image_is_current(&self) -> bool {
        self.image.is_some() && self.shown == self.selected
    }

    /// Whether there is an image to show; explains why not otherwise.
    fn image_or_hint(&self, ui: &mut egui::Ui) -> bool {
        let error = self.load_error.as_deref().or(self.view.image_error());
        if let Some(err) = error {
            ui.colored_label(WARN_RED, format!("Error: {err}"));
        } else if self.view.image().is_some() && self.image.is_some() {
            return true;
        } else if self.loader.pending().is_none() {
            ui.label("Select a file in the list on the left.");
        }
        false
    }

    // ── status ────────────────────────────────────────────────────────────────

    /// Set the status line, flagging whether it should read as a warning. The
    /// line is the viewer widget's, so profile messages and app messages share
    /// it.
    fn set_status(&mut self, (msg, warn): Status) {
        self.view.set_status(msg, warn);
    }

    fn set_status_opt(&mut self, status: Option<Status>) {
        if let Some(s) = status {
            self.set_status(s);
        }
    }

    /// One-line summary of the calibration in effect.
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

    /// Position and height under the cursor, for the tabs that show the image.
    fn hover_readout(&self) -> String {
        let hover = match self.tab {
            Tab::View | Tab::Profile | Tab::Filter => self.view.hover(),
            Tab::View3D | Tab::Rings => None,
        };
        let (Some(h), Some(img)) = (hover, &self.image) else {
            return String::new();
        };
        let height = if self.tab == Tab::Filter {
            let i = h.row * img.samps_per_line + h.col;
            self.filter.data().and_then(|d| d.get(i).copied())
        } else {
            Some(h.height_nm)
        };
        let Some(z) = height else {
            return String::new();
        };
        format!("X {:.1} nm   Y {:.1} nm   Z {z:.3} nm", h.x_nm, h.y_nm)
    }

    fn show_status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            // First from the right, so a long message cannot push it out.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.monospace(&self.readout);
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    if let Some(path) = self.loader.pending() {
                        ui.spinner();
                        ui.label(format!("Loading {}…", file_name_of(path)));
                        return;
                    }
                    let (msg, warn) = self.view.status();
                    let mut text = egui::RichText::new(msg);
                    if warn {
                        text = text.color(WARN_RED);
                    }
                    ui.add(egui::Label::new(text).truncate());
                });
            });
        });
    }

    // ── export ────────────────────────────────────────────────────────────────

    /// Note to show after writing or copying an image. Saved images keep the
    /// raw pixel grid, so when that grid does not carry the sample's true
    /// aspect the result is a warning naming the factor that is missing.
    fn raw_export_note(done: &str, img: &SpmImage) -> Status {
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

    /// Scale-bar option, save button and the raw-grid warning. Returns whether
    /// saving was asked for.
    fn save_controls(&mut self, ui: &mut egui::Ui) -> bool {
        ui.checkbox(&mut self.show_scale_bar, "Scale bar in saved image");
        let save = ui
            .add_enabled(self.image_is_current(), egui::Button::new("💾 Save Image"))
            .clicked();
        if let Some(warn) = self.raw_export_warning() {
            ui.colored_label(WARN_RED, warn);
        }
        save
    }

    /// Ask for a path and write `data` (on the loaded image's grid) as a PNG in
    /// the current colours. `None` when cancelled.
    fn save_image(&self, data: &[f32], suffix: &str) -> Option<Status> {
        let img = self.image.as_ref()?;
        let path = ask_save_path(self.shown.as_deref(), suffix, "PNG", "png")?;
        let (z_min, z_max) = self.view.z_range();
        let result = export_afm_image(
            data,
            img.number_of_lines,
            img.samps_per_line,
            self.view.colormap(),
            z_min,
            z_max,
            img.scan_size_x_nm,
            self.show_scale_bar,
            &path,
        );
        Some(match result {
            Ok(()) => Self::raw_export_note(&format!("Saved {}.", path.display()), img),
            Err(e) => (format!("Save error: {e}"), true),
        })
    }

    fn copy_image(&self) -> Option<Status> {
        let img = self.image.as_ref()?;
        let (z_min, z_max) = self.view.z_range();
        let rgba = to_rgba_bytes(
            &img.data,
            img.number_of_lines,
            img.samps_per_line,
            self.view.colormap(),
            z_min,
            z_max,
        );
        let result = arboard::Clipboard::new().and_then(|mut cb| {
            cb.set_image(arboard::ImageData {
                width: img.samps_per_line,
                height: img.number_of_lines,
                bytes: rgba.into(),
            })
        });
        Some(match result {
            Ok(()) => Self::raw_export_note("Copied to clipboard.", img),
            Err(e) => (format!("Clipboard error: {e}"), true),
        })
    }

    // ── layout ────────────────────────────────────────────────────────────────

    fn show_toolbar(&mut self, ui: &mut egui::Ui) {
        let before = self.processing.clone();
        ui.horizontal_wrapped(|ui| {
            if ui.button("📂 Open Folder").clicked() {
                let mut dialog = rfd::FileDialog::new();
                if let Some(folder) = &self.folder {
                    dialog = dialog.set_directory(&folder.path);
                }
                if let Some(folder) = dialog.pick_folder() {
                    self.open_folder(folder);
                }
            }

            ui.separator();

            ui.label("Colormap:");
            self.view.colormap_combo(ui);

            ui.separator();

            let p = &mut self.processing;
            ui.label("Flatten:");
            let order_label = |o: Option<u32>| o.map_or("None".to_string(), |n| n.to_string());
            egui::ComboBox::from_id_salt("flatten")
                .width(60.0)
                .selected_text(order_label(p.flatten_order))
                .show_ui(ui, |ui| {
                    for o in [None, Some(0), Some(1), Some(2), Some(3)] {
                        ui.selectable_value(&mut p.flatten_order, o, order_label(o));
                    }
                });

            ui.separator();

            ui.label("Smooth σ:");
            ui.add(
                egui::DragValue::new(&mut p.smooth_sigma)
                    .speed(0.1)
                    .range(0.0..=10.0)
                    .suffix(" px"),
            );

            ui.separator();

            ui.checkbox(&mut p.rolling_ball, "Rolling ball");
            ui.add_enabled(
                p.rolling_ball,
                egui::DragValue::new(&mut p.rolling_ball_radius)
                    .speed(1.0)
                    .range(1..=300)
                    .suffix(" px"),
            );

            ui.separator();

            if ui.button("⟳ Reset View").clicked() {
                match self.tab {
                    Tab::View | Tab::Profile | Tab::Filter => self.view.reset_view(),
                    Tab::View3D => self.camera = OrbitalCamera::default(),
                    Tab::Rings => self.rings.reset_view(),
                }
            }

            ui.separator();

            if ui
                .button("⚙ Calibration")
                .on_hover_text(CALIBRATION_HELP)
                .clicked()
            {
                self.show_calibration_window = !self.show_calibration_window;
            }
        });
        if self.processing != before {
            self.reload(&ui.ctx().clone());
        }
    }

    fn show_view_tab(&mut self, ui: &mut egui::Ui) {
        if !self.image_or_hint(ui) {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            // DragValue allows values outside the data min/max.
            self.view.z_range_ui(ui);
            ui.separator();
            if ui
                .add_enabled(
                    self.image_is_current(),
                    egui::Button::new("📋 Copy to Clipboard"),
                )
                .clicked()
            {
                let status = self.copy_image();
                self.set_status_opt(status);
            }
            if self.save_controls(ui) {
                let data = self.image.as_ref().map(|i| i.data.as_slice());
                let status = data.and_then(|d| self.save_image(d, ""));
                self.set_status_opt(status);
            }
        });

        // The image itself: pan/zoom, frame and scale bar live in the widget.
        self.view.image_ui(ui);
    }

    fn show_profile_tab(&mut self, ui: &mut egui::Ui) {
        if self.image_or_hint(ui) {
            // Line profile, A/B markers and CSV/PNG export: the library widget.
            self.view.set_export_enabled(self.image_is_current());
            self.view.profile_ui(ui);
        }
    }

    /// The whole window, laid out inside the root `Ui` that eframe 0.37 hands
    /// to `App::ui`. Split out so tests can drive a full frame without an
    /// `eframe::Frame`.
    fn show_root(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        self.poll_loader(ctx);
        // A 3D export runs in the paint callback, so its outcome is reported
        // back a frame later. Bound first, to drop the mutex guard.
        let exported = self.export_status.lock().unwrap().take();
        self.set_status_opt(exported);
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(path) = dropped {
            self.open_dropped(ctx, path);
        }

        egui::Panel::top("toolbar").show(ui, |ui| self.show_toolbar(ui));
        egui::Panel::bottom("status_bar").show(ui, |ui| self.show_status_bar(ui));
        egui::Panel::left("file_panel")
            .min_size(200.0)
            .show(ui, |ui| self.show_file_panel(ui, ctx));

        self.show_calibration_window(ctx);

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for tab in Tab::ALL {
                    ui.selectable_value(&mut self.tab, tab, tab.name());
                }
                // Here rather than in the toolbar, which it would wrap onto a
                // second line, shifting the whole window as files are switched.
                if let Some(msg) = self.calibration_summary() {
                    ui.separator();
                    ui.colored_label(WARN_RED, msg);
                }
            });
            ui.separator();

            match self.tab {
                Tab::View => self.show_view_tab(ui),
                Tab::Profile => self.show_profile_tab(ui),
                Tab::Filter => self.show_filter_tab(ui, ctx),
                Tab::View3D => self.show_view3d_tab(ui),
                Tab::Rings => {
                    // Detection reads the file itself, so it needs the
                    // calibration of the selected file, not of the image that
                    // is still up while that one loads.
                    let current = self.selected.as_deref().filter(|_| self.image_is_current());
                    let cal = self.active_calibration();
                    self.rings.show(ui, ctx, current, cal, self.view.colormap());
                }
            }
        });

        // The status bar is laid out before the image, so it is one frame
        // behind; paint again when what it shows has changed.
        let readout = self.hover_readout();
        if readout != self.readout {
            self.readout = readout;
            ctx.request_repaint();
        }

        // Not on every step of a drag.
        if !ctx.input(|i| i.pointer.any_down()) {
            self.save_settings();
        }
    }
}

impl eframe::App for AfmViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.show_root(ui);
    }

    fn on_exit(&mut self, gl: Option<&glow::Context>) {
        self.save_settings();
        if let (Some(gl), Some(renderer)) = (gl, &self.renderer) {
            renderer.lock().unwrap().destroy(gl);
        }
    }
}
