//! Reusable egui widget for viewing a [`HeightImage`].
//!
//! [`AfmImageView`] owns everything about *how* a height map is shown —
//! colormap, Z window, pan/zoom, and the line-profile analysis with its
//! draggable handles, A/B markers and CSV/PNG export — but nothing about where
//! the data came from. It only uses `egui` and `egui_plot`, so it works under
//! any eframe renderer (wgpu or glow).
//!
//! Quick use:
//!
//! ```no_run
//! # fn demo(ui: &mut egui::Ui, view: &mut afm_files::AfmImageView) {
//! use afm_files::{AfmImageView, HeightImage};
//! let data = vec![0.0_f32; 64 * 64];
//! view.set_image(HeightImage::new(64, 64, data, 100.0, 100.0).unwrap());
//! view.ui(ui); // toolbar + image or line-profile panel
//! # }
//! ```
//!
//! The pieces (`colormap_combo`, `z_range_ui`, `image_ui`, `profile_ui`, …) are
//! public too, so an application can lay them out itself — the standalone
//! Kintuba viewer does exactly that.

use crate::analysis::{
    export_csv, export_profile_png, judge_display_range, line_profile, nice_scale,
};
use crate::colormap::{to_color_image, Colormap};
use crate::export::ask_save_path;
use crate::height_image::HeightImage;
use egui::{
    Color32, Pos2, Rect, Stroke, StrokeKind, TextureHandle, TextureId, TextureOptions, Vec2,
};
use egui_plot::{Line, Plot, PlotPoints, Points, VLine};

/// Warning red, used for the calibration frame and status warnings.
pub const WARN_RED: Color32 = Color32::from_rgb(220, 60, 60);

const MARKER_A: Color32 = Color32::from_rgb(50, 130, 255);
const MARKER_B: Color32 = Color32::from_rgb(220, 60, 60);

/// Which panel [`AfmImageView::ui`] shows below its toolbar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewMode {
    /// The height map with pan/zoom and a scale bar.
    #[default]
    Image,
    /// The height map next to a line-profile plot.
    Profile,
}

/// The pixel under the mouse cursor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoverSample {
    pub col: usize,
    pub row: usize,
    /// Cursor position in nm from the image's top-left corner.
    pub x_nm: f32,
    pub y_nm: f32,
    pub height_nm: f32,
}

/// Viewer state for one height map. Keep it across frames and call
/// [`AfmImageView::ui`] (or the individual panels) every frame.
pub struct AfmImageView {
    salt: egui::IdSalt,
    image: Option<HeightImage>,
    image_error: Option<String>,
    texture: Option<TextureHandle>,
    texture_dirty: bool,

    colormap: Colormap,
    z_min: f32,
    z_max: f32,
    z_data_min: f32,
    z_data_max: f32,

    zoom: f32,
    pan: Vec2,

    // Profile line in fractional image coords [0,1]x[0,1].
    line_p0: Option<Pos2>,
    line_p1: Option<Pos2>,
    drag_target: Option<u8>, // 0 = p0, 1 = p1
    profile: Vec<(f32, f32)>,
    // Profile plot markers (distance in nm).
    plot_marker_a: Option<f64>,
    plot_marker_b: Option<f64>,

    status_msg: String,
    status_warn: bool,
    inline_status: bool,
    frame_warning: bool,
    mode: ViewMode,
    hover: Option<HoverSample>,
    source: Option<std::path::PathBuf>,
    export_enabled: bool,
}

impl Default for AfmImageView {
    fn default() -> Self {
        Self {
            salt: egui::IdSalt::new("afm_image_view"),
            image: None,
            image_error: None,
            texture: None,
            texture_dirty: false,
            colormap: Colormap::AfmHot,
            z_min: 0.0,
            z_max: 1.0,
            z_data_min: 0.0,
            z_data_max: 1.0,
            zoom: 1.0,
            pan: Vec2::ZERO,
            line_p0: None,
            line_p1: None,
            drag_target: None,
            profile: vec![],
            plot_marker_a: None,
            plot_marker_b: None,
            status_msg: String::new(),
            status_warn: false,
            inline_status: true,
            frame_warning: false,
            mode: ViewMode::Image,
            hover: None,
            source: None,
            export_enabled: true,
        }
    }
}

// ── coordinate helpers ────────────────────────────────────────────────────────

/// Map a fractional image coordinate to screen space given the image rect and zoom/pan.
fn frac_to_screen(frac: Pos2, rect: Rect, zoom: f32, pan: Vec2) -> Pos2 {
    let origin = image_origin(rect, zoom, pan);
    let size = rect.size() * zoom;
    egui::pos2(origin.x + frac.x * size.x, origin.y + frac.y * size.y)
}

/// Map a screen position back to fractional image coordinates.
fn screen_to_frac(pos: Pos2, rect: Rect, zoom: f32, pan: Vec2) -> Pos2 {
    let origin = image_origin(rect, zoom, pan);
    let size = rect.size() * zoom;
    egui::pos2((pos.x - origin.x) / size.x, (pos.y - origin.y) / size.y)
}

/// Top-left corner of the (possibly zoomed + panned) image inside `rect`.
fn image_origin(rect: Rect, zoom: f32, pan: Vec2) -> Pos2 {
    let cx = rect.center().x + pan.x - rect.width() * zoom * 0.5;
    let cy = rect.center().y + pan.y - rect.height() * zoom * 0.5;
    egui::pos2(cx, cy)
}

/// Zoom by `factor`, keeping the point under the cursor in place. `cursor` is
/// measured from the centre of the image area. At the ends of `range` the pan
/// stops together with the zoom.
pub fn zoom_toward(
    zoom: &mut f32,
    pan: &mut Vec2,
    cursor: Vec2,
    factor: f32,
    range: std::ops::RangeInclusive<f32>,
) {
    let new = (*zoom * factor).clamp(*range.start(), *range.end());
    let applied = new / *zoom;
    *pan = cursor - (cursor - *pan) * applied;
    *zoom = new;
}

impl AfmImageView {
    pub fn new() -> Self {
        Self::default()
    }

    /// Distinguish this view's widget ids (plot, combo box) from another
    /// `AfmImageView` shown in the same window.
    pub fn with_id_salt(mut self, salt: impl egui::AsIdSalt) -> Self {
        self.salt = egui::IdSalt::new(salt);
        self
    }

    // ── image ────────────────────────────────────────────────────────────────

    /// Show a new image. Resets pan/zoom, the profile line and the markers, and
    /// picks a Z window automatically from the data. An invalid image (see
    /// [`HeightImage::validate`]) is not shown; the error is displayed instead
    /// and is available from [`AfmImageView::image_error`].
    pub fn set_image(&mut self, image: HeightImage) {
        self.line_p0 = None;
        self.line_p1 = None;
        self.drag_target = None;
        self.profile = vec![];
        self.plot_marker_a = None;
        self.plot_marker_b = None;
        self.reset_view();
        if self.install(image) {
            self.auto_z_range();
        }
    }

    /// Replace the data while keeping the view: pan/zoom, the Z window, the
    /// profile line (its profile is recomputed) and the markers all stay. Meant
    /// for images that are refreshed in place, e.g. a running simulation.
    pub fn update_image(&mut self, image: HeightImage) {
        if self.install(image) {
            self.recompute_profile();
        } else {
            self.profile = vec![];
        }
    }

    /// Validate and store `image`, refresh the data range. Returns whether it
    /// was accepted.
    fn install(&mut self, image: HeightImage) -> bool {
        self.texture = None;
        self.texture_dirty = true;
        self.hover = None;
        match image.validate() {
            Ok(()) => {
                (self.z_data_min, self.z_data_max) = image.data_range().unwrap_or((0.0, 1.0));
                self.image = Some(image);
                self.image_error = None;
                true
            }
            Err(e) => {
                self.image = None;
                self.image_error = Some(e);
                false
            }
        }
    }

    /// Remove the image (and any error from a rejected one).
    pub fn clear_image(&mut self) {
        self.image = None;
        self.image_error = None;
        self.texture = None;
        self.profile = vec![];
        self.hover = None;
    }

    pub fn image(&self) -> Option<&HeightImage> {
        self.image.as_ref()
    }

    /// Why the last image passed to `set_image`/`update_image` was rejected.
    pub fn image_error(&self) -> Option<&str> {
        self.image_error.as_deref()
    }

    // ── display settings ─────────────────────────────────────────────────────

    pub fn colormap(&self) -> Colormap {
        self.colormap
    }

    pub fn set_colormap(&mut self, colormap: Colormap) {
        if self.colormap != colormap {
            self.colormap = colormap;
            self.texture_dirty = true;
        }
    }

    /// Current colour window `(z_min, z_max)` in nm.
    pub fn z_range(&self) -> (f32, f32) {
        (self.z_min, self.z_max)
    }

    pub fn set_z_range(&mut self, z_min: f32, z_max: f32) {
        self.z_min = z_min;
        self.z_max = z_max;
        self.texture_dirty = true;
    }

    /// `(min, max)` of the current image's data, in nm.
    pub fn data_range(&self) -> (f32, f32) {
        (self.z_data_min, self.z_data_max)
    }

    /// Set the Z window to the full data range (the "Data Range" button).
    pub fn reset_z_range(&mut self) {
        self.set_z_range(self.z_data_min, self.z_data_max);
    }

    /// Pick the Z window from the data, as [`set_image`](Self::set_image) does:
    /// the full range, extended downwards when the image would be mostly black.
    pub fn auto_z_range(&mut self) {
        if let Some(img) = &self.image {
            let (lo, hi) = judge_display_range(&img.data, self.z_data_min, self.z_data_max);
            self.set_z_range(lo, hi);
        }
    }

    /// The pixel under the cursor, as of the last frame an image was drawn.
    pub fn hover(&self) -> Option<HoverSample> {
        self.hover
    }

    /// Reset pan and zoom.
    pub fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    pub fn mode(&self) -> ViewMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: ViewMode) {
        self.mode = mode;
    }

    /// Frame the image in thick red, e.g. while a calibration is in effect.
    pub fn set_frame_warning(&mut self, warn: bool) {
        self.frame_warning = warn;
    }

    pub fn frame_warning(&self) -> bool {
        self.frame_warning
    }

    /// Stroke for the frame around the image: `normal`, or a thicker red one
    /// while [`set_frame_warning`](Self::set_frame_warning) is on.
    pub fn frame_stroke(&self, normal: Stroke) -> Stroke {
        if self.frame_warning {
            Stroke::new(normal.width.max(3.0), WARN_RED)
        } else {
            normal
        }
    }

    /// Largest size with the sample's true X:Y aspect that fits in a
    /// `side` x `side` box. Falls back to a square when no image is loaded or
    /// the extents are degenerate.
    pub fn image_display_size(&self, side: f32) -> Vec2 {
        let side = side.max(1.0);
        let aspect = self
            .image
            .as_ref()
            .map(|i| i.scan_size_x_nm / i.scan_size_y_nm)
            .filter(|a| a.is_finite() && *a > 0.0)
            .unwrap_or(1.0);
        if aspect >= 1.0 {
            Vec2::new(side, side / aspect)
        } else {
            Vec2::new(side * aspect, side)
        }
    }

    // ── profile ──────────────────────────────────────────────────────────────

    /// The current line profile as `(distance_nm, height_nm)` samples; empty
    /// until both ends of the line are set.
    pub fn profile(&self) -> &[(f32, f32)] {
        &self.profile
    }

    /// Profile line ends in fractional image coordinates (`0..=1`, origin at
    /// the top-left).
    pub fn profile_line(&self) -> Option<(Pos2, Pos2)> {
        Some((self.line_p0?, self.line_p1?))
    }

    /// Place the profile line (fractional image coordinates, clamped to
    /// `0..=1`) and compute its profile.
    pub fn set_profile_line(&mut self, p0: Pos2, p1: Pos2) {
        let clamp = |p: Pos2| egui::pos2(p.x.clamp(0.0, 1.0), p.y.clamp(0.0, 1.0));
        self.line_p0 = Some(clamp(p0));
        self.line_p1 = Some(clamp(p1));
        self.recompute_profile();
    }

    pub fn clear_profile_line(&mut self) {
        self.line_p0 = None;
        self.line_p1 = None;
        self.drag_target = None;
        self.profile = vec![];
    }

    /// Positions (distance along the profile, nm) of markers A and B.
    pub fn markers(&self) -> (Option<f64>, Option<f64>) {
        (self.plot_marker_a, self.plot_marker_b)
    }

    pub fn clear_markers(&mut self) {
        self.plot_marker_a = None;
        self.plot_marker_b = None;
    }

    fn recompute_profile(&mut self) {
        if let (Some(p0), Some(p1), Some(img)) = (self.line_p0, self.line_p1, &self.image) {
            self.profile = line_profile(img, (p0.x, p0.y), (p1.x, p1.y));
        }
    }

    // ── status line ──────────────────────────────────────────────────────────

    /// The status message and whether it is a warning.
    pub fn status(&self) -> (&str, bool) {
        (&self.status_msg, self.status_warn)
    }

    /// Set the status line, flagging whether it should read as a warning.
    pub fn set_status(&mut self, msg: impl Into<String>, warn: bool) {
        self.status_msg = msg.into();
        self.status_warn = warn;
    }

    /// The file the image came from. The export dialogs propose names and a
    /// folder based on it.
    pub fn set_source(&mut self, source: Option<std::path::PathBuf>) {
        self.source = source;
    }

    /// Whether the profile can be exported (the default). Turn it off while the
    /// image shown is not the one the user has selected.
    pub fn set_export_enabled(&mut self, enabled: bool) {
        self.export_enabled = enabled;
    }

    /// Whether [`ui`](Self::ui) and [`profile_ui`](Self::profile_ui) show the
    /// status line themselves (the default). Turn it off when the application
    /// displays [`status`](Self::status) elsewhere.
    pub fn set_inline_status(&mut self, inline: bool) {
        self.inline_status = inline;
    }

    /// Render the status line, in the warning colour when it is one. Wrapped,
    /// because a long message is easily wider than the panel.
    pub fn show_status(&self, ui: &mut egui::Ui) {
        if self.status_msg.is_empty() {
            return;
        }
        let text = egui::RichText::new(&self.status_msg);
        let text = if self.status_warn {
            text.color(WARN_RED)
        } else {
            text
        };
        ui.add(egui::Label::new(text).wrap());
    }

    // ── UI ───────────────────────────────────────────────────────────────────

    /// All-in-one viewer: a toolbar (Image / Line profile switch, colormap,
    /// Z range, reset view) followed by the selected panel.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        if let Some(err) = &self.image_error {
            ui.colored_label(Color32::RED, format!("Invalid image: {err}"));
            return;
        }
        if self.image.is_none() {
            ui.label("No image loaded.");
            return;
        }
        self.toolbar_ui(ui);
        ui.separator();
        match self.mode {
            ViewMode::Image => {
                if self.inline_status {
                    self.show_status(ui);
                }
                self.image_ui(ui);
            }
            ViewMode::Profile => self.profile_ui(ui),
        }
    }

    /// The toolbar used by [`ui`](Self::ui).
    pub fn toolbar_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.mode, ViewMode::Image, "Image");
            ui.selectable_value(&mut self.mode, ViewMode::Profile, "Line profile");
            ui.separator();
            ui.label("Colormap:");
            self.colormap_combo(ui);
            ui.separator();
            self.z_range_ui(ui);
            ui.separator();
            if ui.button("⟳ Reset View").clicked() {
                self.reset_view();
            }
        });
    }

    /// Colormap selector. Returns whether the colormap changed.
    pub fn colormap_combo(&mut self, ui: &mut egui::Ui) -> bool {
        let prev = self.colormap;
        egui::ComboBox::from_id_salt((self.salt, "cmap"))
            .selected_text(self.colormap.name())
            .show_ui(ui, |ui| {
                for &cmap in Colormap::ALL {
                    ui.selectable_value(&mut self.colormap, cmap, cmap.name());
                }
            });
        let changed = self.colormap != prev;
        if changed {
            self.texture_dirty = true;
        }
        changed
    }

    /// "Z min / Z max" drag values (which may go beyond the data range) plus a
    /// "Data Range" reset button, laid out inline. Returns whether the window
    /// changed.
    pub fn z_range_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let mut z_changed = false;
        ui.label("Z min:");
        let prev = self.z_min;
        ui.add(
            egui::DragValue::new(&mut self.z_min)
                .speed(0.1)
                .suffix(" nm"),
        );
        if (self.z_min - prev).abs() > f32::EPSILON {
            z_changed = true;
        }
        ui.label("Z max:");
        let prev = self.z_max;
        ui.add(
            egui::DragValue::new(&mut self.z_max)
                .speed(0.1)
                .suffix(" nm"),
        );
        if (self.z_max - prev).abs() > f32::EPSILON {
            z_changed = true;
        }
        if ui.button("Data Range").clicked() {
            self.z_min = self.z_data_min;
            self.z_max = self.z_data_max;
            z_changed = true;
        }
        if z_changed {
            self.texture_dirty = true;
        }
        z_changed
    }

    /// (Re)build the colour texture if the image, colormap or Z window changed.
    fn ensure_texture(&mut self, ctx: &egui::Context) {
        if !self.texture_dirty && self.texture.is_some() {
            return;
        }
        self.texture_dirty = false;
        self.texture = self.image.as_ref().map(|img| {
            let ci = to_color_image(
                &img.data,
                img.ny,
                img.nx,
                self.colormap,
                self.z_min,
                self.z_max,
            );
            ctx.load_texture("afm_image", ci, TextureOptions::NEAREST)
        });
    }

    /// The colour-mapped height map as a texture (built on demand), e.g. to
    /// draw it somewhere else.
    pub fn texture(&mut self, ctx: &egui::Context) -> Option<&TextureHandle> {
        self.ensure_texture(ctx);
        self.texture.as_ref()
    }

    /// Allocate the image area, apply drag-to-pan and scroll-to-zoom, and draw
    /// `texture` plus the frame. Shared by every panel so they pan and zoom as
    /// one.
    fn canvas(
        &mut self,
        ui: &mut egui::Ui,
        size: Vec2,
        texture: Option<TextureId>,
        frame: Stroke,
        kind: StrokeKind,
        allow_pan: bool,
    ) -> (egui::Response, egui::Painter) {
        let ctx = ui.ctx().clone();
        let (response, painter) = ui.allocate_painter(size, egui::Sense::click_and_drag());
        let rect = response.rect;

        // Pan via drag
        if response.dragged() && allow_pan {
            self.pan += response.drag_delta();
        }

        // Zoom via scroll, toward the cursor
        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 && response.hovered() {
            let factor = (1.0 + scroll * 0.001).clamp(0.8, 1.25);
            let cursor = response.hover_pos().unwrap_or(rect.center()) - rect.center();
            zoom_toward(&mut self.zoom, &mut self.pan, cursor, factor, 0.1..=50.0);
        }
        self.hover = response
            .hover_pos()
            .and_then(|p| self.sample_at(screen_to_frac(p, rect, self.zoom, self.pan)));

        // Draw image
        if let Some(tex) = texture {
            let origin = image_origin(rect, self.zoom, self.pan);
            let size = rect.size() * self.zoom;
            painter.image(
                tex,
                Rect::from_min_size(origin, size),
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Border around the image area — red while the frame warning is on.
        painter.rect_stroke(rect, 0.0, self.frame_stroke(frame), kind);

        (response, painter)
    }

    /// The pixel at a fractional image position, or `None` outside the image.
    fn sample_at(&self, frac: Pos2) -> Option<HoverSample> {
        let img = self.image.as_ref()?;
        if !(0.0..1.0).contains(&frac.x) || !(0.0..1.0).contains(&frac.y) {
            return None;
        }
        let col = (frac.x * img.nx as f32) as usize;
        let row = (frac.y * img.ny as f32) as usize;
        Some(HoverSample {
            col,
            row,
            x_nm: frac.x * img.scan_size_x_nm,
            y_nm: frac.y * img.scan_size_y_nm,
            height_nm: img.height_at(col, row)?,
        })
    }

    fn draw_scale_bar(&self, painter: &egui::Painter, rect: Rect) {
        let Some(img) = &self.image else { return };
        let bar_nm = nice_scale(img.scan_size_x_nm / 5.0);
        let bar_px = (bar_nm / img.scan_size_x_nm) * rect.width() * self.zoom;
        let bar_y = rect.max.y - 12.0;
        let bar_x0 = rect.min.x + 10.0;
        painter.line_segment(
            [
                egui::pos2(bar_x0, bar_y),
                egui::pos2(bar_x0 + bar_px, bar_y),
            ],
            Stroke::new(3.0_f32, Color32::WHITE),
        );
        painter.text(
            egui::pos2(bar_x0 + bar_px + 4.0, bar_y),
            egui::Align2::LEFT_CENTER,
            format!("{bar_nm:.0} nm"),
            egui::FontId::proportional(12.0),
            Color32::WHITE,
        );
    }

    /// Draw any texture with this view's pan/zoom, frame and scale bar, sized
    /// to the image's true aspect inside a `side` x `side` box. Use it to show
    /// a derived rendering (e.g. a filtered copy) that pans and zooms together
    /// with [`image_ui`](Self::image_ui).
    pub fn canvas_ui(
        &mut self,
        ui: &mut egui::Ui,
        side: f32,
        texture: Option<TextureId>,
        frame: Stroke,
        kind: StrokeKind,
    ) -> egui::Response {
        let size = self.image_display_size(side);
        let (response, painter) = self.canvas(ui, size, texture, frame, kind, true);
        self.draw_scale_bar(&painter, response.rect);
        response
    }

    /// The height map, filling the available space at its true aspect, with
    /// drag-to-pan, scroll-to-zoom and a scale bar.
    pub fn image_ui(&mut self, ui: &mut egui::Ui) -> egui::Response {
        self.ensure_texture(ui.ctx());
        let avail = ui.available_size();
        let base_side = avail.x.min(avail.y) - 20.0;
        let tex = self.texture.as_ref().map(|t| t.id());
        self.canvas_ui(
            ui,
            base_side,
            tex,
            Stroke::new(1.0_f32, Color32::BLACK),
            StrokeKind::Inside,
        )
    }

    /// Line-profile analysis: click the image to set the start and end of a
    /// line, drag the green/red handles to adjust; the cross-section is
    /// plotted beside it. Click the plot to place markers A and B (ΔD / ΔH are
    /// shown), right-click to clear; the profile can be saved as CSV or PNG.
    pub fn profile_ui(&mut self, ui: &mut egui::Ui) {
        if self.image.is_none() {
            ui.label("No image loaded.");
            return;
        }
        self.ensure_texture(ui.ctx());

        ui.horizontal(|ui| {
            ui.label("Click: set start/end. Drag handles to adjust.");
            if ui.button("Clear Line").clicked() {
                self.clear_profile_line();
                self.set_status(String::new(), false);
            }
            if self.inline_status {
                self.show_status(ui);
            }
        });

        let avail = ui.available_size();
        let image_side = (avail.x * 0.5).min(avail.y - 60.0);
        let ctx = ui.ctx().clone();

        ui.horizontal(|ui| {
            // ── image panel ──────────────────────────────────────────────────
            let tex = self.texture.as_ref().map(|t| t.id());
            let size = self.image_display_size(image_side);
            let allow_pan = self.drag_target.is_none();
            let (response, painter) = self.canvas(
                ui,
                size,
                tex,
                Stroke::new(1.0_f32, Color32::from_gray(100)),
                // The painter is clipped to the image, so an outside stroke —
                // and with it the red calibration frame — would not show.
                StrokeKind::Inside,
                allow_pan,
            );
            let rect = response.rect;

            // ── handle drag start ────────────────────────────────────────────
            const HANDLE_R: f32 = 7.0;
            const GRAB_R: f32 = 14.0;

            if response.drag_started() {
                let press = ctx.input(|i| i.pointer.press_origin());
                if let Some(pos) = press.or(response.interact_pointer_pos()) {
                    // `canvas` has already panned by this frame's movement.
                    let panned = if allow_pan {
                        response.drag_delta()
                    } else {
                        Vec2::ZERO
                    };
                    self.pan -= panned;
                    let mut target: Option<u8> = None;
                    if let Some(p0) = self.line_p0 {
                        let sp0 = frac_to_screen(p0, rect, self.zoom, self.pan);
                        if (pos - sp0).length() < GRAB_R {
                            target = Some(0);
                        }
                    }
                    if target.is_none() {
                        if let Some(p1) = self.line_p1 {
                            let sp1 = frac_to_screen(p1, rect, self.zoom, self.pan);
                            if (pos - sp1).length() < GRAB_R {
                                target = Some(1);
                            }
                        }
                    }
                    self.drag_target = target;
                    if target.is_none() {
                        self.pan += panned;
                    }
                }
            }

            // ── handle drag ──────────────────────────────────────────────────
            if response.dragged() {
                if let Some(target) = self.drag_target {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let frac = screen_to_frac(pos, rect, self.zoom, self.pan);
                        let frac = egui::pos2(frac.x.clamp(0.0, 1.0), frac.y.clamp(0.0, 1.0));
                        match target {
                            0 => self.line_p0 = Some(frac),
                            _ => self.line_p1 = Some(frac),
                        }
                        // Recompute profile on every drag step
                        self.recompute_profile();
                    }
                }
            }

            if response.drag_stopped() {
                self.drag_target = None;
            }

            // ── click to set points (only when not dragging a handle) ────────
            if response.clicked() && self.drag_target.is_none() {
                if let Some(pos) = response.interact_pointer_pos() {
                    // Ignore click if it landed on an existing handle
                    let near = |p: Option<Pos2>| {
                        p.map(|p| {
                            (pos - frac_to_screen(p, rect, self.zoom, self.pan)).length() < GRAB_R
                        })
                        .unwrap_or(false)
                    };
                    let on_p0 = near(self.line_p0);
                    let on_p1 = near(self.line_p1);

                    if !on_p0 && !on_p1 {
                        let frac = screen_to_frac(pos, rect, self.zoom, self.pan);
                        let frac = egui::pos2(frac.x.clamp(0.0, 1.0), frac.y.clamp(0.0, 1.0));
                        if self.line_p0.is_none() || self.line_p1.is_some() {
                            self.line_p0 = Some(frac);
                            self.line_p1 = None;
                            self.profile = vec![];
                            // They measured the previous line.
                            self.clear_markers();
                            self.set_status("Start set. Click for end.", false);
                        } else {
                            self.line_p1 = Some(frac);
                            self.recompute_profile();
                            self.set_status(
                                format!("{} profile points", self.profile.len()),
                                false,
                            );
                        }
                    }
                }
            }

            // ── cursor hint near handles ─────────────────────────────────────
            if let Some(cursor) = ctx.input(|i| i.pointer.hover_pos()) {
                let near_handle = [self.line_p0, self.line_p1].iter().any(|opt| {
                    opt.map(|p| {
                        (cursor - frac_to_screen(p, rect, self.zoom, self.pan)).length() < GRAB_R
                    })
                    .unwrap_or(false)
                });
                if near_handle && rect.contains(cursor) {
                    ctx.set_cursor_icon(egui::CursorIcon::Grab);
                }
            }

            // ── draw overlay ─────────────────────────────────────────────────
            if let Some(p0) = self.line_p0 {
                let sp0 = frac_to_screen(p0, rect, self.zoom, self.pan);
                if let Some(p1) = self.line_p1 {
                    let sp1 = frac_to_screen(p1, rect, self.zoom, self.pan);
                    painter.line_segment([sp0, sp1], Stroke::new(2.0_f32, Color32::WHITE));
                    // p1 = red
                    painter.circle_filled(sp1, HANDLE_R, Color32::RED);
                    painter.circle_stroke(sp1, HANDLE_R, Stroke::new(1.5_f32, Color32::WHITE));
                }
                // p0 = green
                painter.circle_filled(sp0, HANDLE_R, Color32::GREEN);
                painter.circle_stroke(sp0, HANDLE_R, Stroke::new(1.5_f32, Color32::WHITE));
            }

            // ── cross-section plot ───────────────────────────────────────────
            ui.vertical(|ui| {
                if self.profile.is_empty() {
                    ui.label("(No profile)");
                } else {
                    self.profile_plot_ui(ui, avail.x * 0.45, image_side - 80.0);
                }
            });
        });
    }

    /// The cross-section plot with its marker readout and export buttons.
    fn profile_plot_ui(&mut self, ui: &mut egui::Ui, width: f32, height: f32) {
        let profile = self.profile.clone();

        // Interpolate height at a given x (nm) from the profile
        let interp_height = |x_nm: f64| -> f64 {
            let x = x_nm as f32;
            if let Some(i) = profile.iter().position(|&(d, _)| d >= x) {
                if i == 0 {
                    return profile[0].1 as f64;
                }
                let (d0, h0) = profile[i - 1];
                let (d1, h1) = profile[i];
                let t = if (d1 - d0).abs() < f32::EPSILON {
                    0.0_f32
                } else {
                    (x - d0) / (d1 - d0)
                };
                (h0 + t * (h1 - h0)) as f64
            } else {
                profile.last().map(|&(_, h)| h as f64).unwrap_or(0.0)
            }
        };

        let ma = self.plot_marker_a;
        let mb = self.plot_marker_b;
        let ma_h = ma.map(interp_height);
        let mb_h = mb.map(interp_height);

        let curve: PlotPoints = profile.iter().map(|&(d, h)| [d as f64, h as f64]).collect();

        let plot_resp = Plot::new((self.salt, "profile_plot"))
            .width(width)
            .height(height)
            .x_axis_label("Distance (nm)")
            .y_axis_label("Height (nm)")
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_drag(false)
            .show(ui, |plot_ui| {
                plot_ui.line(Line::new("Height", curve));

                if let Some(xa) = ma {
                    plot_ui.vline(VLine::new("A", xa).color(MARKER_A).width(1.5_f32));
                }
                if let Some(xb) = mb {
                    plot_ui.vline(VLine::new("B", xb).color(MARKER_B).width(1.5_f32));
                }

                if let (Some(xa), Some(ha)) = (ma, ma_h) {
                    plot_ui.points(
                        Points::new("A", vec![[xa, ha]])
                            .radius(5.0_f32)
                            .color(MARKER_A),
                    );
                }
                if let (Some(xb), Some(hb)) = (mb, mb_h) {
                    plot_ui.points(
                        Points::new("B", vec![[xb, hb]])
                            .radius(5.0_f32)
                            .color(MARKER_B),
                    );
                }

                if let (Some(xa), Some(ha), Some(xb), Some(hb)) = (ma, ma_h, mb, mb_h) {
                    plot_ui.line(
                        Line::new("A-B", vec![[xa, ha], [xb, hb]])
                            .color(Color32::from_rgba_premultiplied(200, 200, 200, 160))
                            .width(1.0_f32),
                    );
                }

                plot_ui.pointer_coordinate()
            });

        // Left-click → set A then B alternately
        if plot_resp.response.clicked() {
            if let Some(coord) = plot_resp.inner {
                let x = coord.x;
                if self.plot_marker_a.is_none() || self.plot_marker_b.is_some() {
                    self.plot_marker_a = Some(x);
                    self.plot_marker_b = None;
                } else {
                    self.plot_marker_b = Some(x);
                }
            }
        }
        // Right-click → clear
        if plot_resp.response.secondary_clicked() {
            self.clear_markers();
        }

        // ── Difference readout ────────────────────────────────────────────────
        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| match (ma, ma_h, mb, mb_h) {
                (Some(xa), Some(ha), Some(xb), Some(hb)) => {
                    let dx = xb - xa;
                    let dh = hb - ha;
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            Color32::from_rgb(80, 160, 255),
                            format!("A  {xa:.2} nm,  {ha:.3} nm"),
                        );
                        ui.label("→");
                        ui.colored_label(
                            Color32::from_rgb(240, 80, 80),
                            format!("B  {xb:.2} nm,  {hb:.3} nm"),
                        );
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("ΔD = {dx:+.2} nm"))
                                .size(14.0)
                                .strong(),
                        );
                        ui.add_space(16.0);
                        ui.label(
                            egui::RichText::new(format!("ΔH = {dh:+.3} nm"))
                                .size(14.0)
                                .strong(),
                        );
                    });
                }
                (Some(xa), Some(ha), None, _) => {
                    ui.colored_label(
                        Color32::from_rgb(80, 160, 255),
                        format!("A  {xa:.2} nm,  {ha:.3} nm"),
                    );
                    ui.label("← click to set B");
                }
                _ => {
                    ui.label("Click the plot → A, click again → B");
                    ui.label("Right-click to clear");
                }
            });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let button = |ui: &mut egui::Ui, text: &str| {
                ui.add_enabled(self.export_enabled, egui::Button::new(text))
                    .clicked()
            };
            let (csv, png) = (button(ui, "Save CSV"), button(ui, "Save PNG"));
            if csv {
                if let Some(path) = ask_save_path(self.source.as_deref(), "_profile", "CSV", "csv")
                {
                    match export_csv(&self.profile, &path) {
                        Ok(_) => self.set_status("CSV saved.", false),
                        Err(e) => self.set_status(format!("CSV error: {e}"), true),
                    }
                }
            }
            if png {
                if let Some(path) = ask_save_path(self.source.as_deref(), "_profile", "PNG", "png")
                {
                    match export_profile_png(&self.profile, &path) {
                        Ok(_) => self.set_status("PNG saved.", false),
                        Err(e) => self.set_status(format!("PNG error: {e}"), true),
                    }
                }
            }
            if ui.button("Clear Markers").clicked() {
                self.clear_markers();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_with_extents(x_nm: f32, y_nm: f32) -> HeightImage {
        HeightImage::new(2, 2, vec![0.0, 1.0, 2.0, 3.0], x_nm, y_nm).unwrap()
    }

    #[test]
    fn image_display_size_is_square_without_an_image() {
        let view = AfmImageView::default();
        assert_eq!(view.image_display_size(400.0), egui::vec2(400.0, 400.0));
    }

    #[test]
    fn image_display_size_matches_the_true_aspect_and_fits_the_box() {
        for (x_nm, y_nm) in [(1000.0, 1000.0), (1000.0, 1200.0), (1200.0, 1000.0)] {
            let mut view = AfmImageView::default();
            view.set_image(image_with_extents(x_nm, y_nm));
            let size = view.image_display_size(400.0);
            assert!(
                size.x <= 400.0 + 1e-3 && size.y <= 400.0 + 1e-3,
                "{x_nm}x{y_nm} overflowed the box: {size:?}"
            );
            // One axis must touch the box, or the fit is not maximal.
            assert!(
                (size.x - 400.0).abs() < 1e-3 || (size.y - 400.0).abs() < 1e-3,
                "{x_nm}x{y_nm} did not fill the box: {size:?}"
            );
            assert!(
                ((size.x / size.y) - (x_nm / y_nm)).abs() < 1e-4,
                "{x_nm}x{y_nm} aspect mismatch: {size:?}"
            );
        }
    }

    #[test]
    fn frame_turns_red_only_while_the_warning_is_on() {
        let black = Stroke::new(1.0_f32, Color32::BLACK);
        let mut view = AfmImageView::default();
        assert_eq!(view.frame_stroke(black), black);
        view.set_frame_warning(true);
        let stroke = view.frame_stroke(black);
        assert_eq!(stroke.color, WARN_RED);
        assert!(stroke.width >= 3.0, "red frame should be thicker");
        view.set_frame_warning(false);
        assert_eq!(view.frame_stroke(black), black);
    }

    #[test]
    fn status_warning_flag_does_not_leak_into_the_next_message() {
        let mut view = AfmImageView::default();
        view.set_status("Save error: nope", true);
        assert!(view.status().1);
        view.set_status("CSV saved.", false);
        assert!(
            !view.status().1,
            "a plain message must not inherit the warning colour"
        );
    }

    #[test]
    fn set_image_resets_the_view_and_picks_a_z_window() {
        let mut view = AfmImageView::default();
        view.set_image(image_with_extents(10.0, 10.0));
        view.set_profile_line(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        assert!(!view.profile().is_empty());
        assert_eq!(view.data_range(), (0.0, 3.0));

        view.set_image(image_with_extents(10.0, 10.0));
        assert!(view.profile().is_empty());
        assert!(view.profile_line().is_none());
        assert_eq!(view.zoom(), 1.0);
    }

    #[test]
    fn update_image_keeps_the_line_and_window_but_refreshes_the_profile() {
        let mut view = AfmImageView::default();
        view.set_image(image_with_extents(10.0, 10.0));
        view.set_z_range(-5.0, 5.0);
        view.set_profile_line(egui::pos2(0.0, 0.0), egui::pos2(1.0, 0.0));
        let before = view.profile().to_vec();

        let bumped = HeightImage::new(2, 2, vec![10.0, 11.0, 12.0, 13.0], 10.0, 10.0).unwrap();
        view.update_image(bumped);
        assert_eq!(view.z_range(), (-5.0, 5.0));
        assert!(view.profile_line().is_some());
        assert_eq!(view.profile().len(), before.len());
        assert!(view.profile()[0].1 >= 10.0, "profile not recomputed");
        assert_eq!(view.data_range(), (10.0, 13.0));
    }

    #[test]
    fn zooming_stops_panning_at_the_limits() {
        let cursor = egui::vec2(80.0, -30.0);
        let (mut zoom, mut pan) = (50.0, egui::vec2(12.0, 7.0));
        zoom_toward(&mut zoom, &mut pan, cursor, 1.25, 0.1..=50.0);
        assert_eq!((zoom, pan), (50.0, egui::vec2(12.0, 7.0)));

        // Away from the limits the point under the cursor stays put.
        let (mut zoom, mut pan) = (2.0, egui::vec2(12.0, 7.0));
        let before = (cursor - pan) / zoom;
        zoom_toward(&mut zoom, &mut pan, cursor, 1.25, 0.1..=50.0);
        assert_eq!(zoom, 2.5);
        assert!(((cursor - pan) / zoom - before).length() < 1e-4);
    }

    #[test]
    fn sample_at_reads_the_pixel_and_position_under_the_cursor() {
        let mut view = AfmImageView::default();
        view.set_image(image_with_extents(100.0, 200.0));
        let s = view.sample_at(egui::pos2(0.75, 0.25)).unwrap();
        assert_eq!((s.col, s.row, s.height_nm), (1, 0, 1.0));
        assert_eq!((s.x_nm, s.y_nm), (75.0, 50.0));
        assert!(view.sample_at(egui::pos2(1.0, 0.5)).is_none());
        assert!(view.sample_at(egui::pos2(-0.01, 0.5)).is_none());
    }

    /// Feed one frame of `events` to the profile panel; returns the shapes.
    fn profile_frame(
        ctx: &egui::Context,
        view: &mut AfmImageView,
        events: Vec<egui::Event>,
    ) -> Vec<egui::epaint::ClippedShape> {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1000.0, 800.0))),
            events,
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| view.profile_ui(ui));
        });
        let shapes = out.shapes.clone();
        out.drop_without_applying_deltas();
        shapes
    }

    #[test]
    fn the_red_frame_is_visible_in_the_profile_panel() {
        let mut view = AfmImageView::default();
        view.set_image(image_with_extents(100.0, 100.0));
        view.set_frame_warning(true);
        let shapes = profile_frame(&egui::Context::default(), &mut view, vec![]);
        let (frame, clip) = shapes
            .iter()
            .find_map(|c| match &c.shape {
                egui::Shape::Rect(r) if r.stroke.color == WARN_RED => Some((r, c.clip_rect)),
                _ => None,
            })
            .expect("red frame painted");
        assert_eq!(frame.stroke_kind, StrokeKind::Inside);
        assert!(
            clip.contains_rect(frame.rect),
            "{:?} vs {clip:?}",
            frame.rect
        );
    }

    #[test]
    fn starting_a_new_line_drops_the_old_lines_markers() {
        let mut view = AfmImageView::default();
        view.set_image(image_with_extents(100.0, 100.0));
        view.set_profile_line(egui::pos2(0.8, 0.8), egui::pos2(0.9, 0.9));
        (view.plot_marker_a, view.plot_marker_b) = (Some(1.0), Some(2.0));

        let ctx = egui::Context::default();
        let pos = egui::pos2(100.0, 150.0);
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        profile_frame(&ctx, &mut view, vec![egui::Event::PointerMoved(pos)]);
        profile_frame(&ctx, &mut view, vec![button(true)]);
        profile_frame(&ctx, &mut view, vec![button(false)]);

        assert!(view.line_p0.is_some() && view.line_p1.is_none(), "new line");
        assert_eq!(view.markers(), (None, None));
    }

    #[test]
    fn invalid_images_are_rejected_without_panicking() {
        let mut view = AfmImageView::default();
        let bad = HeightImage {
            nx: 3,
            ny: 3,
            data: vec![0.0; 4],
            scan_size_x_nm: 1.0,
            scan_size_y_nm: 1.0,
            origin_nm: [0.0, 0.0],
            name: String::new(),
        };
        view.set_image(bad);
        assert!(view.image().is_none());
        assert!(view.image_error().is_some());
        // Rendering the error state must not panic either.
        run_frame(&mut view);
    }

    /// Run one full egui pass over `view.ui`.
    fn run_frame(view: &mut AfmImageView) {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1000.0, 800.0))),
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| view.ui(ui));
        })
        // No renderer here to apply the texture uploads to.
        .drop_without_applying_deltas();
    }

    #[test]
    fn every_mode_renders_a_frame() {
        let mut view = AfmImageView::default();
        view.set_image(image_with_extents(1000.0, 1000.0));
        run_frame(&mut view);
        view.set_mode(ViewMode::Profile);
        view.set_profile_line(egui::pos2(0.1, 0.1), egui::pos2(0.9, 0.9));
        run_frame(&mut view);
        assert!(
            view.texture.is_some(),
            "texture should be built while shown"
        );
    }
}
