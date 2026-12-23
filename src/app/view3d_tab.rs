//! The 3D surface tab.

use super::AfmViewerApp;
use afm_files::export::ask_save_path;
use afm_files::view::WARN_RED;
use afm_files::view3d::SurfaceRenderer;
use std::sync::{Arc, Mutex};

impl AfmViewerApp {
    pub(super) fn show_view3d_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Z exaggeration:");
            ui.add(egui::Slider::new(&mut self.z_exaggeration, 0.05..=3.0).logarithmic(true));
            if ui
                .add_enabled(self.image_is_current(), egui::Button::new("💾 Save Image"))
                .clicked()
            {
                self.export_request = ask_save_path(self.shown.as_deref(), "_3d", "PNG", "png");
            }
            ui.separator();
            ui.weak("Drag: orbit · Right-drag / Shift-drag: pan · Scroll: zoom");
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
