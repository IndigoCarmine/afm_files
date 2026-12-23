//! The per-instrument calibration dialog.

use super::AfmViewerApp;
use afm_files::calibration::{Calibration, CalibrationTable};
use afm_files::view::WARN_RED;

/// Title of the calibration dialog. The window's `Id` is derived from it, and
/// the tests look the window up by that `Id`, so both sides read it from here
/// rather than repeating the string and drifting apart.
pub(super) const CALIBRATION_WINDOW_TITLE: &str = "Calibration";

impl AfmViewerApp {
    /// Per-instrument XY calibration editor. Values take effect on save, which
    /// reloads the current file so the change is visible immediately.
    ///
    /// Edits land in a draft copy rather than in `self.calibration`, because
    /// `load_file` hands the applied table to the loader: without the copy,
    /// deleting or nudging an entry and then closing the window unsaved would
    /// still change how the *next* file is scaled, while the file on disk — and
    /// so the next session — disagreed.
    pub(super) fn show_calibration_window(&mut self, ctx: &egui::Context) {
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
            let status = match self.calibration.save() {
                Ok(()) => {
                    // The rewritten file no longer has the skipped lines.
                    self.calibration.clear_load_error();
                    draft.clear_load_error();
                    ("Calibration values saved.".to_string(), false)
                }
                Err(e) => (e, true),
            };
            self.set_status(status);
            // Re-read the file so the new factors are folded into the image.
            self.reload(ctx);
        }
        // Keep the draft for as long as the window stays open; dropping it on
        // close means reopening starts from what is actually applied.
        self.calibration_draft = open.then_some(draft);
    }
}
