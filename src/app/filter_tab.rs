//! The Filter tab: a filtered copy of the image, for display and export.

use super::AfmViewerApp;
use afm_files::colormap::to_color_image;
use afm_files::filter::{gaussian_2d, parse_kernel, separable_2d, Edge};
use afm_files::view::WARN_RED;
use afm_files::Colormap;
use egui::{TextureHandle, TextureOptions};

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    None,
    Gaussian,
    Custom,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::None, Kind::Gaussian, Kind::Custom];

    fn name(self) -> &'static str {
        match self {
            Kind::None => "None",
            Kind::Gaussian => "Gaussian",
            Kind::Custom => "Custom",
        }
    }
}

/// Everything the filtered samples depend on besides the image.
#[derive(PartialEq, Clone)]
enum Filter {
    None,
    Gaussian(f32),
    Custom(Vec<f32>),
}

/// Filtered samples and what they were computed from (image generation).
struct Filtered {
    gen: u64,
    filter: Filter,
    data: Vec<f32>,
}

pub(super) struct FilterTab {
    kind: Kind,
    sigma: f32,
    kernel_text: String,
    kernel: Vec<f32>,
    kernel_error: Option<String>,
    result: Option<Filtered>,
    /// The texture of `result`, with the colormap and Z window it was drawn in.
    texture: Option<(Colormap, (f32, f32), TextureHandle)>,
}

impl Default for FilterTab {
    fn default() -> Self {
        Self {
            kind: Kind::None,
            sigma: 1.0,
            kernel_text: "1,2,1".to_string(),
            kernel: vec![1.0, 2.0, 1.0],
            kernel_error: None,
            result: None,
            texture: None,
        }
    }
}

impl FilterTab {
    pub(super) fn data(&self) -> Option<&[f32]> {
        self.result.as_ref().map(|r| r.data.as_slice())
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.label("Filter:");
        egui::ComboBox::from_id_salt("img_filter")
            .selected_text(self.kind.name())
            .show_ui(ui, |ui| {
                for k in Kind::ALL {
                    ui.selectable_value(&mut self.kind, k, k.name());
                }
            });
        match self.kind {
            Kind::None => {}
            Kind::Gaussian => {
                ui.label("σ:");
                ui.add(
                    egui::DragValue::new(&mut self.sigma)
                        .speed(0.1)
                        .range(0.1..=50.0)
                        .suffix(" px"),
                );
            }
            Kind::Custom => {
                ui.label("Kernel (separable 1D):");
                let edit = ui
                    .add(egui::TextEdit::singleline(&mut self.kernel_text).desired_width(160.0))
                    .on_hover_text("Comma-separated weights, e.g. 1,2,1");
                let entered = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Apply").clicked() || entered {
                    self.apply_kernel();
                }
                if let Some(e) = &self.kernel_error {
                    ui.colored_label(WARN_RED, e);
                }
            }
        }
    }

    /// Use the typed kernel, or report why it cannot be and keep the old one.
    fn apply_kernel(&mut self) {
        match parse_kernel(&self.kernel_text) {
            Ok(k) => {
                self.kernel = k;
                self.kernel_error = None;
            }
            Err(e) => self.kernel_error = Some(format!("{e} — not applied")),
        }
    }

    fn filter(&self) -> Filter {
        match self.kind {
            Kind::None => Filter::None,
            Kind::Gaussian => Filter::Gaussian(self.sigma),
            Kind::Custom => Filter::Custom(self.kernel.clone()),
        }
    }
}

impl AfmViewerApp {
    pub(super) fn show_filter_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if !self.image_or_hint(ui) {
            return;
        }
        let mut save = false;
        ui.horizontal_wrapped(|ui| {
            self.filter.controls(ui);
            ui.separator();
            save = self.save_controls(ui);
        });
        self.update_filtered(ctx);
        if save {
            if let Some(data) = self.filter.data() {
                let status = self.save_image(data, "_filtered");
                self.set_status_opt(status);
            }
        }
        ui.separator();

        // Same pan/zoom as the View and Profile tabs.
        let avail = ui.available_size();
        let side = avail.x.min(avail.y) - 20.0;
        let tex = self.filter.texture.as_ref().map(|t| t.2.id());
        self.view.canvas_ui(
            ui,
            side,
            tex,
            egui::Stroke::new(1.0_f32, egui::Color32::BLACK),
            egui::StrokeKind::Inside,
        );
    }

    /// Bring the filtered samples and their texture up to date with the image,
    /// the filter, the colormap and the Z window.
    pub(super) fn update_filtered(&mut self, ctx: &egui::Context) {
        let Some(img) = &self.image else { return };
        let tab = &mut self.filter;
        let filter = tab.filter();
        let (w, h) = (img.samps_per_line, img.number_of_lines);
        let fresh = tab
            .result
            .as_ref()
            .is_some_and(|r| r.gen == self.image_gen && r.filter == filter);
        if !fresh {
            let data = match &filter {
                Filter::None => img.data.clone(),
                Filter::Gaussian(s) => gaussian_2d(&img.data, w, h, *s, Edge::Renormalize),
                Filter::Custom(k) => separable_2d(&img.data, w, h, k, Edge::Renormalize),
            };
            tab.result = Some(Filtered {
                gen: self.image_gen,
                filter,
                data,
            });
            tab.texture = None;
        }
        let (cmap, z) = (self.view.colormap(), self.view.z_range());
        let drawn = tab.texture.as_ref().map(|t| (t.0, t.1));
        if drawn != Some((cmap, z)) {
            if let Some(r) = &tab.result {
                let ci = to_color_image(&r.data, h, w, cmap, z.0, z.1);
                let tex = ctx.load_texture("filtered_image", ci, TextureOptions::NEAREST);
                tab.texture = Some((cmap, z, tex));
            }
        }
    }

    #[cfg(test)]
    pub(super) fn filter_texture_id(&self) -> Option<egui::TextureId> {
        self.filter.texture.as_ref().map(|t| t.2.id())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bad_kernel_keeps_the_previous_one() {
        let mut tab = FilterTab {
            kernel_text: "1,o,1".into(),
            ..Default::default()
        };
        tab.apply_kernel();
        assert_eq!(tab.kernel, [1.0, 2.0, 1.0]);
        assert!(tab.kernel_error.is_some());
        tab.kernel_text = "1, 1".into();
        tab.apply_kernel();
        assert_eq!(tab.kernel, [1.0, 1.0]);
        assert!(tab.kernel_error.is_none());
    }
}
