//! Kintuba AFM Viewer as a library.
//!
//! * [`HeightImage`] — a file-format-independent height map (nm, row-major).
//! * [`AfmImageView`] — a reusable egui widget showing a `HeightImage` with
//!   colormaps (AFM Hot / Gray / Viridis), Z-range controls, pan/zoom and a
//!   line-profile analysis panel (draggable handles, A/B markers with ΔD/ΔH,
//!   CSV/PNG export). Depends only on `egui` + `egui_plot`, so it runs under
//!   any eframe renderer (wgpu or glow).
//! * [`parser`] — Bruker Nanoscope `.spm` reader, [`calibration`] — per-
//!   instrument XYZ factors, [`name_filter`] — the file-list filter syntax,
//!   [`colormap`] / [`analysis`] / [`filter`] — rendering, export and filter
//!   helpers.
//! * [`view3d`] (feature `view3d-glow`) — the OpenGL 3D surface renderer; it
//!   needs eframe's glow backend.
//!
//! The standalone viewer binary is built with the `app` feature (on by
//! default). Library users should depend with `default-features = false`.

pub mod analysis;
pub mod calibration;
pub mod colormap;
pub mod export;
pub mod filter;
pub mod height_image;
pub mod name_filter;
pub mod parser;
pub mod view;
#[cfg(feature = "view3d-glow")]
pub mod view3d;

pub use colormap::Colormap;
pub use height_image::HeightImage;
pub use view::{AfmImageView, HoverSample, ViewMode};

/// Re-exported so dependants can name the exact egui this crate was built
/// against.
pub use egui;
pub use egui_plot;
