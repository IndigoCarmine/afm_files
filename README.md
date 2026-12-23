# Kintuba AFM Viewer

A desktop application for viewing and analyzing Bruker Nanoscope SPM files (`.spm`), written in pure Rust with [egui](https://github.com/emilk/egui).

## Features

- **File browser** — Open a folder and list all Nanoscope SPM files (`.spm`, `.000`–`.009`, etc.)
  - Subfolders open in place (click), or become the working folder (right-click); **⬆** goes to the parent folder, **⟳** reads the folder again
  - **↑ / ↓** step through the listed files
  - Drop a folder or an SPM file on the window to open it
  - Name filter with `_`-aware wildcards (see [File name filter](#file-name-filter))
  - Double-click a file to copy its name to the clipboard
- **Height map display** — Renders the AFM height channel as a color image
  - Colormaps: AFM Hot, Gray, Viridis
  - Z-range controls (drag values, extendable beyond data min/max)
  - "Data Range" button to reset to original min/max
- **Polynomial line flattening** — Orders 0–3, default order 2
- **Per-instrument XYZ calibration** — Correct the microscope's lateral and
  height errors automatically (see [Instrument XYZ calibration](#instrument-xyz-calibration))
- **Pan & Zoom** — Scroll wheel to zoom, drag to pan, reset button
- **Cursor readout** — Position (nm) and height (nm) under the cursor, in the status bar
- **Background processing** — Files load and are processed without blocking the window
- **Remembers** the last folder, the colormap and the processing settings
- **Profile tab**
  - Draw a line profile by clicking two points on the image
  - Drag the green (start) and red (end) handles to adjust
  - Cross-section plot showing distance (nm) vs. height (nm)
  - **Marker A/B** — Click on the plot to place two markers; ΔD (distance) and ΔH (height difference) are displayed prominently
  - Right-click on the plot to clear markers
  - Export profile as CSV or PNG
- **Filter tab** — Gaussian or custom-kernel filter for display and PNG export
- **3D tab** — Shaded surface, with PNG export
- **Rings tab** — detect ring-shaped molecules (toroids) and measure their diameters
  (see [Ring detection](#ring-detection))

## Supported File Formats

| Format | Description |
|--------|-------------|
| `.spm` | Bruker Nanoscope SPM (standard extension) |
| `.000`–`.009`, `.00000`, … | Nanoscope files with numeric extensions |

The parser reads the text header up to `\*File list end`, selects the Height channel (Retrace preferred), converts raw LSB values to nanometers using the embedded sensitivity calibration, and optionally applies polynomial line-by-line flattening.

A line profile takes, for each sample, the pixel drawn under the line. Versions up to 0.6.0 rounded to the next pixel (half a pixel off) and skipped samples on the right and bottom edges, so their profiles can differ slightly.

## Build & Run

```sh
cargo run
```

Requires Rust 1.95 or later (egui / eframe 0.37).

### Dependencies

| Crate | Purpose |
|-------|---------|
| `eframe` / `egui` | Native GUI framework |
| `egui_plot` | Profile plot widget |
| `rfd` | Native file dialogs |
| `image` | PNG export |

## Using as a library

Besides the `afm_viewer` binary, the crate builds a library, `afm_files`, so
another egui application can display height maps with this viewer — colormaps
(AFM Hot / Gray / Viridis), Z-range controls with **Data Range** reset,
pan/zoom, and the line-profile analysis (draggable handles, markers A/B with
ΔD/ΔH, CSV/PNG export of the profile).

The library only needs `egui` 0.37 and `egui_plot` 0.38 (plus `rfd`, `image`
with PNG only and `ab_glyph` for the exports). It does not depend on eframe, so
it works under either eframe renderer (wgpu or glow).

```toml
[dependencies]
# From GitHub
afm_files = { git = "https://github.com/IndigoCarmine/afm_files", branch = "master", default-features = false }
# …or from a local checkout
afm_files = { path = "../afm_files", default-features = false }
```

`default-features = false` matters: the default `app` feature is the standalone
viewer and pulls in eframe (glow backend), the clipboard, ring detection and the
3D view.

| Feature | Enables |
|---------|---------|
| `app` *(default)* | The `afm_viewer` binary: eframe (glow), `arboard`, `oignon_frit`, `view3d-glow`, all `image` codecs |
| `view3d-glow` | `afm_files::view3d` — the OpenGL 3D surface renderer (egui_glow paint callbacks; the host must run eframe's **glow** backend) |

```rust
use afm_files::{AfmImageView, HeightImage};

struct MyApp {
    afm: AfmImageView,
}

impl MyApp {
    fn show_heights(&mut self, heights_nm: Vec<f32>, nx: usize, ny: usize, pixel_nm: f32) {
        // Row-major: heights_nm[row * nx + col], row 0 at the top.
        let img = HeightImage::from_pixel_size(nx, ny, heights_nm, pixel_nm, pixel_nm)
            .expect("nx * ny samples")
            .with_name("simulation");
        self.afm.set_image(img); // resets pan/zoom and the profile, picks a Z window
        // self.afm.update_image(img); // refresh in place: keeps view, Z window and profile line
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        self.afm.ui(ui); // toolbar (Image / Line profile, colormap, Z range) + panel
    }
}
```

The pieces of `AfmImageView::ui` are public as well — `colormap_combo`,
`z_range_ui`, `image_ui`, `profile_ui`, `canvas_ui` — along with accessors such
as `colormap()`, `z_range()`, `set_z_range()`, `profile()`, `set_profile_line()`
and `markers()`. The standalone viewer is built from these same calls. Use
`with_id_salt` when showing more than one view in a window. A Nanoscope file
can be turned into a `HeightImage` with
`afm_files::parser::load_spm(...)?.to_height_image()`.

## Usage

1. Click **Open Folder** and select the directory containing your SPM files.
2. Click a file in the left panel to load it.
3. Adjust the colormap, flatten order, and Z-range as needed.
4. Switch to the **Profile** tab to draw a line profile.
5. Click the profile plot to place markers A and B; the ΔD and ΔH values appear below the plot.
6. Use **Save CSV** or **Save PNG** to export the profile data.

### Instrument XYZ calibration

AFM scanners are rarely calibrated perfectly, and the residual error is specific
to the instrument: laterally it shows up as a distorted aspect ratio, and in Z as
heights that read consistently high or low. **⚙ Calibration** in the toolbar
opens a table of X/Y/Z magnification factors keyed by the `\Serial Number`
recorded in the file header (e.g. `10396jvlr`). When a file from a registered
instrument is opened, the factors are applied automatically:

- **X / Y** scale the scan extents, correcting the on-screen aspect ratio, the
  scale bar, line-profile distances, and the 3D surface.
- **Z** scales the height samples, so the Z range, profile heights, the ΔH
  readout, and exported profile CSVs all report corrected nanometres.

Because Z scales the samples *and* the Z window they are drawn through, a Z
factor never changes how the image looks — only the numbers.

**Saved and copied images keep their raw pixel grid** — resampling would put
interpolated pixels into a file meant to hold measurements. When that grid does
not carry the sample's true aspect, the app says so next to the save/copy
buttons and again after writing, naming the factor the file is missing (e.g.
"scale height ×1.0230 for the true aspect"). The burnt-in scale bar stays correct
either way, since it is measured along the image width.

Because a silently rescaled image is easy to mistake for raw data, **the frame
around the image turns red whenever a factor other than 1.0 is in effect**, and
the applied factors are shown next to the tabs.

The table is stored as a plain text file you can also edit by hand:

| Platform | Path |
|---|---|
| Windows | `%APPDATA%\KintubaAfmViewer\calibration.txt` |
| macOS | `~/Library/Application Support/KintubaAfmViewer/calibration.txt` |
| Linux | `$XDG_CONFIG_HOME/kintuba-afm-viewer/calibration.txt` (or `~/.config/…`) |

```
# Kintuba AFM Viewer — instrument XYZ calibration
# <serial number>  <x scale>  <y scale>  <z scale>
10396jvlr  1.000000  1.023000  0.987000
```

Blank lines and `#` comments are ignored, and the `z` column may be omitted (it
defaults to 1.0). A malformed line is skipped rather than blocking startup — the
dialog reports which lines were dropped. Saving from the dialog rewrites the file;
if that would lose comments or malformed lines, the old file is kept as
`calibration.txt.bak`. A missing file simply means nothing is
calibrated yet (every instrument at ×1.0).

### File name filter

The box above the file list narrows it down. Matching is done against the whole
file name (extension included) and ignores case.

| Pattern | Meaning |
|---------|---------|
| `*` | any text that does **not** cross a `_` |
| `**` | any text, `_` included |
| `{<20260808}` | numeric comparison on the digits at that position — `<` `<=` `>` `>=` `=` `!=` |
| `{>=20260101,<20260808}` | comma-separated conditions are ANDed |
| `{EtOH|MeOH}` | one of the listed alternatives |

Text containing no `*` and no `{` is a plain substring search, so typing `EtOH`
is enough for a quick lookup.

```
{<20260808}_*_*_*_EtOH10_**
```

matches `20260101_sampleA_p1_run3_EtOH10_scan.003` — a date before 2026-08-08,
three arbitrary segments, the literal `EtOH10`, then anything.

### Ring detection

The **Rings** tab finds rings with eight detection methods (crate
`crates/oignon_frit`) and lets you correct the result by hand.

1. **Pick** — runs the methods on the current file. *Lateral scale: Auto* adapts the
   methods (tuned for ~10 nm rings) to larger rings.
2. **Reject** — the *sensitivity* slider sets how many methods must agree. On the image:
   click a ring (or press Del over it) to remove it, click a red one to turn it back on,
   drag the centre to move, drag the rim to resize, Shift+drag to draw a ring,
   Shift+click to add one sized by the fit. N jumps to the next ambiguous ring, Z undoes.
3. **Finalize** — fits each ring's centre and rim shape. Rings placed by hand (cyan) are
   kept as drawn. With *Show final* on, the same edits apply to the final rings directly.
4. **Export** — diameter histogram, CSV, overlay PNG, the session (JSON), and
   **ImageJ / Fiji ROIs** (`.zip` for the ROI Manager, with the image as a TIFF
   calibrated in nm).

## License

Copyright © Yuhei Yamada 2026. All rights reserved.
