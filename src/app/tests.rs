use super::calibration_window::CALIBRATION_WINDOW_TITLE;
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
    app.install_image(image_with_extents(1000.0, 1200.0), false);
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
    app.install_image(image_with_extents(1000.0, 1000.0), false);
    assert!(app.active_calibration().is_none());
    assert_eq!(app.view.frame_stroke(black).color, egui::Color32::BLACK);
    assert!(app.calibration_summary().is_none());

    let cal = Calibration {
        x: 1.0,
        y: 1.2,
        z: 1.0,
    };
    app.install_image(calibrated(cal), false);
    assert_eq!(app.active_calibration(), Some(cal));
    let stroke = app.view.frame_stroke(black);
    assert_eq!(stroke.color, WARN_RED);
    assert!(stroke.width >= 3.0, "red frame should be thicker");
    let summary = app.calibration_summary().expect("summary while calibrated");
    assert!(summary.contains("10396jvlr"), "{summary}");

    // Exactly 1.0 on both axes is not a warning.
    app.install_image(calibrated(Calibration::UNITY), false);
    assert!(app.active_calibration().is_none());
    assert_eq!(app.view.frame_stroke(black).color, egui::Color32::BLACK);

    // A Z-only factor changes nothing about the picture's shape, but it
    // still rescales every height, so it must go red too.
    app.install_image(
        calibrated(Calibration {
            x: 1.0,
            y: 1.0,
            z: 0.9,
        }),
        false,
    );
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
    // `load_file` scales every newly opened image by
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
    app.install_image(img, false);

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
        folder: Some(Folder::with_files(
            "/data",
            (0..5)
                .map(|i| PathBuf::from(format!("20260101_sampleA_p1_run3_EtOH10_{i}.003")))
                .collect(),
        )),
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
    app.install_image(img, false);
    app.view
        .set_profile_line(egui::pos2(0.1, 0.1), egui::pos2(0.9, 0.9));
    assert!(!app.view.profile().is_empty());

    let ctx = egui::Context::default();
    for tab in Tab::ALL {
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

fn frame(ctx: &egui::Context, app: &mut AfmViewerApp, events: Vec<egui::Event>) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200.0, 800.0),
        )),
        events,
        ..Default::default()
    };
    ctx.run_ui(input, |ui| app.show_root(ui))
        .drop_without_applying_deltas();
}

#[test]
fn the_filtered_image_follows_colormap_and_z_range() {
    let ctx = egui::Context::default();
    let mut app = AfmViewerApp::default();
    app.install_image(image_with_extents(1000.0, 1000.0), false);
    app.tab = Tab::Filter;
    frame(&ctx, &mut app, vec![]);
    let first = app.filter_texture_id().expect("texture built");
    frame(&ctx, &mut app, vec![]);
    assert_eq!(app.filter_texture_id(), Some(first), "nothing changed");

    app.view.set_colormap(Colormap::Gray);
    frame(&ctx, &mut app, vec![]);
    let gray = app.filter_texture_id();
    assert_ne!(gray, Some(first));

    app.view.set_z_range(-3.0, 9.0);
    frame(&ctx, &mut app, vec![]);
    assert_ne!(app.filter_texture_id(), gray);
}

#[test]
fn reprocessing_the_same_file_keeps_the_profile_line() {
    let mut app = AfmViewerApp::default();
    app.install_image(image_with_extents(1000.0, 1000.0), false);
    app.view
        .set_profile_line(egui::pos2(0.1, 0.1), egui::pos2(0.9, 0.9));
    let mut img = image_with_extents(1000.0, 1000.0);
    img.data = vec![5.0, 6.0, 7.0, 8.0];
    app.install_image(img, true);
    assert!(app.view.profile_line().is_some());
    assert_eq!(app.view.data_range(), (5.0, 8.0));
    assert!(app.view.z_range().1 == 8.0, "Z window follows the new data");

    app.install_image(image_with_extents(1000.0, 1000.0), false);
    assert!(app.view.profile_line().is_none());
}

#[test]
fn arrow_keys_step_through_the_filtered_list() {
    let key = |key| {
        vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]
    };
    let ctx = egui::Context::default();
    let mut app = AfmViewerApp {
        folder: Some(Folder::with_files(
            "/nowhere",
            ["a1.spm", "b.spm", "a2.spm"].map(PathBuf::from).to_vec(),
        )),
        name_filter: "a".into(),
        ..Default::default()
    };
    let mut press = |k| {
        frame(&ctx, &mut app, key(k));
        frame(&ctx, &mut app, vec![]);
        app.selected.clone().map(|p| p.display().to_string())
    };
    use egui::Key::{ArrowDown, ArrowUp};
    assert_eq!(press(ArrowDown).as_deref(), Some("a1.spm"));
    assert_eq!(press(ArrowDown).as_deref(), Some("a2.spm"), "b is hidden");
    assert_eq!(press(ArrowDown).as_deref(), Some("a2.spm"), "end of list");
    assert_eq!(press(ArrowUp).as_deref(), Some("a1.spm"));
}

#[test]
fn a_failed_load_is_reported_and_leaves_nothing_exportable() {
    let ctx = egui::Context::default();
    let mut app = AfmViewerApp::default();
    app.install_image(image_with_extents(1000.0, 1000.0), false);
    app.load_file(&ctx, "/nowhere/missing.spm".into());
    assert!(!app.image_is_current(), "the old image is not the new file");

    let start = std::time::Instant::now();
    while app.load_error.is_none() && start.elapsed().as_secs() < 10 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        app.poll_loader(&ctx);
    }
    assert!(app.load_error.as_deref().unwrap().contains("missing.spm"));
    assert!(app.image.is_none() && app.view.image().is_none());
}
