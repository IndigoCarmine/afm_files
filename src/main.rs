#![windows_subsystem = "windows"]
// The viewer's reusable parts (parser, colormaps, the image widget, the 3D
// renderer) live in the `afm_files` library; only the app shell is here.
mod app;
mod imagej;
mod loader;
mod rings_tab;
mod settings;

/// Add a CJK face to the font stack. The UI itself is English, but file names
/// and paths are not: without this, a Japanese name in the file list renders as
/// a row of tofu.
fn setup_fonts(ctx: &egui::Context) {
    // Which of these exist depends on the OS version; the first one is used.
    #[cfg(target_os = "windows")]
    let candidates = [
        r"C:\Windows\Fonts\NotoSansJP-VF.ttf",
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
    ];
    #[cfg(target_os = "macos")]
    let candidates = [
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ];
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ];

    if let Some(bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "JapaneseFont".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .get_mut(&egui::FontFamily::Proportional)
            .unwrap()
            .insert(1, "JapaneseFont".to_owned());
        fonts
            .families
            .get_mut(&egui::FontFamily::Monospace)
            .unwrap()
            .push("JapaneseFont".to_owned());
        ctx.set_fonts(fonts);
    }
}

fn app_icon() -> egui::IconData {
    let bytes = include_bytes!("../assets/AppIcon.iconset/icon_256x256.png");
    let image = image::load_from_memory(bytes).expect("valid icon PNG");
    let image = image.into_rgba8();
    let (w, h) = image.dimensions();
    egui::IconData {
        rgba: image.into_raw(),
        width: w,
        height: h,
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        // The 3D surface tab needs a depth buffer for the glow renderer.
        depth_buffer: 24,
        viewport: egui::ViewportBuilder::default()
            .with_title("Kintuba AFM Viewer")
            .with_inner_size([1200.0, 800.0])
            .with_icon(std::sync::Arc::new(app_icon())),
        ..Default::default()
    };
    eframe::run_native(
        "Kintuba AFM Viewer",
        options,
        Box::new(|cc| {
            setup_fonts(&cc.egui_ctx);
            Ok(Box::new(app::AfmViewerApp::new(cc)))
        }),
    )
}
