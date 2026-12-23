//! The file panel: the working folder's tree, the name filter, and the ways to
//! pick a file or another folder.

use super::folder::{file_name_of, is_spm_file, Folder};
use super::AfmViewerApp;
use afm_files::name_filter::NameFilter;
use afm_files::view::WARN_RED;
use std::path::{Path, PathBuf};

const FILTER_HELP: &str = "\
Filter by file name (case-insensitive, extension included).

  *    any text not crossing '_'
  **   any text, '_' included
  {<20260808}             numeric compare: < <= > >= = !=
  {>=20260101,<20260808}  comma = AND
  {EtOH|MeOH}             one of these

Text without * or { is a plain substring search.
Example: {<20260808}_*_*_*_EtOH10_**";

/// What was clicked in the tree; applied after drawing it.
enum Action {
    Load(PathBuf),
    CopyName(String),
    Toggle(PathBuf),
    SetRoot(PathBuf),
}

fn matches(filter: &Option<NameFilter>, path: &Path) -> bool {
    filter
        .as_ref()
        .is_none_or(|f| f.matches(&file_name_of(path)))
}

impl AfmViewerApp {
    /// Make `path` the working folder.
    pub(super) fn open_folder(&mut self, path: PathBuf) {
        let folder = Folder::open(path);
        afm_files::parser::prefetch_cloud_files(folder.files.clone());
        self.folder = Some(folder);
        self.close_image();
    }

    /// Open what was dropped on the window: a folder, or a file together with
    /// the folder it is in.
    pub(super) fn open_dropped(&mut self, ctx: &egui::Context, path: PathBuf) {
        if path.is_dir() {
            self.open_folder(path);
        } else if is_spm_file(&path) {
            let parent = path.parent().map(Path::to_path_buf);
            let listed = self
                .folder
                .as_ref()
                .is_some_and(|f| f.visible_files().contains(&path.as_path()));
            if let Some(parent) = parent.filter(|_| !listed) {
                self.open_folder(parent);
            }
            self.scroll_to_selected = true;
            self.load_file(ctx, path);
        } else {
            self.set_status((format!("Not an SPM file: {}", file_name_of(&path)), true));
        }
    }

    pub(super) fn show_file_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.heading("Files");
            let Some(folder) = &mut self.folder else {
                return;
            };
            let parent = folder.path.parent().map(Path::to_path_buf);
            let up = ui
                .add_enabled(parent.is_some(), egui::Button::new("⬆"))
                .on_hover_text("Go to the parent folder");
            if ui
                .button("⟳")
                .on_hover_text("Read the folder again")
                .clicked()
            {
                folder.rescan();
            }
            if let Some(parent) = parent.filter(|_| up.clicked()) {
                self.open_folder(parent);
            }
        });
        if let Some(folder) = &self.folder {
            ui.small(folder.path.to_string_lossy());
        }
        ui.separator();
        self.show_file_list(ui, ctx);
    }

    pub(super) fn show_file_list(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(folder) = &self.folder else {
            ui.label("Open a folder, or drop a folder or an SPM file here.");
            return;
        };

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
                ui.colored_label(WARN_RED, e);
                None
            }
        };

        let listed = folder.visible_files();
        let visible: Vec<&Path> = listed
            .iter()
            .copied()
            .filter(|p| matches(&filter, p))
            .collect();
        if filter.is_some() {
            ui.small(format!("{} / {} files", visible.len(), listed.len()));
        }
        ui.add_space(2.0);

        let mut action = self.arrow_key_target(ctx, &visible).map(Action::Load);
        let by_key = action.is_some();
        let selected = match &action {
            Some(Action::Load(p)) => Some(p.clone()),
            _ => self.selected.clone(),
        };
        let mut tree = Tree {
            filter: &filter,
            selected: selected.as_deref(),
            // A file that failed to load can be clicked again to retry.
            retry: self.load_error.is_some(),
            scroll: by_key || self.scroll_to_selected,
            action: &mut action,
        };
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| tree.contents(ui, folder));
        self.scroll_to_selected = false;

        match action {
            Some(Action::Load(path)) => self.load_file(ctx, path),
            Some(Action::CopyName(name)) => {
                ctx.copy_text(name.clone());
                self.set_status((format!("Copied file name: {name}"), false));
            }
            Some(Action::Toggle(path)) => {
                if let Some(folder) = &mut self.folder {
                    afm_files::parser::prefetch_cloud_files(folder.toggle(&path));
                }
            }
            Some(Action::SetRoot(path)) => self.open_folder(path),
            None => {}
        }
    }

    /// The file ↑/↓ moves to, unless a widget is using the keyboard.
    fn arrow_key_target(&self, ctx: &egui::Context, visible: &[&Path]) -> Option<PathBuf> {
        if ctx.memory(|m| m.focused().is_some()) {
            return None;
        }
        let (up, down) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::ArrowUp),
                i.key_pressed(egui::Key::ArrowDown),
            )
        });
        if up == down {
            return None;
        }
        let at = visible
            .iter()
            .position(|p| self.selected.as_deref() == Some(*p));
        let next = match at {
            None => 0,
            Some(i) if down => i + 1,
            Some(i) => i.checked_sub(1)?,
        };
        visible.get(next).map(|p| p.to_path_buf())
    }
}

struct Tree<'a> {
    filter: &'a Option<NameFilter>,
    selected: Option<&'a Path>,
    retry: bool,
    scroll: bool,
    action: &'a mut Option<Action>,
}

impl Tree<'_> {
    fn contents(&mut self, ui: &mut egui::Ui, folder: &Folder) {
        if let Some(e) = &folder.error {
            ui.colored_label(WARN_RED, e);
            return;
        }
        for sub in &folder.subfolders {
            let arrow = if sub.open { "⏷" } else { "⏵" };
            let resp = ui
                .selectable_label(false, format!("{arrow} 📁 {}", file_name_of(&sub.path)))
                .on_hover_text("Click to open or close. Right-click for more.");
            if resp.clicked() {
                *self.action = Some(Action::Toggle(sub.path.clone()));
            }
            resp.context_menu(|ui| {
                if ui.button("Use as working folder").clicked() {
                    *self.action = Some(Action::SetRoot(sub.path.clone()));
                    ui.close();
                }
            });
            if sub.open {
                ui.indent(&sub.path, |ui| self.contents(ui, sub));
            }
        }

        let mut shown = 0;
        for path in folder.files.iter().filter(|p| matches(self.filter, p)) {
            shown += 1;
            let selected = self.selected == Some(path.as_path());
            let resp = ui
                .selectable_label(selected, file_name_of(path))
                .on_hover_text("Double-click to copy the file name");
            if selected && self.scroll {
                resp.scroll_to_me(None);
            }
            if resp.double_clicked() {
                *self.action = Some(Action::CopyName(file_name_of(path)));
            } else if resp.clicked() && (!selected || self.retry) {
                *self.action = Some(Action::Load(path.clone()));
            }
        }
        if shown == 0 {
            if !folder.files.is_empty() {
                ui.weak("No files match the filter.");
            } else if folder.subfolders.is_empty() {
                ui.weak("No SPM files found.");
            } else if !folder.subfolders.iter().any(|f| f.open) {
                ui.weak("No SPM files here — open a subfolder.");
            }
        }
    }
}
