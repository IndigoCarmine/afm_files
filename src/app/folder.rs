//! The working folder as a tree whose subfolders are read when first opened.

use std::path::{Path, PathBuf};

pub struct Folder {
    pub path: PathBuf,
    pub open: bool,
    pub subfolders: Vec<Folder>,
    pub files: Vec<PathBuf>,
    pub error: Option<String>,
    scanned: bool,
}

pub fn file_name_of(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub fn is_spm_file(path: &Path) -> bool {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    match ext.as_deref() {
        Some("spm") => true,
        Some(e) => !e.is_empty() && e.chars().all(|c| c.is_ascii_digit()),
        None => false,
    }
}

impl Folder {
    fn closed(path: PathBuf) -> Self {
        Self {
            path,
            open: false,
            subfolders: vec![],
            files: vec![],
            error: None,
            scanned: false,
        }
    }

    /// Read `path` and show its contents.
    pub fn open(path: PathBuf) -> Self {
        let mut f = Self::closed(path);
        f.set_open(true);
        f
    }

    fn set_open(&mut self, open: bool) {
        self.open = open;
        if open && !self.scanned {
            self.scan();
        }
    }

    /// Re-read this folder and every subfolder read so far, keeping which ones
    /// are open.
    pub fn rescan(&mut self) {
        let old = std::mem::take(&mut self.subfolders);
        self.scan();
        for mut o in old.into_iter().filter(|o| o.scanned) {
            if let Some(new) = self.subfolders.iter_mut().find(|n| n.path == o.path) {
                o.rescan();
                *new = o;
            }
        }
    }

    fn scan(&mut self) {
        self.scanned = true;
        self.files.clear();
        self.subfolders.clear();
        self.error = None;
        let entries = match std::fs::read_dir(&self.path) {
            Ok(e) => e,
            Err(e) => {
                self.error = Some(format!("Could not read the folder: {e}"));
                return;
            }
        };
        for path in entries.filter_map(|e| Some(e.ok()?.path())) {
            if path.is_dir() {
                if !file_name_of(&path).starts_with('.') {
                    self.subfolders.push(Self::closed(path));
                }
            } else if is_spm_file(&path) && path.is_file() {
                self.files.push(path);
            }
        }
        self.files.sort();
        self.subfolders.sort_by(|a, b| a.path.cmp(&b.path));
    }

    /// Open or close the subfolder at `path`. Returns the files that were read
    /// from disk by opening it.
    pub fn toggle(&mut self, path: &Path) -> Vec<PathBuf> {
        if self.path == path {
            let first = !self.scanned;
            self.set_open(!self.open);
            return if first { self.files.clone() } else { vec![] };
        }
        self.subfolders
            .iter_mut()
            .find(|f| path.starts_with(&f.path))
            .map(|f| f.toggle(path))
            .unwrap_or_default()
    }

    /// Files in the open folders, in the order they are listed: subfolders
    /// first, then the folder's own files.
    pub fn visible_files(&self) -> Vec<&Path> {
        if !self.open {
            return vec![];
        }
        let mut out: Vec<&Path> = self
            .subfolders
            .iter()
            .flat_map(|f| f.visible_files())
            .collect();
        out.extend(self.files.iter().map(PathBuf::as_path));
        out
    }

    #[cfg(test)]
    pub fn with_files(path: &str, files: Vec<PathBuf>) -> Self {
        Self {
            open: true,
            scanned: true,
            files,
            ..Self::closed(path.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(f: &Folder) -> Vec<String> {
        f.visible_files().into_iter().map(file_name_of).collect()
    }

    #[test]
    fn subfolders_open_in_place_and_survive_a_rescan() {
        let root = std::env::temp_dir().join(format!("kintuba_tree_{}", std::process::id()));
        let deep = root.join("day1").join("run2");
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::create_dir_all(root.join(".hidden")).unwrap();
        for p in [
            root.join("top.spm"),
            root.join("notes.txt"),
            root.join("trailing."),
            root.join("day1/a.001"),
            deep.join("b.spm"),
        ] {
            std::fs::write(p, "").unwrap();
        }

        let mut tree = Folder::open(root.clone());
        assert_eq!(names(&tree), ["top.spm"]);
        assert_eq!(tree.subfolders.len(), 1, "hidden folders are left out");

        assert_eq!(tree.toggle(&root.join("day1")), [root.join("day1/a.001")]);
        assert_eq!(tree.toggle(&deep), [deep.join("b.spm")]);
        assert_eq!(names(&tree), ["b.spm", "a.001", "top.spm"]);

        std::fs::write(deep.join("c.spm"), "").unwrap();
        std::fs::remove_file(root.join("top.spm")).unwrap();
        tree.rescan();
        assert_eq!(names(&tree), ["b.spm", "c.spm", "a.001"]);

        assert!(tree.toggle(&root.join("day1")).is_empty());
        assert!(names(&tree).is_empty(), "closing hides nested folders too");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn an_unreadable_folder_says_so() {
        let tree = Folder::open(std::env::temp_dir().join("kintuba_does_not_exist"));
        assert!(tree.error.is_some());
    }
}
