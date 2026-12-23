//! Save dialogs that propose a name derived from the measurement file.

use std::path::{Path, PathBuf};

/// Base name for files exported from `source`. Nanoscope numbers its scans in
/// the extension (`sample.003`), so a numeric extension is kept as part of the
/// name — otherwise every scan of a series would propose the same one.
pub fn export_stem(source: &Path) -> String {
    let stem = source.file_stem().unwrap_or_default().to_string_lossy();
    match source.extension().map(|e| e.to_string_lossy()) {
        Some(ext) if ext.chars().all(|c| c.is_ascii_digit()) && !ext.is_empty() => {
            format!("{stem}_{ext}")
        }
        _ => stem.into_owned(),
    }
}

/// Ask where to save an export of `source`, proposing `<stem><suffix>.<ext>` in
/// the source's folder. `kind` names the file type in the dialog. Returns
/// `None` when cancelled.
pub fn ask_save_path(
    source: Option<&Path>,
    suffix: &str,
    kind: &str,
    ext: &str,
) -> Option<PathBuf> {
    let stem = source.map_or_else(|| "afm".to_string(), export_stem);
    let mut dialog = rfd::FileDialog::new()
        .add_filter(kind, &[ext])
        .set_file_name(format!("{stem}{suffix}.{ext}"));
    if let Some(dir) = source.and_then(Path::parent) {
        dialog = dialog.set_directory(dir);
    }
    dialog.save_file().map(|p| ensure_extension(p, ext))
}

/// Not every platform's dialog adds the extension. The dialog has then only
/// asked about overwriting the name without it, so an existing file is avoided
/// by numbering rather than overwritten unasked.
fn ensure_extension(path: PathBuf, ext: &str) -> PathBuf {
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
    {
        return path;
    }
    let with = |tail: &str| {
        let mut s = path.as_os_str().to_owned();
        s.push(tail);
        PathBuf::from(s)
    };
    let mut candidate = with(&format!(".{ext}"));
    let mut n = 2;
    while candidate.exists() {
        candidate = with(&format!("_{n}.{ext}"));
        n += 1;
    }
    candidate
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_scans_get_distinct_names() {
        assert_eq!(export_stem(Path::new("/d/a_b.spm")), "a_b");
        assert_eq!(export_stem(Path::new("/d/a_b.003")), "a_b_003");
        assert_eq!(export_stem(Path::new("/d/a.0_00001.spm")), "a.0_00001");
    }

    #[test]
    fn a_missing_extension_is_added_without_clobbering() {
        let dir = std::env::temp_dir().join(format!("kintuba_export_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let typed = dir.join("scan.003");
        assert_eq!(
            ensure_extension(typed.clone(), "png"),
            dir.join("scan.003.png")
        );
        std::fs::write(dir.join("scan.003.png"), "x").unwrap();
        assert_eq!(ensure_extension(typed, "png"), dir.join("scan.003_2.png"));
        assert_eq!(
            ensure_extension(dir.join("a.PNG"), "png"),
            dir.join("a.PNG")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
