//! What the viewer remembers between sessions: the working folder and the
//! display/processing settings, as `key = value` lines next to the
//! calibration table. Anything unreadable falls back to the default.

use crate::loader::Processing;
use afm_files::calibration::{config_dir, write_atomically};
use afm_files::Colormap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub folder: Option<PathBuf>,
    pub colormap: Colormap,
    pub processing: Processing,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            folder: None,
            colormap: Colormap::AfmHot,
            processing: Processing::default(),
        }
    }
}

impl Settings {
    pub fn path() -> PathBuf {
        config_dir().join("settings.txt")
    }

    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .map(|text| Self::parse(&text))
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        write_atomically(path, &self.render())
    }

    fn parse(text: &str) -> Self {
        let mut s = Self::default();
        let p = &mut s.processing;
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let value = value.trim();
            match key.trim() {
                "folder" if !value.is_empty() => s.folder = Some(value.into()),
                "colormap" => {
                    if let Some(&c) = Colormap::ALL.iter().find(|c| c.name() == value) {
                        s.colormap = c;
                    }
                }
                "flatten" if value == "none" => p.flatten_order = None,
                "flatten" => {
                    if let Some(o) = value.parse().ok().filter(|o| *o <= 3) {
                        p.flatten_order = Some(o);
                    }
                }
                "smooth" => {
                    if let Some(v) = value.parse().ok().filter(|v| (0.0..=10.0).contains(v)) {
                        p.smooth_sigma = v;
                    }
                }
                "rolling_ball" => p.rolling_ball = value == "true",
                "rolling_ball_radius" => {
                    if let Some(r) = value.parse().ok().filter(|r| (1..=300).contains(r)) {
                        p.rolling_ball_radius = r;
                    }
                }
                _ => {}
            }
        }
        s
    }

    fn render(&self) -> String {
        let p = &self.processing;
        // A folder whose name does not survive the text format is not kept.
        let folder = self
            .folder
            .as_deref()
            .and_then(Path::to_str)
            .filter(|f| !f.contains(['\n', '\r']) && f.trim() == *f)
            .unwrap_or("");
        let flatten = p
            .flatten_order
            .map_or_else(|| "none".to_string(), |o| o.to_string());
        format!(
            "folder = {folder}\ncolormap = {}\nflatten = {flatten}\nsmooth = {}\n\
             rolling_ball = {}\nrolling_ball_radius = {}\n",
            self.colormap.name(),
            p.smooth_sigma,
            p.rolling_ball,
            p.rolling_ball_radius,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let s = Settings {
            folder: Some("/データ/a = b".into()),
            colormap: Colormap::Viridis,
            processing: Processing {
                flatten_order: None,
                smooth_sigma: 1.3,
                rolling_ball: true,
                rolling_ball_radius: 77,
            },
        };
        assert_eq!(Settings::parse(&s.render()), s);
        assert_eq!(
            Settings::parse(&Settings::default().render()),
            Settings::default()
        );
    }

    #[test]
    fn damaged_lines_fall_back_to_the_defaults() {
        let s = Settings::parse(
            "garbage\ncolormap = Pink\nflatten = 9\nsmooth = NaN\nrolling_ball_radius = 0\nfolder =\n",
        );
        assert_eq!(s, Settings::default());
    }
}
