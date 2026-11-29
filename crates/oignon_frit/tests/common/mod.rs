#![allow(dead_code)]
//! Helpers to read the reference data written by `tools/make_fixtures.py`.

use oignon_frit::Grid;
use std::path::{Path, PathBuf};

pub fn dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(sub)
}

/// Read a float64 .npy as (shape, data).
pub fn npy(path: &Path) -> (Vec<usize>, Vec<f64>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let arr = npyz::NpyFile::new(&bytes[..]).unwrap();
    let shape: Vec<usize> = arr.shape().iter().map(|&s| s as usize).collect();
    let data: Vec<f64> = arr.into_vec().unwrap();
    (shape, data)
}

pub fn grid(path: &Path) -> Grid {
    let (s, d) = npy(path);
    assert_eq!(s.len(), 2, "{}: not 2-D", path.display());
    Grid::from_vec(s[1], s[0], d)
}

pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

pub fn assert_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    let scale = want.iter().map(|v| v.abs()).fold(1e-12, f64::max);
    let d = max_abs_diff(got, want);
    assert!(
        d <= tol * scale,
        "{name}: max |diff| = {d:e} (scale {scale:e}, tol {tol:e})"
    );
}

/// A ring as (x_px, y_px, d_center_nm).
pub type Xyd = (f64, f64, f64);

/// Fixture directory of a case ("sim", or a .spm stem); `None` (and a note on stderr) when it was not generated.
/// The git-ignored fixtures live in the main checkout; set `OIGNON_FIXTURES` to use them from a worktree.
pub fn case(name: &str) -> Option<PathBuf> {
    let base = std::env::var_os("OIGNON_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir("fixtures"));
    let d = base.join(name);
    if d.join("meta.json").exists() {
        Some(d)
    } else {
        eprintln!(
            "skipping: fixture {} missing (run tools/make_fixtures.py)",
            d.display()
        );
        None
    }
}

pub fn json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Rings of one method from `methods_fused.json` (each method on the fused image, no dual-input union).
pub fn method_rings(case_dir: &Path, method: &str) -> (Vec<Xyd>, f64) {
    let v = json(&case_dir.join("methods_fused.json"));
    let m = &v[method];
    let rings = m["rings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| {
            (
                g["x_px"].as_f64().unwrap(),
                g["y_px"].as_f64().unwrap(),
                g["d_center_nm"].as_f64().unwrap(),
            )
        })
        .collect();
    (rings, m["sigma_nm"].as_f64().unwrap())
}

pub fn meta(case_dir: &Path) -> serde_json::Value {
    json(&case_dir.join("meta.json"))
}

/// Agreement between two ring lists: greedy one-to-one matching by centre distance
/// (< 0.5·r, diameter ratio within 0.7..1.4).
#[derive(Debug)]
pub struct Agreement {
    pub n_got: usize,
    pub n_want: usize,
    pub matched: usize,
    /// matched / n_want
    pub recall: f64,
    /// matched / n_got
    pub precision: f64,
    /// median centre distance of the matches (px)
    pub center_px: f64,
    /// median |d_got / d_want − 1| of the matches
    pub d_rel: f64,
}

pub fn agreement(got: &[Xyd], want: &[Xyd], nm_per_px: f64) -> Agreement {
    let mut pairs = vec![];
    for (i, g) in got.iter().enumerate() {
        for (j, w) in want.iter().enumerate() {
            let r = 0.5 * w.2.max(g.2) / 2.0 / nm_per_px;
            let d = (g.0 - w.0).hypot(g.1 - w.1);
            let ratio = g.2 / w.2;
            if d < r && (0.7..=1.4).contains(&ratio) {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut ug = vec![false; got.len()];
    let mut uw = vec![false; want.len()];
    let mut dists = vec![];
    let mut drel = vec![];
    for (d, i, j) in pairs {
        if ug[i] || uw[j] {
            continue;
        }
        ug[i] = true;
        uw[j] = true;
        dists.push(d);
        drel.push((got[i].2 / want[j].2 - 1.0).abs());
    }
    let m = dists.len();
    Agreement {
        n_got: got.len(),
        n_want: want.len(),
        matched: m,
        recall: m as f64 / want.len().max(1) as f64,
        precision: m as f64 / got.len().max(1) as f64,
        center_px: oignon_frit::stats::median(&dists),
        d_rel: oignon_frit::stats::median(&drel),
    }
}
