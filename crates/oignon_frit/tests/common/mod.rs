#![allow(dead_code)]
//! Helpers to read the reference data written by `tools/make_fixtures.py`.

use oignon_frit::Grid;
use std::path::{Path, PathBuf};

pub fn dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(sub)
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
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

pub fn assert_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    let scale = want.iter().map(|v| v.abs()).fold(1e-12, f64::max);
    let d = max_abs_diff(got, want);
    assert!(d <= tol * scale, "{name}: max |diff| = {d:e} (scale {scale:e}, tol {tol:e})");
}
