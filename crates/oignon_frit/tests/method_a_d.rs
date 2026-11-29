//! Methods A and D against afmdb (`methods_fused.json`: each method on the fused image alone, as rings.py
//! `_run_one`: `zs, s = preprocess(fused)`, then `detect(zs, s·sigma_ratio, nm_per_px, params)`).
mod common;

use common::*;
use oignon_frit::methods::{a, d};
use std::time::Instant;

fn front(case_dir: &std::path::Path) -> (oignon_frit::Grid, f64, f64) {
    let m = meta(case_dir);
    let npp = m["front"]["nm_per_px"].as_f64().unwrap();
    let ratio = m["front"]["sigma_ratio"].as_f64().unwrap();
    (grid(&case_dir.join("fused.npy")), npp, ratio)
}

fn check(case: &str, method: &str) {
    let Some(dir) = common::case(case) else {
        return;
    };
    let (fused, npp, ratio) = front(&dir);
    let (want, want_sigma) = method_rings(&dir, method);
    let t = Instant::now();
    let res = match method {
        "A" => {
            let p = a::Params::default();
            let (zs, s) = a::preprocess(&fused, npp, &p);
            a::detect(&zs, s * ratio, npp, &p)
        }
        "D" => {
            let p = d::Params::default();
            let (zs, s) = d::preprocess(&fused, npp, &p);
            d::detect(&zs, s * ratio, npp, &p)
        }
        _ => unreachable!(),
    };
    let secs = t.elapsed().as_secs_f64();
    let got: Vec<Xyd> = res
        .rings
        .iter()
        .map(|g| (g.x_px, g.y_px, g.d_center_nm))
        .collect();
    let ag = agreement(&got, &want, npp);
    eprintln!(
        "{method} {case}: {secs:.2} s, sigma {:.6} (ref {:.6}), {} rejected, warnings {:?}\n  {ag:?}",
        res.sigma_nm,
        want_sigma,
        res.rejected.len(),
        res.warnings
    );
    // Rings that do not coincide with an afmdb ring (to 1e-6 px). They all touch the image edge: rays leaving the
    // image sample the flat (nearest-mode) continuation of the spline, where `_sample`'s local-maximum test picks
    // rounding-noise peaks, so last-bit differences (lstsq, preprocessing) change the ridge found there.
    let inexact: Vec<_> = res
        .rings
        .iter()
        .filter(|g| {
            !want
                .iter()
                .any(|w| (w.0 - g.x_px).hypot(w.1 - g.y_px) < 1e-6)
        })
        .collect();
    let n_edge = inexact.iter().filter(|g| g.at_edge).count();
    eprintln!(
        "  {} of {} rings not identical to afmdb ({} of them at the edge)",
        inexact.len(),
        got.len(),
        n_edge
    );
    assert_eq!(
        n_edge,
        inexact.len(),
        "{method} {case}: an interior ring differs from afmdb: {inexact:?}"
    );
    assert!(
        (res.sigma_nm / want_sigma - 1.0).abs() < 0.01,
        "sigma {} vs {}",
        res.sigma_nm,
        want_sigma
    );
    assert!(
        ag.recall >= 0.9 && ag.precision >= 0.9,
        "{method} {case}: {ag:?}"
    );
    assert!(ag.center_px < 0.3, "{method} {case}: {ag:?}");
    assert!(ag.d_rel < 0.02, "{method} {case}: {ag:?}");
}

#[test]
fn method_a_sim() {
    check("sim", "A");
}

#[test]
fn method_a_real() {
    check("spre_1um_0_00000", "A");
}

#[test]
fn method_d_sim() {
    check("sim", "D");
}

#[test]
fn method_d_real() {
    check("spre_1um_0_00000", "D");
}
