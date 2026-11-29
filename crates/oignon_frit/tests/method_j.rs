//! Method J against afmdb's j.py.

mod common;

use common::{agreement, case, dir, grid, meta, method_rings, npy};
use oignon_frit::methods::j;
use std::time::Instant;

/// The embedded trees reproduce `TreeModel.predict_proba` on feature rows taken from the sim scene
/// (`tests/fixtures_prims/j_*`; a few pixel rows have NaN entries, the ring rows include failed fits).
#[test]
fn tree_model_matches_python() {
    let m = j::model();
    assert_eq!(m.pixel.n_trees(), 200);
    assert_eq!(m.ring.n_trees(), 150);
    for (name, tm) in [("pix", &m.pixel), ("ring", &m.ring)] {
        let (s, x) = npy(&dir("fixtures_prims").join(format!("j_{name}_X.npy")));
        let (_, want) = npy(&dir("fixtures_prims").join(format!("j_{name}_p.npy")));
        assert_eq!(s[1], tm.names.len());
        for (i, w) in want.iter().enumerate() {
            let row: Vec<f32> = x[i * s[1]..(i + 1) * s[1]]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let got = tm.predict_proba(&row);
            assert!((got - w).abs() < 1e-12, "{name} row {i}: {got} vs {w}");
        }
    }
}

fn run_case(name: &str) {
    let Some(d) = case(name) else { return };
    let mt = meta(&d);
    let f = mt["front"]["nm_per_px"].as_f64().unwrap();
    let ratio = mt["front"]["sigma_ratio"].as_f64().unwrap();
    let fused = grid(&d.join("fused.npy"));
    let p = j::Params::default();
    let t = Instant::now();
    let (zs, s) = j::preprocess(&fused, f, &p);
    let res = j::detect(&zs, s * ratio, f, &p);
    let secs = t.elapsed().as_secs_f64();
    let got: Vec<_> = res
        .rings
        .iter()
        .map(|g| (g.x_px, g.y_px, g.d_center_nm))
        .collect();
    let (want, sigma_ref) = method_rings(&d, "J");
    let a = agreement(&got, &want, f);
    eprintln!(
        "J {name} ({}x{}): {secs:.2} s, sigma {} (ref {sigma_ref}), {a:?}",
        fused.w, fused.h, res.sigma_nm
    );
    for (g, det) in got.iter().zip(&res.rings) {
        if !want.iter().any(|w| (g.0 - w.0).hypot(g.1 - w.1) < 1e-6) {
            eprintln!("  only in Rust: {det:?}");
        }
    }
    for w in &want {
        if !got.iter().any(|g| (g.0 - w.0).hypot(g.1 - w.1) < 1e-6) {
            eprintln!("  only in Python: {w:?}");
        }
    }
    assert!((res.sigma_nm / sigma_ref - 1.0).abs() < 1e-6);
    assert!(a.recall >= 0.9 && a.precision >= 0.9, "{a:?}");
    assert!(a.center_px < 0.3, "{a:?}");
    assert!(a.d_rel < 0.02, "{a:?}");
}

#[test]
fn sim_matches_python() {
    run_case("sim");
}

#[test]
fn spre_1um_matches_python() {
    run_case("spre_1um_0_00000");
}
