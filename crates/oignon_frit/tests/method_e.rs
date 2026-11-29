//! Method E against afmdb (`methods_fused.json["E"]`, produced as rings.py `_run_one` does).

mod common;

use common::*;
use oignon_frit::methods::e;
use std::time::Instant;

fn run_case(name: &str) {
    let Some(dir) = case(name) else { return };
    let fused = grid(&dir.join("fused.npy"));
    let m = meta(&dir);
    let nm_per_px = m["front"]["nm_per_px"].as_f64().unwrap();
    let sigma_ratio = m["front"]["sigma_ratio"].as_f64().unwrap();
    let (want, sigma_ref) = method_rings(&dir, "E");

    let t = Instant::now();
    let p = e::Params::default();
    let (zs, s) = e::preprocess(&fused, nm_per_px, &p);
    let (res, contours) = e::detect_with_contours(&zs, s * sigma_ratio, nm_per_px, &p);
    let dt = t.elapsed();

    assert_eq!(res.rings.len(), contours.len());
    let got: Vec<Xyd> = res
        .rings
        .iter()
        .map(|g| (g.x_px, g.y_px, g.d_center_nm))
        .collect();
    let a = agreement(&got, &want, nm_per_px);
    println!(
        "{name}: {}x{} in {:.2?}; sigma {:.6} vs {:.6}; rejected {}; {a:?}",
        fused.w,
        fused.h,
        dt,
        res.sigma_nm,
        sigma_ref,
        res.rejected.len()
    );
    assert!(
        (res.sigma_nm / sigma_ref - 1.0).abs() < 0.01,
        "sigma {} vs {}",
        res.sigma_nm,
        sigma_ref
    );
    assert!(a.recall >= 0.9, "recall {a:?}");
    assert!(a.precision >= 0.9, "precision {a:?}");
    assert!(a.center_px < 0.3, "centre {a:?}");
    assert!(a.d_rel < 0.02, "diameter {a:?}");
}

#[test]
fn e_sim() {
    run_case("sim");
}

#[test]
fn e_spre_1um() {
    run_case("spre_1um_0_00000");
}

/// Lists the rings that differ from the reference (diagnostics: `cargo test --test method_e -- --ignored`).
#[test]
#[ignore]
fn e_diff() {
    for name in ["sim", "spre_1um_0_00000"] {
        let Some(dir) = case(name) else { continue };
        let fused = grid(&dir.join("fused.npy"));
        let m = meta(&dir);
        let nm = m["front"]["nm_per_px"].as_f64().unwrap();
        let sr = m["front"]["sigma_ratio"].as_f64().unwrap();
        let (want, _) = method_rings(&dir, "E");
        let p = e::Params::default();
        let (zs, s) = e::preprocess(&fused, nm, &p);
        let res = e::detect(&zs, s * sr, nm, &p);
        for g in &res.rings {
            if !want
                .iter()
                .any(|w| (w.0 - g.x_px).hypot(w.1 - g.y_px) < 1e-3)
            {
                println!("{name} extra: {g:?}");
            }
        }
        for w in &want {
            if !res
                .rings
                .iter()
                .any(|g| (w.0 - g.x_px).hypot(w.1 - g.y_px) < 1e-3)
            {
                println!("{name} missing: {w:?}");
                for r in &res.rejected {
                    if (r.x_px - w.0).hypot(r.y_px - w.1) < 3.0 {
                        println!(
                            "   rejected near ({:.3}, {:.3}): {}",
                            r.x_px, r.y_px, r.reason
                        );
                    }
                }
            }
        }
    }
}
