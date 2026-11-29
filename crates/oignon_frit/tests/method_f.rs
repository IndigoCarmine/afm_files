//! Method F (f.py `detect_rings_prepared` on the front end) against afmdb (`methods_fused.json["F"]`).
//!
//! Needs the reference data of `tools/make_fixtures.py` (set `OIGNON_FIXTURES` from a worktree).

mod common;

use common::*;
use oignon_frit::front::{self, Channel, Front, FrontParams};
use oignon_frit::methods::f;
use std::path::Path;
use std::time::Instant;

fn run_front(case_dir: &Path) -> Front {
    let m = meta(case_dir);
    let labels: Vec<String> = m["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let chans: Vec<Channel> = labels
        .iter()
        .enumerate()
        .map(|(k, l)| Channel {
            label: l.clone(),
            image: grid(&case_dir.join(format!("ch{k}.npy"))),
        })
        .collect();
    let nm = m["nm_per_px"].as_array().unwrap();
    let nm = (nm[0].as_f64().unwrap(), nm[1].as_f64().unwrap());
    front::prepare(&chans, nm, &FrontParams::default()).unwrap()
}

fn same(g: &Xyd, w: &Xyd) -> bool {
    (g.0 - w.0).hypot(g.1 - w.1) < 1e-6 && (g.2 / w.2 - 1.0).abs() < 1e-9
}

/// Runs F and returns the failed targets (empty = all met).
fn run_f(name: &str, what: &str, fr: &Front, dir: &Path, min_rp: f64) -> Vec<String> {
    let t = Instant::now();
    let full = f::detect_prepared_full(fr, &f::Params::default());
    let secs = t.elapsed().as_secs_f64();
    let r = full.to_method_result();
    let py_secs = meta(dir)["seconds"]["F"].as_f64().unwrap_or(f64::NAN);
    eprintln!(
        "[{name}] F ({what}): {secs:.3} s (Python {py_secs:.3} s), {} candidates, {} rings, {} rejected, tip radius {:?} nm, \
         warnings {:?}",
        full.n_candidates,
        r.rings.len(),
        r.rejected.len(),
        full.deconv.as_ref().and_then(|d| d.tip_radius_nm),
        r.warnings
    );
    let got: Vec<Xyd> = r
        .rings
        .iter()
        .map(|g| (g.x_px, g.y_px, g.d_center_nm))
        .collect();
    let (want, want_sigma) = method_rings(dir, "F");
    let nm = fr.nm_per_px;
    let a = agreement(&got, &want, nm);
    let n_same = got
        .iter()
        .filter(|g| want.iter().any(|w| same(g, w)))
        .count();
    // rings that differ: how many touch the image edge (outer circle beyond the field of view)
    let v = json(&dir.join("methods_fused.json"));
    let wj = v["F"]["rings"].as_array().unwrap();
    let ours_diff: Vec<_> = r
        .rings
        .iter()
        .filter(|g| {
            !want
                .iter()
                .any(|w| same(&(g.x_px, g.y_px, g.d_center_nm), w))
        })
        .collect();
    let ref_diff: Vec<_> = wj
        .iter()
        .filter(|w| {
            let x = (
                w["x_px"].as_f64().unwrap(),
                w["y_px"].as_f64().unwrap(),
                w["d_center_nm"].as_f64().unwrap(),
            );
            !got.iter().any(|g| same(g, &x))
        })
        .collect();
    // differing rings with no counterpart within 1 px (the others differ by round-off propagated through the fit)
    let near = |a: &Xyd, b: &Xyd| (a.0 - b.0).hypot(a.1 - b.1) < 1.0;
    let lone_ours: Vec<_> = ours_diff
        .iter()
        .filter(|g| {
            !want
                .iter()
                .any(|w| near(&(g.x_px, g.y_px, g.d_center_nm), w))
        })
        .collect();
    let lone_ref: Vec<_> = ref_diff
        .iter()
        .filter(|w| {
            let x = (
                w["x_px"].as_f64().unwrap(),
                w["y_px"].as_f64().unwrap(),
                w["d_center_nm"].as_f64().unwrap(),
            );
            !got.iter().any(|g| near(g, &x))
        })
        .collect();
    eprintln!(
        "[{name}] F ({what}): sigma {:.6e} (ref {want_sigma:.6e}) {a:?}; rejected {} (ref {}); identical {n_same}; \
         differing: ours {}, ref {}; without a counterpart within 1 px: ours {} ({} at edge), ref {} ({} at edge)",
        r.sigma_nm,
        r.rejected.len(),
        v["F"]["n_rejected"],
        ours_diff.len(),
        ref_diff.len(),
        lone_ours.len(),
        lone_ours.iter().filter(|g| g.at_edge).count(),
        lone_ref.len(),
        lone_ref.iter().filter(|w| w["at_edge"].as_bool().unwrap_or(false)).count(),
    );
    if std::env::var_os("OIGNON_DEBUG").is_some() {
        // rings without a counterpart within 1 px, with what the other side did there
        for g in &ours_diff {
            let x = (g.x_px, g.y_px, g.d_center_nm);
            if !want.iter().any(|w| near(&x, w)) {
                eprintln!(
                    "    only ours: ({:.4}, {:.4}, {:.4}) edge {}",
                    g.x_px, g.y_px, g.d_center_nm, g.at_edge
                );
            }
        }
        for w in &ref_diff {
            let x = (
                w["x_px"].as_f64().unwrap(),
                w["y_px"].as_f64().unwrap(),
                w["d_center_nm"].as_f64().unwrap(),
            );
            if !got.iter().any(|g| near(g, &x)) {
                eprintln!(
                    "    only ref:  ({:.4}, {:.4}, {:.4}) edge {}",
                    x.0, x.1, x.2, w["at_edge"]
                );
                for rj in full
                    .rejected
                    .iter()
                    .filter(|rj| (rj.x_px - x.0).hypot(rj.y_px - x.1) < 3.0)
                {
                    eprintln!(
                        "        ours rejected at ({:.2}, {:.2}): {}",
                        rj.x_px, rj.y_px, rj.reason
                    );
                }
            }
        }
    }
    // F's own fields and the H evidence on the identical rings
    let fv = |w: &serde_json::Value, k: &str| w[k].as_f64();
    let (mut n, mut worst) = (0, 0.0f64);
    let mut n_relaxed_diff = 0;
    for g in &full.rings {
        let b = &g.base;
        let Some(w) = wj.iter().find(|w| {
            (fv(w, "x_px").unwrap() - b.x_px).hypot(fv(w, "y_px").unwrap() - b.y_px) < 1e-6
                && (fv(w, "d_center_nm").unwrap() - b.d_center_nm).abs() < 1e-9
        }) else {
            continue;
        };
        n += 1;
        for (k, mine) in [
            ("symmetry", g.symmetry),
            ("tophat_nm", g.tophat_nm),
            ("frst", g.frst),
            ("d_outer_raw_nm", g.d_outer_raw_nm),
            ("d_outer_nm", b.d_outer_nm),
            ("score", Some(b.score)),
            ("grad_ncc", b.grad_ncc),
            ("contrast_trace_nm", b.contrast_trace_nm),
            ("contrast_retrace_nm", b.contrast_retrace_nm),
        ] {
            match (fv(w, k), mine) {
                (Some(a), Some(m)) => {
                    let d = (a - m).abs() / a.abs().max(1.0);
                    if d > 1e-9 {
                        eprintln!("    ({:.3}, {:.3}) {k}: {m} vs ref {a}", b.x_px, b.y_px);
                    }
                    worst = worst.max(d);
                }
                (None, None) => {}
                (a, m) => panic!("{k}: {m:?} vs ref {a:?}"),
            }
        }
        if w["relaxed"].as_bool() != Some(g.relaxed) {
            n_relaxed_diff += 1;
        }
    }
    eprintln!("[{name}] F ({what}) fields on {n} identical rings: worst relative |Δ| {worst:.1e}, relaxed differs {n_relaxed_diff}");
    let mut fail = vec![];
    if (r.sigma_nm / want_sigma - 1.0).abs() >= 0.01 {
        fail.push(format!("{what}: sigma"));
    }
    if a.recall < min_rp || a.precision < min_rp {
        fail.push(format!("{what}: recall/precision {a:?}"));
    }
    if a.center_px >= 0.3 || a.d_rel >= 0.02 {
        fail.push(format!("{what}: centre/diameter {a:?}"));
    }
    if worst >= 1e-9 || n_relaxed_diff != 0 {
        fail.push(format!("{what}: F fields differ on identical rings"));
    }
    fail
}

/// `min_rp`: lower bound of recall and precision against the reference.
fn check_f(name: &str, min_rp: f64) {
    let Some(dir) = case(name) else { return };
    let fr = run_front(&dir);
    let mut fail = run_f(name, "own front end", &fr, &dir, min_rp);
    // the same on the reference zs / gx / per-direction images
    let mut rf = fr.clone();
    rf.zs = grid(&dir.join("zs.npy"));
    rf.gx = grid(&dir.join("gx.npy"));
    rf.sigma = meta(&dir)["front"]["sigma"].as_f64().unwrap();
    for (d, g) in rf.per_dir.iter_mut() {
        *g = grid(&dir.join(format!("per_dir_{}.npy", d.name())));
    }
    fail.extend(run_f(name, "reference front end", &rf, &dir, min_rp));
    assert!(fail.is_empty(), "{fail:#?}");
}

#[test]
fn f_sim() {
    check_f("sim", 0.95);
}

/// On this scan F's result is not stable under round-off: the shoulder rule (`shoulders`) picks the first local
/// minimum of the slope along a ray, and on the axis-aligned rays the bilinear profile is exactly linear within a
/// pixel, so the slope has exact ties that a 1-ulp change of the centre breaks either way. afmdb itself, run on
/// `zs·(1 + 1e-15·N(0, 1))`, loses 20 and gains 24 of its 369 rings; this port differs from afmdb by about as
/// much (recall ≈ 0.96, precision ≈ 0.93–0.95). With `shoulders: false` both agree on 429 of 430 rings.
#[test]
fn f_spm() {
    check_f("spre_1um_0_00000", 0.9);
}
