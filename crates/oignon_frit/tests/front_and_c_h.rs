//! Front end (h.py `prepare_channels` + rings.py `front_end`), method C and method H against afmdb.
//!
//! Needs the reference data of `tools/make_fixtures.py` (set `OIGNON_FIXTURES` from a worktree).

mod common;

use common::*;
use oignon_frit::front::{self, Channel, Front, FrontParams};
use oignon_frit::methods::{c, h};
use oignon_frit::Grid;
use std::path::Path;
use std::time::Instant;

fn channels(case_dir: &Path) -> (Vec<Channel>, (f64, f64)) {
    let m = meta(case_dir);
    let labels: Vec<String> = m["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let chans = labels
        .iter()
        .enumerate()
        .map(|(k, l)| Channel {
            label: l.clone(),
            image: grid(&case_dir.join(format!("ch{k}.npy"))),
        })
        .collect();
    let nm = m["nm_per_px"].as_array().unwrap();
    (chans, (nm[0].as_f64().unwrap(), nm[1].as_f64().unwrap()))
}

fn run_front(case_dir: &Path) -> Front {
    let (chans, nm) = channels(case_dir);
    let t = Instant::now();
    let fr = front::prepare(&chans, nm, &FrontParams::default()).unwrap();
    eprintln!(
        "[{}] front end: {:.3} s",
        case_dir.display(),
        t.elapsed().as_secs_f64()
    );
    fr
}

/// max |a − b| / (max b − min b)
fn rel_diff(name: &str, got: &Grid, want: &Grid) -> f64 {
    assert_eq!((got.w, got.h), (want.w, want.h), "{name}: shape");
    let range = want.max() - want.min();
    let d = max_abs_diff(&got.data, &want.data) / range.max(1e-300);
    eprintln!("  {name:16} max|diff|/range = {d:.3e}");
    d
}

fn check_front(name: &str) {
    let Some(dir) = case(name) else { return };
    let fr = run_front(&dir);
    let m = meta(&dir);
    let mf = &m["front"];
    eprintln!("[{name}] warnings {:?}", fr.warnings);
    let mut worst: f64 = 0.0;
    for (key, g) in [
        ("fused", &fr.fused),
        ("zs", &fr.zs),
        ("gx", &fr.gx),
        ("gx_h", &fr.gx_h),
    ] {
        worst = worst.max(rel_diff(key, g, &grid(&dir.join(format!("{key}.npy")))));
    }
    for (d, g) in &fr.aligned {
        let p = dir.join(format!("aligned_{}.npy", d.name()));
        worst = worst.max(rel_diff(&format!("aligned_{}", d.name()), g, &grid(&p)));
    }
    for (d, g) in &fr.per_dir {
        let p = dir.join(format!("per_dir_{}.npy", d.name()));
        worst = worst.max(rel_diff(&format!("per_dir_{}", d.name()), g, &grid(&p)));
    }
    if let Some(hd) = &fr.half_diff {
        worst = worst.max(rel_diff("half_diff", hd, &grid(&dir.join("half_diff.npy"))));
    }
    if let Some(xs) = &fr.xshift {
        let want = grid(&dir.join("xshift.npy"));
        let d = max_abs_diff(&xs.data, &want.data);
        eprintln!("  xshift           max|diff| = {d:.3e} px");
        assert!(d < 1e-6, "xshift differs by {d} px");
    }
    let want_mask = grid(&dir.join("scar_mask.npy"));
    let n_diff = fr
        .mask
        .data
        .iter()
        .zip(&want_mask.data)
        .filter(|(a, b)| **a != (**b > 0.5))
        .count();
    eprintln!(
        "  scar mask: {} px (reference {}), {} differ",
        fr.mask.count(),
        want_mask.data.iter().filter(|v| **v > 0.5).count(),
        n_diff
    );
    assert_eq!(n_diff, 0, "scar mask differs");

    let sigma = mf["sigma"].as_f64().unwrap();
    let ratio = mf["sigma_ratio"].as_f64().unwrap();
    eprintln!(
        "  sigma {:.6e} (ref {:.6e}), sigma_ratio {:.6} (ref {:.6}), s_px {} (ref {})",
        fr.sigma, sigma, fr.sigma_ratio, ratio, fr.s_px, mf["s_px"]
    );
    eprintln!("  info {:?}", fr.info);
    eprintln!("  ref info {}", mf["info"]);
    assert!(
        (fr.sigma / sigma - 1.0).abs() < 0.01,
        "sigma {} vs {}",
        fr.sigma,
        sigma
    );
    assert!(
        (fr.sigma_ratio / ratio - 1.0).abs() < 0.01,
        "sigma_ratio {} vs {}",
        fr.sigma_ratio,
        ratio
    );
    assert!((fr.nm_per_px - mf["nm_per_px"].as_f64().unwrap()).abs() < 1e-12);
    let dirs: Vec<&str> = fr.dirs.iter().map(|d| d.name()).collect();
    let mut want_dirs: Vec<&str> = mf["dirs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    want_dirs.sort_by_key(|s| if *s == "trace" { 0 } else { 1 });
    assert_eq!(dirs, want_dirs);
    let errs: Vec<&str> = fr.errors_aligned.iter().map(|(d, _)| d.name()).collect();
    let want_errs: Vec<&str> = mf["errors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(errs, want_errs);
    assert!(
        worst <= 1e-6,
        "front end differs: worst relative diff {worst:e}"
    );
}

fn xyd(rings: &[oignon_frit::Detection]) -> Vec<Xyd> {
    rings
        .iter()
        .map(|g| (g.x_px, g.y_px, g.d_center_nm))
        .collect()
}

/// Rings of `got` that coincide with a reference ring (centre within 1e-6 px, diameter within 1e-9 relative).
fn n_identical(got: &[Xyd], want: &[Xyd]) -> usize {
    got.iter()
        .filter(|g| {
            want.iter()
                .any(|w| (g.0 - w.0).hypot(g.1 - w.1) < 1e-6 && (g.2 / w.2 - 1.0).abs() < 1e-9)
        })
        .count()
}

fn check_agreement(name: &str, method: &str, got: &[Xyd], sigma: f64, dir: &Path, nm: f64) {
    let (want, want_sigma) = method_rings(dir, method);
    let a = agreement(got, &want, nm);
    eprintln!(
        "[{name}] {method}: sigma {sigma:.6e} (ref {want_sigma:.6e}) {a:?}; identical to the reference: {}",
        n_identical(got, &want)
    );
    if std::env::var_os("OIGNON_DEBUG").is_some() {
        let same = |g: &Xyd, w: &Xyd| {
            (g.0 - w.0).hypot(g.1 - w.1) < 1e-6 && (g.2 / w.2 - 1.0).abs() < 1e-9
        };
        for g in got.iter().filter(|g| !want.iter().any(|w| same(g, w))) {
            eprintln!("    only ours: {g:?}");
        }
        for w in want.iter().filter(|w| !got.iter().any(|g| same(g, w))) {
            eprintln!("    only ref:  {w:?}");
        }
    }
    assert!((sigma / want_sigma - 1.0).abs() < 0.01, "{method} sigma");
    assert!(
        a.recall >= 0.9 && a.precision >= 0.9,
        "{method} recall/precision {a:?}"
    );
    assert!(a.center_px < 0.3, "{method} centre {a:?}");
    assert!(a.d_rel < 0.02, "{method} diameter {a:?}");
}

fn run_c(name: &str, what: &str, fused: &Grid, ratio: f64, nm: f64, dir: &Path) {
    let p = c::Params::default();
    let t = Instant::now();
    let (zs, s) = c::preprocess(fused, nm, &p);
    let r = c::detect(&zs, s * ratio, nm, &p);
    eprintln!(
        "[{name}] C ({what}): {:.3} s, {} rings, {} rejected",
        t.elapsed().as_secs_f64(),
        r.rings.len(),
        r.rejected.len()
    );
    check_agreement(name, "C", &xyd(&r.rings), r.sigma_nm, dir, nm);
}

fn check_c(name: &str) {
    let Some(dir) = case(name) else { return };
    let fr = run_front(&dir);
    run_c(
        name,
        "own front end",
        &fr.fused,
        fr.sigma_ratio,
        fr.nm_per_px,
        &dir,
    );
    // the same on the reference fused image: separates the detector from ~1e-14 front-end differences
    let ratio = meta(&dir)["front"]["sigma_ratio"].as_f64().unwrap();
    run_c(
        name,
        "reference fused",
        &grid(&dir.join("fused.npy")),
        ratio,
        fr.nm_per_px,
        &dir,
    );
}

fn run_h(name: &str, what: &str, fr: &Front, dir: &Path) {
    let t = Instant::now();
    let full = h::detect_prepared_full(fr, &h::Params::default());
    let r = full.core.to_method_result();
    eprintln!(
        "[{name}] H ({what}): {:.3} s, {} rings, {} rejected, tip radius {:?} nm, warnings {:?}",
        t.elapsed().as_secs_f64(),
        r.rings.len(),
        r.rejected.len(),
        full.deconv.as_ref().and_then(|d| d.tip_radius_nm),
        r.warnings
    );
    check_agreement(name, "H", &xyd(&r.rings), r.sigma_nm, dir, fr.nm_per_px);
    // the H-only fields on the rings identical to a reference ring (same centre, d_center and d_outer)
    let v = json(&dir.join("methods_fused.json"));
    let want = v["H"]["rings"].as_array().unwrap();
    let f = |w: &serde_json::Value, k: &str| w[k].as_f64();
    let (mut n, mut d_ncc, mut d_ct, mut d_cr, mut d_od, mut d_cd) =
        (0, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let upd = |m: &mut f64, a: Option<f64>, b: Option<f64>| {
        if let (Some(a), Some(b)) = (a, b) {
            *m = m.max((a - b).abs());
        }
    };
    for g in &full.core.rings {
        let Some(w) = want.iter().find(|w| {
            (f(w, "x_px").unwrap() - g.x_px).hypot(f(w, "y_px").unwrap() - g.y_px) < 1e-6
                && (f(w, "d_center_nm").unwrap() - g.d_center_nm).abs() < 1e-9
                && f(w, "d_outer_nm")
                    .zip(g.d_outer_nm)
                    .is_none_or(|(a, b)| (a - b).abs() < 1e-9)
        }) else {
            continue;
        };
        n += 1;
        upd(&mut d_ncc, f(w, "grad_ncc"), g.grad_ncc);
        upd(&mut d_ct, f(w, "contrast_trace_nm"), g.contrast_trace_nm);
        upd(
            &mut d_cr,
            f(w, "contrast_retrace_nm"),
            g.contrast_retrace_nm,
        );
        upd(&mut d_od, f(w, "d_outer_deconv_nm"), g.d_outer_deconv_nm);
        upd(&mut d_cd, f(w, "d_center_deconv_nm"), g.d_center_deconv_nm);
    }
    eprintln!(
        "[{name}] H ({what}) fields on {n} identical rings: max |Δ| grad_ncc {d_ncc:.1e}, contrast_trace {d_ct:.1e} nm, \
         contrast_retrace {d_cr:.1e} nm, d_outer_deconv {d_od:.1e} nm, d_center_deconv {d_cd:.1e} nm"
    );
    assert!(
        d_ncc < 1e-9 && d_ct < 1e-9 && d_cr < 1e-9,
        "H evidence fields differ"
    );
}

fn check_h(name: &str) {
    let Some(dir) = case(name) else { return };
    let fr = run_front(&dir);
    run_h(name, "own front end", &fr, &dir);
    // the same on the reference zs / gx / per-direction images
    let mut rf = fr.clone();
    rf.zs = grid(&dir.join("zs.npy"));
    rf.gx = grid(&dir.join("gx.npy"));
    rf.sigma = meta(&dir)["front"]["sigma"].as_f64().unwrap();
    for (d, g) in rf.per_dir.iter_mut() {
        *g = grid(&dir.join(format!("per_dir_{}.npy", d.name())));
    }
    run_h(name, "reference front end", &rf, &dir);
}

#[test]
fn front_sim() {
    check_front("sim");
}

#[test]
fn front_spm() {
    check_front("spre_1um_0_00000");
}

#[test]
fn c_sim() {
    check_c("sim");
}

#[test]
fn c_spm() {
    check_c("spre_1um_0_00000");
}

#[test]
fn h_sim() {
    check_h("sim");
}

#[test]
fn h_spm() {
    check_h("spre_1um_0_00000");
}

/// `rings.estimate_ring_diameter` / `lateral_scale(scale="auto")` on the first raw height channel
/// (reference values from afmdb, scipy 1.18).
fn check_lateral(name: &str, d_ref: f64, prom_ref: f64, k_ref: f64) {
    let Some(dir) = case(name) else { return };
    let (chans, (sx, sy)) = channels(&dir);
    let f = (sx * sy).sqrt();
    let t = Instant::now();
    let (d, prom) = front::estimate_ring_diameter(&chans[0].image, f, 28);
    let (k, note) = front::lateral_scale_auto(&chans[0].image, f);
    eprintln!(
        "[{name}] lateral scale: d {d} (ref {d_ref}), prominence {prom} (ref {prom_ref}), k {k} (ref {k_ref}), {note}, {:.3} s",
        t.elapsed().as_secs_f64()
    );
    assert!((d / d_ref - 1.0).abs() < 1e-9 && (prom / prom_ref - 1.0).abs() < 1e-9);
    assert!((k / k_ref - 1.0).abs() < 1e-9);
}

#[test]
fn lateral_sim() {
    check_lateral("sim", 10.946621349037091, 1.511301397142931, 1.0);
}

#[test]
fn lateral_spm() {
    check_lateral(
        "spre_1um_0_00000",
        42.820006517760824,
        1.4832681465581279,
        4.757778501973425,
    );
}
