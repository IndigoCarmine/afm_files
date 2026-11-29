//! The whole ring tune path against afmdb: pick (front end + 8 methods + merge + features) → accept at 0.3 →
//! finalize (centre fit + shape fit). Reference: `tools/make_fixtures.py sim|spm`.

mod common;
use common::*;
use oignon_frit::ensemble::{pick, PickParams};
use oignon_frit::front::Channel;
use oignon_frit::tune::{accept, apply_edits, finalize, rule_score, Edits, FinalizeParams};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn xyd(v: &serde_json::Value) -> Vec<Xyd> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|g| (g["x_px"].as_f64().unwrap(), g["y_px"].as_f64().unwrap(), g["d_center_nm"].as_f64().unwrap()))
        .collect()
}

fn run(case_dir: &Path) {
    let m = meta(case_dir);
    let labels: Vec<String> = m["labels"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let channels: Vec<Channel> = labels
        .iter()
        .enumerate()
        .map(|(k, l)| Channel { label: l.clone(), image: grid(&case_dir.join(format!("ch{k}.npy"))) })
        .collect();
    let nm = m["nm_per_px"].as_array().unwrap();
    let nm = (nm[0].as_f64().unwrap(), nm[1].as_f64().unwrap());
    let t = Instant::now();
    let r = pick(&channels, nm, &PickParams::default(), None, &AtomicBool::new(false)).unwrap();
    let t_pick = t.elapsed().as_secs_f64();
    let f = r.nm_per_px;

    // candidates
    let want = json(&case_dir.join("candidates.json"));
    let got: Vec<Xyd> = r.candidates.iter().map(|c| (c.x_px, c.y_px, c.d_center_nm)).collect();
    let a = agreement(&got, &xyd(&want), f);
    println!("{}: candidates {a:?}", case_dir.display());
    assert!(a.recall >= 0.95 && a.precision >= 0.95, "candidates: {a:?}");

    // features of matched candidates (same position): compare column-wise medians of |diff|
    let wf = npy(&case_dir.join("features.npy"));
    let ncol = wf.0[1];
    assert_eq!(ncol, r.feature_names.len());
    let wl = xyd(&want);
    let mut close = 0;
    let mut n = 0;
    for (i, c) in r.candidates.iter().enumerate() {
        if let Some(j) = wl.iter().position(|w| (w.0 - c.x_px).hypot(w.1 - c.y_px) < 1e-6 && (w.2 - c.d_center_nm).abs() < 1e-6) {
            n += 1;
            let row = &wf.1[j * ncol..(j + 1) * ncol];
            if row.iter().zip(&r.features[i]).all(|(a, b)| (a - b).abs() <= 1e-6 * (1.0 + a.abs())) {
                close += 1;
            }
        }
    }
    println!("features identical on {close} of {n} identical candidates");
    assert!(close as f64 >= 0.95 * n as f64);

    // accept at 0.3
    let s = rule_score(&r.candidates, &r.methods);
    let (acc, _) = accept(&r.candidates, &s, 0.3, f);
    let acc_want: Vec<Xyd> = m["accepted"].as_array().unwrap().iter().map(|i| wl[i.as_u64().unwrap() as usize]).collect();
    let acc_got: Vec<Xyd> = acc.iter().map(|&i| got[i]).collect();
    let a = agreement(&acc_got, &acc_want, f);
    println!("accepted {a:?}");
    assert!(a.recall >= 0.95 && a.precision >= 0.95);

    // finalize
    let items = apply_edits(&r.candidates, &acc, &Edits::default());
    let t = Instant::now();
    let fin = finalize(&items, &r.zs, f, r.sigma, &FinalizeParams::default());
    let t_fin = t.elapsed().as_secs_f64();
    let fw = json(&case_dir.join("final.json"));
    let fg: Vec<Xyd> = fin.rings.iter().map(|g| (g.x_px, g.y_px, g.d_center_nm)).collect();
    let a = agreement(&fg, &xyd(&fw), f);
    let n_shape = fin.rings.iter().filter(|g| g.shape.is_some()).count();
    let n_shape_want = fw.as_array().unwrap().iter().filter(|g| g["shape_order"].as_u64().map(|o| o >= 1).unwrap_or(false) && g["d_mean_nm"].as_f64().is_some()).count();
    println!("final {a:?}; shape fitted {n_shape} (python {n_shape_want}); pick {t_pick:.2} s, finalize {t_fin:.2} s");
    assert!(a.recall >= 0.95 && a.precision >= 0.95 && a.d_rel < 0.02);
}

#[test]
fn pipeline_sim() {
    if let Some(d) = case("sim") {
        run(&d);
    }
}

#[test]
fn pipeline_real_scan() {
    if let Some(d) = case("spre_1um_0_00000") {
        run(&d);
    }
}
