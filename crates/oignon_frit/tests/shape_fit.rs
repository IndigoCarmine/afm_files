//! Method S (shape fit): synthetic rings with known harmonic distortion, and agreement with Python's
//! `ring_shape.refine` on the reference cases.

mod common;

use oignon_frit::shape::model::{torus, Torus};
use oignon_frit::shape::{contour, contour_geometry, refine, ShapeParams};
use oignon_frit::{FinalRing, Grid};
use std::time::Instant;

/// Deterministic Gaussian noise (xorshift + Box–Muller).
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Render tori with the fit's own model (4× oversampled pixel means) on a flat background, plus noise.
fn render(w: usize, h: usize, rings: &[Torus], noise: f64, seed: u64) -> Grid {
    let os = 4;
    let off: Vec<f64> = (0..os)
        .map(|k| (k as f64 + 0.5) / os as f64 - 0.5)
        .collect();
    let xs: Vec<f64> = (0..w)
        .flat_map(|j| off.iter().map(move |o| j as f64 + o))
        .collect();
    let ys: Vec<f64> = (0..h)
        .flat_map(|i| off.iter().map(move |o| i as f64 + o))
        .collect();
    let mut acc = vec![0.0f64; xs.len() * ys.len()];
    for r in rings {
        let (t, _) = torus(r, &xs, &ys, 2, true, false);
        for (a, b) in acc.iter_mut().zip(&t) {
            *a = a.max(*b);
        }
    }
    let mut rng = Rng(seed);
    let sw = xs.len();
    Grid::from_fn(w, h, |x, y| {
        let mut s = 0.0;
        for p in 0..os {
            for q in 0..os {
                s += acc[(y * os + p) * sw + x * os + q];
            }
        }
        s / (os * os) as f64 + noise * rng.normal()
    })
}

fn ring_in(x: f64, y: f64, d_center_nm: f64, d_outer_nm: f64) -> FinalRing {
    FinalRing {
        x_px: x,
        y_px: y,
        d_center_nm,
        d_outer_nm: Some(d_outer_nm),
        ..Default::default()
    }
}

/// (a) isolated synthetic rings with A_2 = 0.15 (n = 2) and A_3 = 0.12 (n = 3), r0 = 9 px: the chosen order,
/// amplitudes, orientation and d_mean are recovered; a perfect circle stays a circle.
#[test]
fn synthetic_harmonics() {
    let f_nm = 1.0;
    let r0 = 9.0;
    let w = 1.6;
    let noise = 0.03;
    let mk = |x: f64, y: f64, coef: Vec<(f64, f64)>| Torus {
        coef,
        h: 1.0,
        w,
        s: 0.1,
        bg: [0.0; 3],
        ..Torus::circle(x, y, r0, w)
    };
    // n = 2: A = 0.15 at 30°; n = 3: A = 0.12 at 10° (φ_n = atan2(b, a) / n)
    let a2 = 0.15 * r0;
    let a3 = 0.12 * r0;
    let (p2, p3) = (60f64.to_radians(), 30f64.to_radians());
    let truth = [
        mk(25.0, 25.0, vec![(a2 * p2.cos(), a2 * p2.sin())]),
        mk(75.0, 25.0, vec![(0.0, 0.0), (a3 * p3.cos(), a3 * p3.sin())]),
        mk(25.0, 75.0, vec![]),
        mk(
            75.0,
            75.0,
            vec![
                (a2 * p2.cos(), a2 * p2.sin()),
                (a3 * p3.cos(), a3 * p3.sin()),
            ],
        ),
    ];
    let img = render(100, 100, &truth, noise, 7);
    // detection circles slightly off (centre ±0.4 px, radius +5 %)
    let d_c = 2.0 * r0 * 1.05 * f_nm;
    let d_o = d_c + 2.0 * oignon_frit::shape::K_HALF * w * f_nm;
    let rings: Vec<FinalRing> = truth
        .iter()
        .map(|t| ring_in(t.x + 0.4, t.y - 0.3, d_c, d_o))
        .collect();
    let p = ShapeParams {
        psf_px: Some(0.0),
        ..Default::default()
    };
    let out = refine(&rings, &img, f_nm, noise, &p);
    // independent of the thread count
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| refine(&rings, &img, f_nm, noise, &p));
    for (a, b) in out.iter().zip(&one) {
        let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
        assert!(a.d_mean_nm == b.d_mean_nm && a.amp == b.amp && a.x_px == b.x_px);
    }
    for (k, o) in out.iter().enumerate() {
        let s = o.as_ref().unwrap_or_else(|| panic!("ring {k}: fit failed"));
        eprintln!(
            "ring {k}: order {} n_max {} amp {:?} err {:?} phase {:?} sig {:?} x {:.2} y {:.2} d_mean {:.3} rim {}",
            s.order, s.n_max, s.amp, s.amp_err, s.phase_deg, s.sig, s.x_px, s.y_px, s.d_mean_nm, s.rim_frac
        );
        assert_eq!(s.n_max, 4);
        assert!(
            (s.x_px - truth[k].x).abs() < 0.15 && (s.y_px - truth[k].y).abs() < 0.15,
            "ring {k} centre"
        );
        assert!(
            (s.d_mean_nm / (2.0 * r0 * f_nm) - 1.0).abs() < 0.03,
            "ring {k} d_mean {}",
            s.d_mean_nm
        );
    }
    let amp = |k: usize, n: usize| out[k].as_ref().unwrap().amp[n - 2].1;
    let phase = |k: usize, n: usize| out[k].as_ref().unwrap().phase_deg[n - 2].1;
    let order = |k: usize| out[k].as_ref().unwrap().order;
    // n = 2 ring
    assert_eq!(order(0), 2);
    assert!(
        (amp(0, 2) - 0.15).abs() < 0.03 && amp(0, 3) < 0.05,
        "ring 0 amps"
    );
    assert!((phase(0, 2) - 30.0).abs() < 5.0, "ring 0 phase");
    // n = 3 ring
    assert_eq!(order(1), 3);
    assert_eq!(out[1].as_ref().unwrap().sig, vec![3]);
    assert!(
        (amp(1, 3) - 0.12).abs() < 0.03 && amp(1, 2) < 0.05,
        "ring 1 amps"
    );
    assert!((phase(1, 3) - 10.0).abs() < 5.0, "ring 1 phase");
    // circle
    assert_eq!(order(2), 1);
    assert!(out[2].as_ref().unwrap().sig.is_empty());
    // both
    assert_eq!(order(3), 3);
    assert_eq!(out[3].as_ref().unwrap().sig, vec![2, 3]);
    assert!(
        (amp(3, 2) - 0.15).abs() < 0.03 && (amp(3, 3) - 0.12).abs() < 0.03,
        "ring 3 amps"
    );
    // the contour goes through the true ridge
    let c = contour(out[3].as_ref().unwrap(), 72);
    let t = &truth[3];
    let mut worst: f64 = 0.0;
    for &(x, y) in &c {
        let th = (y - t.y).atan2(x - t.x);
        let r_true = r0
            + t.coef
                .iter()
                .enumerate()
                .map(|(k, &(a, b))| {
                    a * ((k + 2) as f64 * th).cos() + b * ((k + 2) as f64 * th).sin()
                })
                .sum::<f64>();
        worst = worst.max(((x - t.x).hypot(y - t.y) - r_true).abs());
    }
    eprintln!("ring 3 contour: max radial error {worst:.3} px");
    assert!(worst < 0.4);
}

#[test]
fn geometry_of_an_ellipse_like_contour() {
    let g = contour_geometry(10.0, &[], 360, 0.0);
    assert!(
        (g.area_d - 20.0).abs() < 0.01 && (g.perimeter - 20.0 * std::f64::consts::PI).abs() < 0.01
    );
    let g = contour_geometry(10.0, &[(1.0, 0.0)], 360, 0.0);
    assert!((g.feret_max - 22.0).abs() < 1e-9 && (g.feret_min - 18.0).abs() < 1e-9);
    assert!((g.mean_d - 20.0).abs() < 1e-12);
}

/// (b) Python's centre-fit rings (final.json) through the Rust shape fit, compared with Python's shape fit.
fn compare_case(name: &str) -> Option<(f64, f64, f64, f64)> {
    let dir = common::case(name)?;
    if !dir.join("final.json").exists() {
        eprintln!("skipping {name}: no final.json");
        return None;
    }
    let meta = common::meta(&dir);
    let f_nm = meta["front"]["nm_per_px"].as_f64().unwrap();
    // ringtune.core.finalize(items, res.z, nm, res.sigma_nm) → refine(res, ShapeParams(psf_px=0.0)): image zs,
    // σ = the front end's σ, no blur
    let sigma = meta["front"]["sigma"].as_f64().unwrap();
    let img = common::grid(&dir.join("zs.npy"));
    let fin = common::json(&dir.join("final.json"));
    let fin = fin.as_array().unwrap();
    let rings: Vec<FinalRing> = fin
        .iter()
        .map(|g| FinalRing {
            x_px: g["x_px"].as_f64().unwrap(),
            y_px: g["y_px"].as_f64().unwrap(),
            d_center_nm: g["d_center_nm"].as_f64().unwrap(),
            d_outer_nm: g["d_outer_nm"].as_f64(),
            d_inner_nm: g["d_inner_nm"].as_f64(),
            ..Default::default()
        })
        .collect();
    let p = ShapeParams {
        psf_px: Some(0.0),
        ..Default::default()
    };
    let t0 = Instant::now();
    let out = refine(&rings, &img, f_nm, sigma, &p);
    let secs = t0.elapsed().as_secs_f64();
    let n = rings.len();
    let (mut ok_r, mut ok_p, mut same_ok, mut both, mut same_order, mut d_close, mut sig_same) =
        (0, 0, 0, 0, 0, 0, 0);
    let mut d_rel = vec![];
    let mut mismatches = vec![];
    for (i, (o, g)) in out.iter().zip(fin).enumerate() {
        let py_ok = !g["shape_order"].is_null();
        ok_r += o.is_some() as usize;
        ok_p += py_ok as usize;
        same_ok += (o.is_some() == py_ok) as usize;
        if o.is_some() != py_ok {
            mismatches.push(format!("#{i} rust {} python {}", o.is_some(), py_ok));
        }
        if let (Some(s), true) = (o, py_ok) {
            both += 1;
            let po = g["shape_order"].as_u64().unwrap() as usize;
            same_order += (s.order == po) as usize;
            let pd = g["d_mean_nm"].as_f64().unwrap();
            let r = (s.d_mean_nm / pd - 1.0).abs();
            d_rel.push(r);
            d_close += (r < 0.02) as usize;
            let psig: Vec<usize> = g["shape_sig"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            sig_same += (psig == s.sig) as usize;
            if s.order != po || r > 0.02 {
                mismatches.push(format!(
                    "#{i} order {}/{po} d_mean {:.3}/{pd:.3} amp {:?}/{} sig {:?}/{:?}",
                    s.order, s.d_mean_nm, s.amp, g["shape_amp"], s.sig, psig
                ));
            }
        }
    }
    let f_ok = (ok_r as f64 - ok_p as f64).abs() / n as f64;
    let f_same = same_ok as f64 / n as f64;
    let f_order = same_order as f64 / both.max(1) as f64;
    let f_d = d_close as f64 / both.max(1) as f64;
    eprintln!(
        "{name}: {n} rings in {secs:.2} s; fitted rust {ok_r} python {ok_p} (|Δ fraction| {f_ok:.3}, per-ring agreement {f_same:.3}); \
         both {both}: same order {f_order:.3}, same sig {:.3}, d_mean within 2 % {f_d:.3} (median |rel| {:.2e})",
        sig_same as f64 / both.max(1) as f64,
        oignon_frit::stats::median(&d_rel)
    );
    for m in mismatches.iter().take(25) {
        eprintln!("  {m}");
    }
    Some((f_ok, f_order, f_d, f_same))
}

#[test]
fn matches_python_sim() {
    if let Some((f_ok, f_order, f_d, _)) = compare_case("sim") {
        assert!(f_ok <= 0.05, "fit success fractions differ by {f_ok}");
        assert!(f_order >= 0.8, "order agrees for {f_order}");
        assert!(f_d >= 0.9, "d_mean within 2 % for {f_d}");
    }
}

#[test]
fn matches_python_real_scan() {
    if let Some((f_ok, f_order, f_d, _)) = compare_case("spre_1um_0_00000") {
        assert!(f_ok <= 0.05, "fit success fractions differ by {f_ok}");
        assert!(f_order >= 0.8, "order agrees for {f_order}");
        assert!(f_d >= 0.9, "d_mean within 2 % for {f_d}");
    }
}
