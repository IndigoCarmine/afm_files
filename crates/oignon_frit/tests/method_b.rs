//! Method B against the Python implementation (`b.detect_rings(fused, nm_per_px, RingParams())`), and its
//! scikit-image building blocks against tiny skimage outputs (`tests/fixtures_prims/sk_*.npy`, written by
//! `tests/fixtures_prims/make_skimage_prims.py`).

mod common;

use common::*;
use oignon_frit::grid::{Grid, Mask, Mode};
use oignon_frit::methods::b::{self, nprand, ridge, skimage};
use std::time::Instant;

fn prim(name: &str) -> (Vec<usize>, Vec<f64>) {
    npy(&dir("fixtures_prims").join(format!("sk_{name}.npy")))
}

fn mask(name: &str) -> Mask {
    let (s, d) = prim(name);
    Mask {
        w: s[1],
        h: s[0],
        data: d.iter().map(|&v| v != 0.0).collect(),
    }
}

#[test]
fn skeletonize_matches_skimage() {
    let got = skimage::skeletonize(&mask("blobs"));
    let want = mask("skel");
    assert!(want.count() > 20);
    assert_eq!(got.data, want.data);
}

#[test]
fn remove_small_objects_matches_skimage() {
    let got = skimage::remove_small_objects(&mask("dots"), 3);
    assert_eq!(got.data, mask("rso3").data);
}

#[test]
fn circle_perimeter_matches_skimage() {
    for r in [2, 5, 9] {
        let (s, d) = prim(&format!("circle_{r}"));
        let n = s[1];
        let (rr, cc) = skimage::circle_perimeter(r);
        assert_eq!(rr, d[..n].iter().map(|&v| v as i64).collect::<Vec<_>>());
        assert_eq!(cc, d[n..].iter().map(|&v| v as i64).collect::<Vec<_>>());
    }
}

#[test]
fn hough_circle_and_peaks_match_skimage() {
    let img = mask("hough_img");
    let radii: Vec<usize> = (4..10).collect();
    let hs = skimage::hough_circle(&img, &radii, true);
    let (_, want) = prim("hough_hs");
    let got: Vec<f64> = hs.iter().flat_map(|g| g.data.iter().cloned()).collect();
    assert_close("hough_circle", &got, &want, 1e-12);
    let w0 = radii[0] as f64;
    let hw: Vec<Grid> = hs
        .iter()
        .zip(&radii)
        .map(|(g, &r)| {
            g.map(|v| {
                if v >= 0.33 {
                    v * (r as f64 / w0).sqrt()
                } else {
                    0.0
                }
            })
        })
        .collect();
    let peaks = skimage::hough_circle_peaks(&hw, &radii, 3, 3, 1e-9, 10000, false);
    let (s, d) = prim("hough_peaks");
    let n = s[1];
    assert_eq!(peaks.len(), n, "{peaks:?}");
    for (k, p) in peaks.iter().enumerate() {
        assert!((p.0 - d[k]).abs() < 1e-12, "{k}: {p:?}");
        assert_eq!(
            (p.1 as f64, p.2 as f64, p.3 as f64),
            (d[n + k], d[2 * n + k], d[3 * n + k]),
            "{k}"
        );
    }
}

#[test]
fn hessian_matches_skimage() {
    let img = grid(&dir("fixtures_prims").join("sk_hess_img.npy"));
    for sg in [0.7, 1.6] {
        let (_, want) = prim(&format!("hess_{sg}"));
        let (hrr, hrc, hcc) = ridge::hessian_matrix(&img, sg, Mode::Reflect);
        let n = img.data.len();
        assert_close("Hrr", &hrr.data, &want[..n], 1e-10);
        assert_close("Hrc", &hrc.data, &want[n..2 * n], 1e-10);
        assert_close("Hcc", &hcc.data, &want[2 * n..3 * n], 1e-10);
        let (l1, l2): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|i| ridge::eigvals(hrr.data[i], hrc.data[i], hcc.data[i]))
            .unzip();
        assert_close("l1", &l1, &want[3 * n..4 * n], 1e-10);
        assert_close("l2", &l2, &want[4 * n..], 1e-10);
    }
}

#[test]
fn numpy_rng_reproduced() {
    // np.random.PCG64(12345).random_raw(3) and default_rng(12345).standard_normal(8)
    let mut g = nprand::Pcg64::new(12345);
    assert_eq!(
        [g.next_u64(), g.next_u64(), g.next_u64()],
        [0x3a32b18db2ffc19d, 0x51171315c9e4c4de, 0xcc2024823444efd9]
    );
    let want = [
        -1.42382504,
        1.26372846,
        -0.87066174,
        -0.25917323,
        -0.07534331,
        -0.74088465,
        -1.3677927,
        0.6488928,
    ];
    let got = nprand::standard_normal(12345, 8);
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() < 1e-8, "{got:?}");
    }
    // many samples (exercises the slow paths of the ziggurat): moments
    let v = nprand::standard_normal(1, 200_000);
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let s2 = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64;
    assert!(m.abs() < 0.01 && (s2 - 1.0).abs() < 0.01, "{m} {s2}");
}

#[test]
fn ridge_noise_scale_matches_numpy() {
    // afmdb's value for the default scales at 1.953125 nm/px (noise from default_rng(12345))
    let px = 1.953125;
    let p = b::Params::default();
    let sig: Vec<f64> = p
        .ridge_sigmas_nm
        .iter()
        .map(|s| 0.6f64.max(s / px))
        .collect();
    let v = ridge::ridge_noise_scale(&sig, p.ridge_alpha, p.smooth_nm / px);
    println!("noise scale {v} (numpy 0.382457909691038)");
    assert!((v / 0.382457909691038 - 1.0).abs() < 1e-9, "{v}");
}

fn run_case(name: &str) {
    let Some(d) = case(name) else { return };
    let fused = grid(&d.join("fused.npy"));
    let f = meta(&d)["front"]["nm_per_px"].as_f64().unwrap();
    let (want, sigma_want) = method_rings(&d, "B");
    let t = Instant::now();
    let out = b::detect_full(&fused, f, &b::Params::default());
    let secs = t.elapsed().as_secs_f64();
    let got: Vec<Xyd> = out
        .result
        .rings
        .iter()
        .map(|r| (r.x_px, r.y_px, r.d_center_nm))
        .collect();
    let a = agreement(&got, &want, f);
    println!(
        "{name}: {:.2} s, {:?}, rejected {}, σ {} (py {sigma_want})",
        secs,
        out.stats,
        out.result.rejected.len(),
        out.result.sigma_nm
    );
    println!("{name}: {a:?}");
    assert!((out.result.sigma_nm / sigma_want - 1.0).abs() < 1e-6);
    assert!(a.recall >= 0.85 && a.precision >= 0.85, "{a:?}");
    assert!(a.center_px < 0.3 && a.d_rel < 0.02, "{a:?}");
    // every field, when the two lists coincide (both sorted by (y, x))
    let js = json(&d.join("methods_fused.json"));
    let py = js["B"]["rings"].as_array().unwrap();
    if py.len() == out.rings.len() {
        let mut worst = vec![];
        for (key, get) in [
            (
                "d_outer_nm",
                (|r: &b::Ring| r.d_outer_nm) as fn(&b::Ring) -> f64,
            ),
            ("rim_height_nm", |r| r.rim_height_nm),
            ("dip_nm", |r| r.dip_nm),
            ("axis_ratio", |r| r.axis_ratio),
            ("completeness", |r| r.completeness),
            ("score", |r| r.score),
            ("r_center_err_nm", |r| r.r_center_err_nm),
            ("blob_ratio", |r| r.blob_ratio),
        ] {
            let m = py
                .iter()
                .zip(&out.rings)
                .map(|(j, r)| (j[key].as_f64().unwrap() - get(r)).abs())
                .fold(0.0, f64::max);
            worst.push((key, m));
        }
        println!("{name}: max |field diff| {worst:?}");
        for (key, m) in worst {
            // r_center_err comes from pinv(JᵀJ) of a sometimes ill-conditioned JᵀJ, and blob_ratio from the
            // early-stopped quick fit: both amplify rounding differences on a few rings
            let tol = if key == "r_center_err_nm" || key == "blob_ratio" {
                0.02
            } else {
                1e-6
            };
            assert!(m < tol, "{key}: {m}");
        }
    }
}

#[test]
fn sim_matches_python() {
    run_case("sim");
}

#[test]
fn spre_1um_matches_python() {
    run_case("spre_1um_0_00000");
}
