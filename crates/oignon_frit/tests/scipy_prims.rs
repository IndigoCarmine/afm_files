//! The image-processing primitives against scipy / skimage (reference: `tools/make_fixtures.py prims`).

mod common;
use common::*;
use oignon_frit::grid::{Grid, Labels, Mode};
use oignon_frit::ndimage::{fft, gaussian, morph, rank, spline, watershed};

fn v(name: &str) -> Vec<f64> {
    npy(&dir("fixtures_prims").join(format!("{name}.npy"))).1
}

fn p(name: &str) -> Grid {
    grid(&dir("fixtures_prims").join(format!("{name}.npy")))
}

#[test]
fn gaussian_filters() {
    let img = p("img");
    for (mode, m) in [
        ("nearest", Mode::Nearest),
        ("reflect", Mode::Reflect),
        ("mirror", Mode::Mirror),
        ("constant", Mode::Constant),
    ] {
        let got = gaussian::gaussian_filter(&img, 1.3, m);
        assert_close(
            &format!("gauss {mode}"),
            &got.data,
            &p(&format!("gauss_1.3_{mode}")).data,
            1e-12,
        );
    }
    let cases = [
        ("gauss_0.7_d01", 0.7, 0, 1),
        ("gauss_2.0_d10", 2.0, 1, 0),
        ("gauss_1.5_d11", 1.5, 1, 1),
        ("gauss_3.0_d02", 3.0, 0, 2),
    ];
    for (name, s, oy, ox) in cases {
        let got = gaussian::gaussian_filter_order(&img, s, oy, ox, Mode::Nearest);
        assert_close(name, &got.data, &p(name).data, 1e-12);
    }
    assert_close(
        "laplace",
        &gaussian::gaussian_laplace(&img, 2.5, Mode::Nearest).data,
        &p("laplace_2.5").data,
        1e-12,
    );
    assert_close(
        "gradmag",
        &gaussian::gaussian_gradient_magnitude(&img, 1.5, Mode::Nearest).data,
        &p("gradmag_1.5").data,
        1e-12,
    );
}

#[test]
fn splines_and_resampling() {
    let img = p("img");
    assert_close(
        "spline nearest",
        &spline::spline_filter(&img, Mode::Nearest).data,
        &p("spline_nearest").data,
        1e-12,
    );
    assert_close(
        "spline mirror",
        &spline::spline_filter(&img, Mode::Mirror).data,
        &p("spline_mirror").data,
        1e-12,
    );
    let pts = p("pts"); // 2 × N: row 0 = y, row 1 = x
    let n = pts.w;
    let ys: Vec<f64> = (0..n).map(|i| pts.get(i, 0)).collect();
    let xs: Vec<f64> = (0..n).map(|i| pts.get(i, 1)).collect();
    let sn = spline::Spline::from_filtered(&img, Mode::Nearest);
    let got: Vec<f64> = (0..n).map(|i| sn.at(xs[i], ys[i])).collect();
    assert_close("mc3 nearest nopre", &got, &v("mc3_nearest_nopre"), 1e-12);
    let sp = spline::Spline::prefiltered(&img, Mode::Nearest);
    let got: Vec<f64> = (0..n).map(|i| sp.at(xs[i], ys[i])).collect();
    assert_close("mc3 nearest pre", &got, &v("mc3_nearest_pre"), 1e-12);
    let sm = spline::Spline::from_filtered(&img, Mode::Mirror);
    let got: Vec<f64> = (0..n).map(|i| sm.at(xs[i], ys[i])).collect();
    assert_close("mc3 mirror", &got, &v("mc3_mirror_nopre"), 1e-12);
    let got: Vec<f64> = (0..n)
        .map(|i| spline::linear_at(&img, xs[i], ys[i], Mode::Nearest))
        .collect();
    assert_close("mc1 nearest", &got, &v("mc1_nearest"), 1e-12);
    let got: Vec<f64> = (0..n)
        .map(|i| spline::linear_at(&img, xs[i], ys[i], Mode::Constant))
        .collect();
    assert_close("mc1 constant", &got, &v("mc1_constant"), 1e-12);
    assert_close(
        "shift3",
        &spline::shift(&img, 0.0, -1.37, 3, Mode::Nearest).data,
        &p("shift3").data,
        1e-12,
    );
    assert_close(
        "shift1",
        &spline::shift(&img, 0.4, 2.2, 1, Mode::Nearest).data,
        &p("shift1").data,
        1e-12,
    );
    let z = spline::zoom_rows_linear(&img, 1.37);
    let want = p("zoom_1.37");
    assert_eq!((z.w, z.h), (want.w, want.h));
    assert_close("zoom", &z.data, &want.data, 1e-12);
}

#[test]
fn rank_and_morphology() {
    let img = p("img");
    assert_close(
        "maxf",
        &rank::maximum_filter(&img, 5, Mode::Nearest).data,
        &p("maxf_5").data,
        0.0,
    );
    assert_close(
        "minf",
        &rank::minimum_filter(&img, 4, Mode::Nearest).data,
        &p("minf_4").data,
        0.0,
    );
    assert_close(
        "uniform",
        &rank::uniform_filter(&img, 5, Mode::Nearest).data,
        &p("uniform_5").data,
        1e-12,
    );
    assert_close(
        "gopen",
        &morph::grey_opening_disk(&img, 3.5, Mode::Nearest).data,
        &p("gopen_3.5").data,
        0.0,
    );
    assert_close(
        "gclose",
        &morph::grey_closing_disk(&img, 4.2, Mode::Nearest).data,
        &p("gclose_4.2").data,
        0.0,
    );
}

#[test]
fn hminima_and_watershed() {
    let img = p("img");
    let hm = watershed::h_minima(&img, 0.8);
    let want = p("hmin_0.8");
    let got: Vec<f64> = hm.data.iter().map(|&b| b as u8 as f64).collect();
    assert_close("h_minima", &got, &want.data, 0.0);
    let mk = p("markers");
    let markers = Labels {
        w: mk.w,
        h: mk.h,
        data: mk.data.iter().map(|&v| v as u32).collect(),
    };
    let (lab, _) = oignon_frit::ndimage::label::label(&hm, true);
    assert_eq!(lab.data, markers.data, "label");
    let ws = watershed::watershed(&img, &markers);
    let want = p("watershed");
    let diff = ws
        .data
        .iter()
        .zip(&want.data)
        .filter(|(a, b)| **a as f64 != **b)
        .count();
    assert!(
        diff <= ws.data.len() / 200,
        "watershed: {diff} pixels differ"
    );
}

#[test]
fn fft_convolution() {
    let img = p("img");
    let k = p("kern");
    assert_close(
        "same",
        &fft::fftconvolve_same(&img, &k).data,
        &p("fft_same").data,
        1e-10,
    );
    let v = fft::fftconvolve_valid(&img, &k);
    assert_close("valid", &v.data, &p("fft_valid").data, 1e-10);
}
