//! `optim::least_squares` against scipy 1.18 `least_squares(method="trf")` (values printed by scipy and
//! hard-coded here), and `robust_lm` on a simple problem.

use nalgebra::DMatrix;
use oignon_frit::optim::{least_squares, robust_lm, Loss, LsqOptions, XScale};

fn close(got: &[f64], want: &[f64], tol: f64) -> bool {
    got.iter()
        .zip(want)
        .all(|(a, b)| (a - b).abs() <= tol * b.abs().max(1.0))
}

#[test]
fn rosenbrock_with_bound() {
    let fun = |x: &[f64]| vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]];
    let jac = |x: &[f64]| DMatrix::from_row_slice(2, 2, &[-20.0 * x[0], 10.0, -1.0, 0.0]);
    let opts = LsqOptions {
        lb: vec![f64::NEG_INFINITY, 1.5],
        ub: vec![f64::INFINITY; 2],
        ..Default::default()
    };
    let r = least_squares(fun, jac, &[2.0, 2.0], &opts).unwrap();
    println!(
        "{:?} cost {} nfev {} status {}",
        r.x, r.cost, r.nfev, r.status
    );
    // scipy: x = [1.2243707490009201, 1.500000000000023], cost 0.025213093946805685, nfev 9, status 2
    assert!(close(&r.x, &[1.2243707490009201, 1.500000000000023], 1e-9));
    assert!((r.cost - 0.025213093946805685).abs() < 1e-12);
    assert_eq!((r.nfev, r.status), (9, 2));
}

struct Exp {
    t: Vec<f64>,
    y: Vec<f64>,
}

impl Exp {
    fn new() -> Self {
        let t: Vec<f64> = (0..40).map(|i| 10.0 * i as f64 / 39.0).collect();
        let mut y: Vec<f64> = t
            .iter()
            .map(|t| 2.5 * (-1.3 * t).exp() + 0.4 + 0.05 * (7.0 * t).sin())
            .collect();
        for i in [5, 17, 30] {
            y[i] += 2.0;
        }
        Self { t, y }
    }
    fn f(&self, p: &[f64]) -> Vec<f64> {
        self.t
            .iter()
            .zip(&self.y)
            .map(|(t, y)| p[0] * (-p[1] * t).exp() + p[2] - y)
            .collect()
    }
    fn j(&self, p: &[f64]) -> DMatrix<f64> {
        DMatrix::from_fn(self.t.len(), 3, |i, k| {
            let e = (-p[1] * self.t[i]).exp();
            match k {
                0 => e,
                1 => -p[0] * self.t[i] * e,
                _ => 1.0,
            }
        })
    }
}

fn soft(lb: Vec<f64>, ub: Vec<f64>, max_nfev: usize) -> LsqOptions {
    LsqOptions {
        lb,
        ub,
        loss: Loss::SoftL1,
        f_scale: 0.1,
        x_scale: XScale::Jac,
        max_nfev: Some(max_nfev),
        ftol: 1e-6,
        xtol: 1e-6,
        ..Default::default()
    }
}

#[test]
fn soft_l1_bounded_active() {
    let e = Exp::new();
    let r = least_squares(
        |p| e.f(p),
        |p| e.j(p),
        &[1.0, 0.1, 0.0],
        &soft(vec![0.0, 0.0, -1.0], vec![10.0, 1.0, 1.0], 100),
    )
    .unwrap();
    println!(
        "{:?} cost {} nfev {} status {}",
        r.x, r.cost, r.nfev, r.status
    );
    // scipy: [2.3041297979110293, 0.9999999999999551, 0.38391543875614115] cost 0.6360656983298161 nfev 12 status 4
    assert!(close(
        &r.x,
        &[2.3041297979110293, 0.9999999999999551, 0.38391543875614115],
        1e-7
    ));
    assert!((r.cost - 0.6360656983298161).abs() < 1e-9);
    assert_eq!((r.nfev, r.status), (12, 4));
    assert_eq!(r.active_mask, vec![0, 1, 0]);
}

#[test]
fn soft_l1_unbounded() {
    let e = Exp::new();
    let opts = soft(vec![], vec![], 100);
    let r = least_squares(|p| e.f(p), |p| e.j(p), &[1.0, 0.1, 0.0], &opts).unwrap();
    println!(
        "{:?} cost {} nfev {} status {}",
        r.x, r.cost, r.nfev, r.status
    );
    // scipy: [2.4960826561359717, 1.2929991391560536, 0.41088748478068216] cost 0.587368937301215 nfev 14 status 2
    assert!(close(
        &r.x,
        &[2.4960826561359717, 1.2929991391560536, 0.41088748478068216],
        1e-7
    ));
    assert!((r.cost - 0.587368937301215).abs() < 1e-9);
    assert_eq!((r.nfev, r.status), (14, 2));
}

#[test]
fn max_nfev_stops_like_scipy() {
    let e = Exp::new();
    let r = least_squares(
        |p| e.f(p),
        |p| e.j(p),
        &[1.0, 0.1, 0.0],
        &soft(vec![0.0, 0.0, -1.0], vec![10.0, 5.0, 1.0], 8),
    )
    .unwrap();
    println!(
        "{:?} cost {} nfev {} status {}",
        r.x, r.cost, r.nfev, r.status
    );
    // scipy: [1.5945725586930992, 0.7821570481609006, 0.4333623404752936] cost 0.7823974567910734 nfev 8 status 0
    assert!(close(
        &r.x,
        &[1.5945725586930992, 0.7821570481609006, 0.4333623404752936],
        1e-7
    ));
    assert_eq!((r.nfev, r.status), (8, 0));
}

#[test]
fn errors_like_scipy() {
    let e = Exp::new();
    let bad = least_squares(
        |p| e.f(p),
        |p| e.j(p),
        &[20.0, 0.1, 0.0],
        &soft(vec![0.0, 0.0, -1.0], vec![10.0, 1.0, 1.0], 100),
    );
    assert_eq!(
        bad.unwrap_err().to_string(),
        "Initial guess is outside of provided bounds"
    );
    let nan = least_squares(
        |_p: &[f64]| vec![f64::NAN; 3],
        |_p: &[f64]| DMatrix::zeros(3, 1),
        &[0.0],
        &LsqOptions::default(),
    );
    assert_eq!(
        nan.unwrap_err().to_string(),
        "Residuals are not finite in the initial point."
    );
}

#[test]
fn robust_lm_fits_with_outliers() {
    let e = Exp::new();
    let r = robust_lm(
        |p| e.f(p),
        |p| e.j(p),
        &[1.0, 0.5, 0.0],
        &[0.0, 0.0, -1.0],
        &[10.0, 5.0, 1.0],
        0.1,
        100,
        1e-10,
    );
    assert_eq!(r.status, 1);
    assert!(
        close(
            &r.x,
            &[2.4960826561359717, 1.2929991391560536, 0.41088748478068216],
            1e-3
        ),
        "{:?}",
        r.x
    );
}
