//! FFT convolution (`scipy.signal.fftconvolve`, modes "same" and "valid").
//!
//! [`Convolver`] keeps the transform of one image so that many kernels (one per radius) can be applied cheaply.

use crate::grid::Grid;
use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

fn good_size(n: usize) -> usize {
    let mut m = n.max(1);
    loop {
        let mut k = m;
        for p in [2, 3, 5, 7] {
            while k.is_multiple_of(p) {
                k /= p;
            }
        }
        if k == 1 {
            return m;
        }
        m += 1;
    }
}

struct Plan {
    fw: Arc<dyn Fft<f64>>,
    iw: Arc<dyn Fft<f64>>,
    fh: Arc<dyn Fft<f64>>,
    ih: Arc<dyn Fft<f64>>,
}

fn fft2(
    buf: &mut [Complex64],
    w: usize,
    h: usize,
    rows: &Arc<dyn Fft<f64>>,
    cols: &Arc<dyn Fft<f64>>,
) {
    for r in buf.chunks_exact_mut(w) {
        rows.process(r);
    }
    let mut col = vec![Complex64::new(0.0, 0.0); h];
    for x in 0..w {
        for y in 0..h {
            col[y] = buf[y * w + x];
        }
        cols.process(&mut col);
        for y in 0..h {
            buf[y * w + x] = col[y];
        }
    }
}

/// The transform of one image, padded to fit kernels up to `kmax_w × kmax_h`.
pub struct Convolver {
    img_w: usize,
    img_h: usize,
    n_w: usize,
    n_h: usize,
    spec: Vec<Complex64>,
    plan: Plan,
}

impl Convolver {
    pub fn new(img: &Grid, kmax_w: usize, kmax_h: usize) -> Self {
        let n_w = good_size(img.w + kmax_w - 1);
        let n_h = good_size(img.h + kmax_h - 1);
        let mut planner = FftPlanner::<f64>::new();
        let plan = Plan {
            fw: planner.plan_fft_forward(n_w),
            iw: planner.plan_fft_inverse(n_w),
            fh: planner.plan_fft_forward(n_h),
            ih: planner.plan_fft_inverse(n_h),
        };
        let mut spec = vec![Complex64::new(0.0, 0.0); n_w * n_h];
        for y in 0..img.h {
            for x in 0..img.w {
                spec[y * n_w + x] = Complex64::new(img.get(x, y), 0.0);
            }
        }
        fft2(&mut spec, n_w, n_h, &plan.fw, &plan.fh);
        Self {
            img_w: img.w,
            img_h: img.h,
            n_w,
            n_h,
            spec,
            plan,
        }
    }

    /// Full linear convolution, returned as the padded buffer (real part).
    fn full(&self, k: &Grid) -> Vec<f64> {
        assert!(
            k.w + self.img_w - 1 <= self.n_w && k.h + self.img_h - 1 <= self.n_h,
            "kernel too large"
        );
        let (n_w, n_h) = (self.n_w, self.n_h);
        let mut buf = vec![Complex64::new(0.0, 0.0); n_w * n_h];
        for y in 0..k.h {
            for x in 0..k.w {
                buf[y * n_w + x] = Complex64::new(k.get(x, y), 0.0);
            }
        }
        fft2(&mut buf, n_w, n_h, &self.plan.fw, &self.plan.fh);
        for (b, s) in buf.iter_mut().zip(&self.spec) {
            *b *= s;
        }
        fft2(&mut buf, n_w, n_h, &self.plan.iw, &self.plan.ih);
        let scale = 1.0 / (n_w * n_h) as f64;
        buf.iter().map(|c| c.re * scale).collect()
    }

    /// `fftconvolve(img, k, mode="same")`.
    pub fn same(&self, k: &Grid) -> Grid {
        let full = self.full(k);
        let (sx, sy) = ((k.w - 1) / 2, (k.h - 1) / 2);
        Grid::from_fn(self.img_w, self.img_h, |x, y| {
            full[(y + sy) * self.n_w + x + sx]
        })
    }

    /// `fftconvolve(img, k, mode="valid")`.
    pub fn valid(&self, k: &Grid) -> Grid {
        let full = self.full(k);
        let (ow, oh) = (self.img_w + 1 - k.w, self.img_h + 1 - k.h);
        let (sx, sy) = (k.w - 1, k.h - 1);
        Grid::from_fn(ow, oh, |x, y| full[(y + sy) * self.n_w + x + sx])
    }
}

/// One-off `fftconvolve(img, k, mode="same")`.
pub fn fftconvolve_same(img: &Grid, k: &Grid) -> Grid {
    Convolver::new(img, k.w, k.h).same(k)
}

/// One-off `fftconvolve(img, k, mode="valid")`.
pub fn fftconvolve_valid(img: &Grid, k: &Grid) -> Grid {
    Convolver::new(img, k.w, k.h).valid(k)
}

/// Flip a kernel in both axes (`k[::-1, ::-1]`, turning correlation into convolution).
pub fn flip(k: &Grid) -> Grid {
    Grid::from_fn(k.w, k.h, |x, y| k.get(k.w - 1 - x, k.h - 1 - y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_full(a: &Grid, k: &Grid) -> Grid {
        let mut out = Grid::new(a.w + k.w - 1, a.h + k.h - 1);
        for y in 0..a.h {
            for x in 0..a.w {
                for ky in 0..k.h {
                    for kx in 0..k.w {
                        let v = out.get(x + kx, y + ky) + a.get(x, y) * k.get(kx, ky);
                        out.set(x + kx, y + ky, v);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn same_and_valid_match_direct() {
        let a = Grid::from_fn(11, 9, |x, y| ((x * 3 + y * 5) % 7) as f64);
        let k = Grid::from_fn(4, 3, |x, y| (x as f64) - (y as f64) * 0.5);
        let full = direct_full(&a, &k);
        let s = fftconvolve_same(&a, &k);
        for y in 0..a.h {
            for x in 0..a.w {
                assert!((s.get(x, y) - full.get(x + 1, y + 1)).abs() < 1e-9);
            }
        }
        let v = fftconvolve_valid(&a, &k);
        assert_eq!((v.w, v.h), (8, 7));
        for y in 0..v.h {
            for x in 0..v.w {
                assert!((v.get(x, y) - full.get(x + 3, y + 2)).abs() < 1e-9);
            }
        }
    }
}
