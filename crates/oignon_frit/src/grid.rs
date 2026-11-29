//! A 2-D image of `f64` stored row-major, and the boundary modes of `scipy.ndimage`.

/// How a filter reads past the edge of the image (the names of `scipy.ndimage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `aaaa|abcd|dddd`
    Nearest,
    /// `dcba|abcd|dcba` (half-sample symmetric)
    Reflect,
    /// `dcb|abcd|cba` (whole-sample symmetric)
    Mirror,
    /// zeros outside
    Constant,
}

impl Mode {
    /// Index into `0..n` for an index that may lie outside it. `None` for [`Mode::Constant`] outside.
    #[inline]
    pub fn index(self, i: isize, n: usize) -> Option<usize> {
        let n_i = n as isize;
        if i >= 0 && i < n_i {
            return Some(i as usize);
        }
        match self {
            Mode::Nearest => Some(i.clamp(0, n_i - 1) as usize),
            Mode::Constant => None,
            Mode::Reflect => {
                if n == 1 {
                    return Some(0);
                }
                let p = 2 * n_i;
                let mut k = i.rem_euclid(p);
                if k >= n_i {
                    k = p - 1 - k;
                }
                Some(k as usize)
            }
            Mode::Mirror => {
                if n == 1 {
                    return Some(0);
                }
                let p = 2 * n_i - 2;
                let mut k = i.rem_euclid(p);
                if k >= n_i {
                    k = p - k;
                }
                Some(k as usize)
            }
        }
    }
}

/// Row-major image: `data[y * w + x]`. Row 0 is the top of the image.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f64>,
}

impl Grid {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h],
        }
    }

    pub fn filled(w: usize, h: usize, v: f64) -> Self {
        Self {
            w,
            h,
            data: vec![v; w * h],
        }
    }

    pub fn from_vec(w: usize, h: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), w * h, "Grid::from_vec: size mismatch");
        Self { w, h, data }
    }

    pub fn from_f32(w: usize, h: usize, data: &[f32]) -> Self {
        Self::from_vec(w, h, data.iter().map(|&v| v as f64).collect())
    }

    pub fn from_fn(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                data.push(f(x, y));
            }
        }
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: f64) {
        self.data[y * self.w + x] = v;
    }

    #[inline]
    pub fn at_mode(&self, x: isize, y: isize, mode: Mode) -> f64 {
        match (mode.index(x, self.w), mode.index(y, self.h)) {
            (Some(xi), Some(yi)) => self.data[yi * self.w + xi],
            _ => 0.0,
        }
    }

    pub fn row(&self, y: usize) -> &[f64] {
        &self.data[y * self.w..(y + 1) * self.w]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [f64] {
        let w = self.w;
        &mut self.data[y * w..(y + 1) * w]
    }

    pub fn map(&self, f: impl Fn(f64) -> f64) -> Self {
        Self {
            w: self.w,
            h: self.h,
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    pub fn zip_map(&self, o: &Grid, f: impl Fn(f64, f64) -> f64) -> Self {
        assert_eq!((self.w, self.h), (o.w, o.h));
        Self {
            w: self.w,
            h: self.h,
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(&a, &b)| f(a, b))
                .collect(),
        }
    }

    pub fn sub(&self, o: &Grid) -> Self {
        self.zip_map(o, |a, b| a - b)
    }

    pub fn add_scalar(&self, v: f64) -> Self {
        self.map(|a| a + v)
    }

    pub fn transpose(&self) -> Self {
        let mut out = Grid::new(self.h, self.w);
        for y in 0..self.h {
            for x in 0..self.w {
                out.data[x * self.h + y] = self.data[y * self.w + x];
            }
        }
        out
    }

    pub fn min(&self) -> f64 {
        self.data.iter().cloned().fold(f64::INFINITY, f64::min)
    }

    pub fn max(&self) -> f64 {
        self.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn mean(&self) -> f64 {
        self.data.iter().sum::<f64>() / self.data.len().max(1) as f64
    }

    /// Sub-image `[x0, x1) × [y0, y1)`.
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        Grid::from_fn(x1 - x0, y1 - y0, |x, y| self.get(x0 + x, y0 + y))
    }

    /// Pad by `n` on every side with the given boundary mode (`np.pad` "edge" = Nearest, "reflect" = Mirror,
    /// "symmetric" = Reflect).
    pub fn pad(&self, n: usize, mode: Mode) -> Self {
        let n_i = n as isize;
        Grid::from_fn(self.w + 2 * n, self.h + 2 * n, |x, y| {
            self.at_mode(x as isize - n_i, y as isize - n_i, mode)
        })
    }
}

/// Boolean image, row-major.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub data: Vec<bool>,
}

impl Mask {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![false; w * h],
        }
    }

    pub fn filled(w: usize, h: usize, v: bool) -> Self {
        Self {
            w,
            h,
            data: vec![v; w * h],
        }
    }

    pub fn from_fn(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> bool) -> Self {
        let mut data = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                data.push(f(x, y));
            }
        }
        Self { w, h, data }
    }

    pub fn from_grid(g: &Grid, f: impl Fn(f64) -> bool) -> Self {
        Self {
            w: g.w,
            h: g.h,
            data: g.data.iter().map(|&v| f(v)).collect(),
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: bool) {
        self.data[y * self.w + x] = v;
    }

    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&b| b).count()
    }

    pub fn and(&self, o: &Mask) -> Mask {
        Mask {
            w: self.w,
            h: self.h,
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(&a, &b)| a && b)
                .collect(),
        }
    }

    pub fn or(&self, o: &Mask) -> Mask {
        Mask {
            w: self.w,
            h: self.h,
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(&a, &b)| a || b)
                .collect(),
        }
    }

    pub fn not(&self) -> Mask {
        Mask {
            w: self.w,
            h: self.h,
            data: self.data.iter().map(|&a| !a).collect(),
        }
    }
}

/// Integer label image (0 = background).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Labels {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u32>,
}

impl Labels {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0; w * h],
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u32 {
        self.data[y * self.w + x]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_match_scipy() {
        // n = 4: abcd = 0123
        let r: Vec<_> = (-4..8)
            .map(|i| Mode::Reflect.index(i, 4).unwrap())
            .collect();
        assert_eq!(r, vec![3, 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, 0]);
        let m: Vec<_> = (-3..7).map(|i| Mode::Mirror.index(i, 4).unwrap()).collect();
        assert_eq!(m, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        let n: Vec<_> = (-2..6)
            .map(|i| Mode::Nearest.index(i, 4).unwrap())
            .collect();
        assert_eq!(n, vec![0, 0, 0, 1, 2, 3, 3, 3]);
        assert_eq!(Mode::Constant.index(-1, 4), None);
    }
}
