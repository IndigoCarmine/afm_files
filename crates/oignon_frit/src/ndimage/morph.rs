//! Grey and binary morphology.

use super::rank::{rank_chords, rank_disk};
use crate::grid::{Grid, Mask, Mode};

/// `grey_erosion(g, footprint=disk(r), mode)`.
pub fn grey_erosion_disk(g: &Grid, r: f64, mode: Mode) -> Grid {
    rank_disk(g, r, false, mode)
}

/// `grey_dilation(g, footprint=disk(r), mode)`.
pub fn grey_dilation_disk(g: &Grid, r: f64, mode: Mode) -> Grid {
    rank_disk(g, r, true, mode)
}

/// `grey_opening(g, footprint=disk(r), mode)` = dilation of the erosion.
pub fn grey_opening_disk(g: &Grid, r: f64, mode: Mode) -> Grid {
    grey_dilation_disk(&grey_erosion_disk(g, r, mode), r, mode)
}

/// `grey_closing(g, footprint=disk(r), mode)` = erosion of the dilation.
pub fn grey_closing_disk(g: &Grid, r: f64, mode: Mode) -> Grid {
    grey_erosion_disk(&grey_dilation_disk(g, r, mode), r, mode)
}

/// Grey opening/closing with an arbitrary flat footprint given as chords.
pub fn grey_opening_chords(g: &Grid, chords: &[(isize, usize)], mode: Mode) -> Grid {
    rank_chords(
        &rank_chords(g, chords, false, mode, 0.0),
        chords,
        true,
        mode,
        0.0,
    )
}

/// `grey_erosion(z, footprint=isfinite(T), structure=-T, mode)` for a non-flat structuring element `t`
/// (centred, odd size; `+inf` entries are outside the footprint): `out = min_o (z[p + o] + t[o])`.
pub fn grey_erosion_nonflat(z: &Grid, t: &Grid, mode: Mode) -> Grid {
    let (cx, cy) = ((t.w / 2) as isize, (t.h / 2) as isize);
    let mut offs = vec![];
    for y in 0..t.h {
        for x in 0..t.w {
            let v = t.get(x, y);
            if v.is_finite() {
                offs.push((x as isize - cx, y as isize - cy, v));
            }
        }
    }
    Grid::from_fn(z.w, z.h, |x, y| {
        let mut m = f64::INFINITY;
        for &(dx, dy, v) in &offs {
            let s = z.at_mode(x as isize + dx, y as isize + dy, mode) + v;
            if s < m {
                m = s;
            }
        }
        m
    })
}

/// A binary structuring element as offsets.
pub fn cross_offsets() -> Vec<(isize, isize)> {
    vec![(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
}

pub fn square3_offsets() -> Vec<(isize, isize)> {
    let mut v = vec![];
    for dy in -1..=1 {
        for dx in -1..=1 {
            v.push((dx, dy));
        }
    }
    v
}

/// `binary_dilation(m, structure, iterations, border_value=0)` for a symmetric structure given as `(dx, dy)`.
pub fn binary_dilation(m: &Mask, offsets: &[(isize, isize)], iterations: usize) -> Mask {
    let mut cur = m.clone();
    for _ in 0..iterations {
        let mut out = Mask::new(m.w, m.h);
        for y in 0..m.h {
            for x in 0..m.w {
                if !cur.get(x, y) {
                    continue;
                }
                for &(dx, dy) in offsets {
                    let xx = x as isize + dx;
                    let yy = y as isize + dy;
                    if xx >= 0 && yy >= 0 && (xx as usize) < m.w && (yy as usize) < m.h {
                        out.set(xx as usize, yy as usize, true);
                    }
                }
            }
        }
        cur = out;
    }
    cur
}

/// `binary_opening(m, structure=np.ones((1, run)))`: the union of every horizontal run of `run` pixels lying
/// wholly inside `m` (and inside the image).
pub fn binary_opening_hline(m: &Mask, run: usize) -> Mask {
    let mut out = Mask::new(m.w, m.h);
    if run == 0 || run > m.w {
        return out;
    }
    for y in 0..m.h {
        let mut len = 0usize;
        for x in 0..m.w {
            if m.get(x, y) {
                len += 1;
            } else {
                len = 0;
            }
            if len >= run {
                for k in x + 1 - run..=x {
                    out.set(k, y, true);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_keeps_long_runs() {
        let mut m = Mask::new(10, 2);
        for x in 1..6 {
            m.set(x, 0, true);
        }
        for x in 0..3 {
            m.set(x, 1, true);
        }
        let o = binary_opening_hline(&m, 4);
        assert_eq!(o.count(), 5);
        assert!(!o.get(0, 1));
    }
}
