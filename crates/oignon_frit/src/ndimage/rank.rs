//! Rank and mean filters: `maximum_filter`, `minimum_filter` (square or disk footprint), `uniform_filter`.

use crate::grid::{Grid, Mode};

/// Sliding max (or min) over `[i - left, i + right]` of `src` extended by `mode` (Constant pads with `cval`).
fn slide(
    src: &[f64],
    left: usize,
    right: usize,
    is_max: bool,
    mode: Mode,
    cval: f64,
    out: &mut [f64],
) {
    let n = src.len();
    let len = n + left + right;
    let mut buf = Vec::with_capacity(len);
    for j in 0..len {
        let i = j as isize - left as isize;
        buf.push(match mode.index(i, n) {
            Some(k) => src[k],
            None => cval,
        });
    }
    // monotone deque over buf; window for out[i] is buf[i ..= i + left + right]
    let win = left + right + 1;
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(win);
    let better = |a: f64, b: f64| if is_max { a >= b } else { a <= b };
    for j in 0..len {
        while let Some(&b) = dq.back() {
            if better(buf[j], buf[b]) {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(j);
        if j + 1 >= win {
            let i = j + 1 - win;
            while let Some(&f) = dq.front() {
                if f < i {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            out[i] = buf[*dq.front().unwrap()];
        }
    }
}

fn rows_slide(g: &Grid, left: usize, right: usize, is_max: bool, mode: Mode, cval: f64) -> Grid {
    let mut out = Grid::new(g.w, g.h);
    for y in 0..g.h {
        let w = g.w;
        let (src, dst) = (
            &g.data[y * w..(y + 1) * w],
            &mut out.data[y * w..(y + 1) * w],
        );
        slide(src, left, right, is_max, mode, cval, dst);
    }
    out
}

/// `maximum_filter(g, size)` / `minimum_filter(g, size)` with a square window (scipy's origin: the window is
/// `[i - size/2, i - size/2 + size - 1]`).
pub fn rank_square(g: &Grid, size: usize, is_max: bool, mode: Mode) -> Grid {
    rank_square_cval(g, size, is_max, mode, 0.0)
}

pub fn rank_square_cval(g: &Grid, size: usize, is_max: bool, mode: Mode, cval: f64) -> Grid {
    let left = size / 2;
    let right = size - 1 - left;
    let a = rows_slide(g, left, right, is_max, mode, cval);
    rows_slide(&a.transpose(), left, right, is_max, mode, cval).transpose()
}

pub fn maximum_filter(g: &Grid, size: usize, mode: Mode) -> Grid {
    rank_square(g, size, true, mode)
}

pub fn minimum_filter(g: &Grid, size: usize, mode: Mode) -> Grid {
    rank_square(g, size, false, mode)
}

/// Half-widths of a disk footprint `x² + y² ≤ r² + 1e-9`: `(dy, a)` meaning `dx ∈ [-a, a]` on row `dy`.
pub fn disk_chords(r: f64) -> Vec<(isize, usize)> {
    let h = r.ceil().max(0.0) as isize;
    let r2 = r * r + 1e-9;
    let mut out = vec![];
    for dy in -h..=h {
        let rem = r2 - (dy * dy) as f64;
        if rem < 0.0 {
            continue;
        }
        let mut a = rem.sqrt().floor() as isize;
        while ((a + 1) * (a + 1)) as f64 <= rem {
            a += 1;
        }
        while a > 0 && (a * a) as f64 > rem {
            a -= 1;
        }
        out.push((dy, a as usize));
    }
    out
}

/// Max/min over a disk footprint of radius `r` (flat, symmetric), i.e. `maximum_filter(footprint=disk)`,
/// `grey_dilation` / `grey_erosion` with a disk.
pub fn rank_disk(g: &Grid, r: f64, is_max: bool, mode: Mode) -> Grid {
    rank_chords(g, &disk_chords(r), is_max, mode, 0.0)
}

/// Max/min over a footprint given as horizontal chords (dy, half-width).
pub fn rank_chords(
    g: &Grid,
    chords: &[(isize, usize)],
    is_max: bool,
    mode: Mode,
    cval: f64,
) -> Grid {
    let mut widths: Vec<usize> = chords.iter().map(|c| c.1).collect();
    widths.sort_unstable();
    widths.dedup();
    let per_width: Vec<(usize, Grid)> = widths
        .iter()
        .map(|&a| (a, rows_slide(g, a, a, is_max, mode, cval)))
        .collect();
    let init = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut out = Grid::filled(g.w, g.h, init);
    for &(dy, a) in chords {
        let src = &per_width.iter().find(|p| p.0 == a).unwrap().1;
        for y in 0..g.h {
            let yy = y as isize + dy;
            let w = g.w;
            match mode.index(yy, g.h) {
                Some(sy) => {
                    let s = &src.data[sy * w..(sy + 1) * w];
                    let o = &mut out.data[y * w..(y + 1) * w];
                    for (ov, &sv) in o.iter_mut().zip(s) {
                        if (is_max && sv > *ov) || (!is_max && sv < *ov) {
                            *ov = sv;
                        }
                    }
                }
                None => {
                    let o = &mut out.data[y * w..(y + 1) * w];
                    for ov in o.iter_mut() {
                        if (is_max && cval > *ov) || (!is_max && cval < *ov) {
                            *ov = cval;
                        }
                    }
                }
            }
        }
    }
    out
}

/// `uniform_filter1d` along x (axis 1) with scipy's origin.
pub fn uniform_filter1d_x(g: &Grid, size: usize, mode: Mode) -> Grid {
    let left = size / 2;
    let mut out = Grid::new(g.w, g.h);
    let n = g.w;
    for y in 0..g.h {
        let row = g.row(y);
        let ext: Vec<f64> = (0..n + size)
            .map(|j| {
                let i = j as isize - left as isize;
                mode.index(i, n).map(|k| row[k]).unwrap_or(0.0)
            })
            .collect();
        // prefix sums
        let mut pre = vec![0.0; ext.len() + 1];
        for (j, v) in ext.iter().enumerate() {
            pre[j + 1] = pre[j] + v;
        }
        let o = out.row_mut(y);
        for (i, ov) in o.iter_mut().enumerate() {
            *ov = (pre[i + size] - pre[i]) / size as f64;
        }
    }
    out
}

/// `uniform_filter(g, size, mode)` (both axes).
pub fn uniform_filter(g: &Grid, size: usize, mode: Mode) -> Grid {
    let a = uniform_filter1d_x(&g.transpose(), size, mode).transpose();
    uniform_filter1d_x(&a, size, mode)
}

/// Local maxima `g == maximum_filter(g, size)` as a mask.
pub fn is_local_max(g: &Grid, size: usize, mode: Mode) -> Vec<bool> {
    let m = maximum_filter(g, size, mode);
    g.data.iter().zip(&m.data).map(|(a, b)| a == b).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_and_square_agree_with_brute_force() {
        let g = Grid::from_fn(13, 11, |x, y| {
            ((x * 7 + y * 13) % 17) as f64 - (x as f64 * 0.1)
        });
        let r = 2.6;
        let d = rank_disk(&g, r, true, Mode::Nearest);
        for y in 0..g.h {
            for x in 0..g.w {
                let mut m = f64::NEG_INFINITY;
                for dy in -3isize..=3 {
                    for dx in -3isize..=3 {
                        if ((dx * dx + dy * dy) as f64) <= r * r + 1e-9 {
                            m = m.max(g.at_mode(x as isize + dx, y as isize + dy, Mode::Nearest));
                        }
                    }
                }
                assert_eq!(d.get(x, y), m);
            }
        }
        let s = rank_square(&g, 4, false, Mode::Nearest);
        for y in 0..g.h {
            for x in 0..g.w {
                let mut m = f64::INFINITY;
                for dy in -2isize..=1 {
                    for dx in -2isize..=1 {
                        m = m.min(g.at_mode(x as isize + dx, y as isize + dy, Mode::Nearest));
                    }
                }
                assert_eq!(s.get(x, y), m);
            }
        }
    }

    #[test]
    fn uniform_mean() {
        let g = Grid::from_fn(5, 1, |x, _| x as f64);
        let u = uniform_filter1d_x(&g, 3, Mode::Nearest);
        assert_eq!(u.data, vec![1.0 / 3.0, 1.0, 2.0, 3.0, 11.0 / 3.0]);
    }
}
