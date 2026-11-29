//! Ports of the scikit-image 0.26 functions method B uses: `remove_small_objects`, `skeletonize` (2-D, Zhang's
//! method with skimage's lookup table), `draw.circle_perimeter` (Bresenham), `transform.hough_circle` and
//! `transform.hough_circle_peaks` (with `feature.peak._prominent_peaks` and `label_distant_points`).

use crate::grid::{Grid, Mask};
use crate::ndimage::label::label;
use crate::stats::round_half_even;
use rayon::prelude::*;

/// `remove_small_objects(m, max_size, connectivity=1)`: drop the 4-connected components with ≤ `max_size` pixels.
pub fn remove_small_objects(m: &Mask, max_size: usize) -> Mask {
    if max_size == 0 {
        return m.clone();
    }
    let (lab, n) = label(m, false);
    let mut size = vec![0usize; n + 1];
    for &l in &lab.data {
        size[l as usize] += 1;
    }
    let mut out = m.clone();
    for (o, &l) in out.data.iter_mut().zip(&lab.data) {
        if l != 0 && size[l as usize] <= max_size {
            *o = false;
        }
    }
    out
}

/// skimage's `_fast_skeletonize` lookup table: index = NW + 2N + 4NE + 8E + 16SE + 32S + 64SW + 128W;
/// 1 = removable in the first sub-iteration, 2 = in the second, 3 = in both. (Recovered from skimage 0.26 by
/// matching its output; it reproduces `skeletonize` exactly on random images exercising all 256 patterns.)
const SKEL_LUT: [u8; 256] = [
    0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 1, 1, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 3, 0, 3,
    3, //
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 2,
    2, //
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, //
    2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 2,
    0, //
    0, 0, 3, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, //
    3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, //
    2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, //
    2, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0,
    0, //
];

/// `skimage.morphology.skeletonize(m)` for a 2-D image (Zhang–Suen thinning as skimage implements it).
pub fn skeletonize(m: &Mask) -> Mask {
    let (w, h) = (m.w + 2, m.h + 2);
    let mut sk = vec![0u8; w * h];
    for y in 0..m.h {
        for x in 0..m.w {
            sk[(y + 1) * w + x + 1] = m.data[y * m.w + x] as u8;
        }
    }
    let mut cleaned = sk.clone();
    let mut removed = true;
    while removed {
        removed = false;
        for pass in 0..2 {
            let first = pass == 0;
            for r in 1..h - 1 {
                for c in 1..w - 1 {
                    if sk[r * w + c] == 0 {
                        continue;
                    }
                    let k = sk[(r - 1) * w + c - 1] as usize
                        + 2 * sk[(r - 1) * w + c] as usize
                        + 4 * sk[(r - 1) * w + c + 1] as usize
                        + 8 * sk[r * w + c + 1] as usize
                        + 16 * sk[(r + 1) * w + c + 1] as usize
                        + 32 * sk[(r + 1) * w + c] as usize
                        + 64 * sk[(r + 1) * w + c - 1] as usize
                        + 128 * sk[r * w + c - 1] as usize;
                    let nb = SKEL_LUT[k];
                    if nb == 0 {
                        continue;
                    }
                    if nb == 3 || (nb == 1 && first) || (nb == 2 && !first) {
                        cleaned[r * w + c] = 0;
                        removed = true;
                    }
                }
            }
            sk.copy_from_slice(&cleaned);
        }
    }
    Mask::from_fn(m.w, m.h, |x, y| sk[(y + 1) * w + x + 1] != 0)
}

/// `skimage.draw.circle_perimeter(0, 0, radius)` (Bresenham) → (rows, cols), with skimage's repeated points.
pub fn circle_perimeter(radius: i64) -> (Vec<i64>, Vec<i64>) {
    let (mut rr, mut cc) = (vec![], vec![]);
    let mut r = 0i64;
    let mut c = radius;
    let mut d = 3 - 2 * radius;
    while r <= c {
        rr.extend_from_slice(&[c, -c, c, -c, r, -r, r, -r]);
        cc.extend_from_slice(&[r, r, -r, -r, c, c, -c, -c]);
        if d < 0 {
            d += 4 * r + 6;
        } else {
            d += 4 * (r - c) + 10;
            c -= 1;
        }
        r += 1;
    }
    (rr, cc)
}

/// `skimage.transform.hough_circle(m, radii, normalize, full_output=False)`: one accumulator per radius.
pub fn hough_circle(m: &Mask, radii: &[usize], normalize: bool) -> Vec<Grid> {
    let (w, h) = (m.w as i64, m.h as i64);
    // np.nonzero order (row-major)
    let pts: Vec<(i64, i64)> = (0..m.h)
        .flat_map(|y| {
            (0..m.w)
                .filter(move |&x| m.data[y * m.w + x])
                .map(move |x| (x as i64, y as i64))
        })
        .collect();
    radii
        .par_iter()
        .map(|&rad| {
            let (cy, cx) = circle_perimeter(rad as i64);
            let incr = if normalize {
                1.0 / cx.len() as f64
            } else {
                1.0
            };
            let mut acc = Grid::new(m.w, m.h);
            for &(px, py) in &pts {
                for c in 0..cx.len() {
                    let tx = cx[c] + px;
                    let ty = cy[c] + py;
                    if tx < 0 || tx >= w || ty < 0 || ty >= h {
                        continue;
                    }
                    acc.data[(ty * w + tx) as usize] += incr;
                }
            }
            acc
        })
        .collect()
}

/// `ndimage.maximum_filter1d(img, size=2d+1, axis, mode="constant", cval=0)`.
fn max_filter1d(g: &Grid, d: usize, along_y: bool) -> Grid {
    let mut out = Grid::new(g.w, g.h);
    let (w, h) = (g.w as isize, g.h as isize);
    let d = d as isize;
    for y in 0..h {
        for x in 0..w {
            let mut m = f64::NEG_INFINITY;
            for o in -d..=d {
                let (xx, yy) = if along_y { (x, y + o) } else { (x + o, y) };
                let v = if xx < 0 || yy < 0 || xx >= w || yy >= h {
                    0.0
                } else {
                    g.data[(yy * w + xx) as usize]
                };
                if v > m {
                    m = v;
                }
            }
            out.data[(y * w + x) as usize] = m;
        }
    }
    out
}

/// `skimage.feature.peak._prominent_peaks(img, min_xdistance, min_ydistance, threshold)` → `[(value, x, y)]`.
pub fn prominent_peaks(
    img: &Grid,
    min_xd: usize,
    min_yd: usize,
    threshold: f64,
) -> Vec<(f64, usize, usize)> {
    let (rows, cols) = (img.h as isize, img.w as isize);
    let mut img_max = max_filter1d(&max_filter1d(img, min_yd, true), min_xd, false);
    let mask = Mask::from_fn(img.w, img.h, |x, y| {
        let i = y * img.w + x;
        let v = img.data[i]
            * if img.data[i] == img_max.data[i] {
                1.0
            } else {
                0.0
            };
        v > threshold
    });
    let (lab, n) = label(&mask, true);
    // regionprops: intensity_max over img_max, centroid (row, col)
    let mut imax = vec![f64::NEG_INFINITY; n + 1];
    let mut sr = vec![0.0; n + 1];
    let mut sc = vec![0.0; n + 1];
    let mut cnt = vec![0usize; n + 1];
    for y in 0..img.h {
        for x in 0..img.w {
            let l = lab.data[y * img.w + x] as usize;
            if l == 0 {
                continue;
            }
            let v = img_max.data[y * img.w + x];
            if v > imax[l] {
                imax[l] = v;
            }
            sr[l] += y as f64;
            sc[l] += x as f64;
            cnt[l] += 1;
        }
    }
    // sorted(props, key=intensity_max)[::-1]: stable ascending sort, then reversed
    let mut order: Vec<usize> = (1..=n).collect();
    order.sort_by(|&a, &b| {
        imax[a]
            .partial_cmp(&imax[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.reverse();
    let mut out = vec![];
    for l in order {
        let y = round_half_even(sr[l] / cnt[l] as f64) as isize;
        let x = round_half_even(sc[l] / cnt[l] as f64) as isize;
        let accum = img_max.data[(y * cols + x) as usize];
        if accum > threshold {
            for dy in -(min_yd as isize)..=(min_yd as isize) {
                for dx in -(min_xd as isize)..=(min_xd as isize) {
                    let mut yy = y + dy;
                    let mut xx = x + dx;
                    // skimage: rows strictly inside (0, rows); columns wrap with the row mirrored
                    if !(yy > 0 && yy < rows) {
                        continue;
                    }
                    if xx < 0 {
                        yy = rows - yy;
                        xx += cols;
                    } else if xx >= cols {
                        yy = rows - yy;
                        xx -= cols;
                    }
                    if xx < 0 || xx >= cols {
                        continue;
                    }
                    img_max.data[(yy * cols + xx) as usize] = 0.0;
                }
            }
            out.push((accum, x as usize, y as usize));
        }
    }
    out
}

/// `skimage.transform.hough_circle_peaks(hs, radii, min_xdistance, min_ydistance, threshold,
/// total_num_peaks=..., normalize)` → `[(accum, cx, cy, r)]` in skimage's order (descending accumulator).
///
/// numpy's default `argsort` is not stable (SIMD sort), so the order of equal accumulator values cannot be
/// reproduced; here ties keep the reverse of their concatenation order (a stable ascending sort, reversed).
pub fn hough_circle_peaks(
    hs: &[Grid],
    radii: &[usize],
    min_xd: usize,
    min_yd: usize,
    threshold: f64,
    total_num_peaks: usize,
    normalize: bool,
) -> Vec<(f64, usize, usize, usize)> {
    let per: Vec<Vec<(f64, usize, usize)>> = hs
        .par_iter()
        .map(|h| prominent_peaks(h, min_xd, min_yd, threshold))
        .collect();
    let mut all: Vec<(f64, usize, usize, usize)> = vec![];
    for (p, &r) in per.iter().zip(radii) {
        for &(a, x, y) in p {
            all.push((a, x, y, r));
        }
    }
    let key = |t: &(f64, usize, usize, usize)| if normalize { t.0 / t.3 as f64 } else { t.0 };
    let mut idx: Vec<usize> = (0..all.len()).collect();
    idx.sort_by(|&a, &b| {
        key(&all[a])
            .partial_cmp(&key(&all[b]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.reverse();
    let sorted: Vec<_> = idx.iter().map(|&i| all[i]).collect();
    let tnp = total_num_peaks.min(sorted.len());
    if (min_xd == 1 && min_yd == 1) || sorted.is_empty() {
        return sorted[..tnp].to_vec();
    }
    // label_distant_points
    let n = sorted.len();
    let cell = (min_xd.max(min_yd) + 1) as i64;
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::new();
    for (i, t) in sorted.iter().enumerate() {
        grid.entry((t.1 as i64 / cell, t.2 as i64 / cell))
            .or_default()
            .push(i);
    }
    let mut is_neighbor = vec![false; n];
    let mut n_pts = 0usize;
    for i in 0..n {
        if n_pts >= total_num_peaks {
            is_neighbor[i] = true;
        } else if !is_neighbor[i] {
            let (xi, yi) = (sorted[i].1 as i64, sorted[i].2 as i64);
            for gx in xi / cell - 1..=xi / cell + 1 {
                for gy in yi / cell - 1..=yi / cell + 1 {
                    if let Some(v) = grid.get(&(gx, gy)) {
                        for &ni in v {
                            if ni > i
                                && (sorted[ni].1 as i64 - xi).abs() <= min_xd as i64
                                && (sorted[ni].2 as i64 - yi).abs() <= min_yd as i64
                            {
                                is_neighbor[ni] = true;
                            }
                        }
                    }
                }
            }
            n_pts += 1;
        }
    }
    sorted
        .into_iter()
        .zip(is_neighbor)
        .filter(|(_, nb)| !nb)
        .map(|(t, _)| t)
        .collect()
}
