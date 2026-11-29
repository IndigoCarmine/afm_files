//! Marker watershed (`skimage.segmentation.watershed`, connectivity 1) and `skimage.morphology.h_minima`.

use crate::grid::{Grid, Labels, Mask};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

#[derive(PartialEq)]
struct Elem {
    value: f64,
    age: u64,
    index: usize,
}

impl Eq for Elem {}

impl Ord for Elem {
    fn cmp(&self, o: &Self) -> Ordering {
        // BinaryHeap is a max-heap: invert so the smallest (value, age) pops first
        o.value
            .partial_cmp(&self.value)
            .unwrap_or(Ordering::Equal)
            .then_with(|| o.age.cmp(&self.age))
            .then_with(|| o.index.cmp(&self.index))
    }
}

impl PartialOrd for Elem {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// `watershed(image, markers)` with the 4-neighbourhood, no mask, no compactness.
pub fn watershed(image: &Grid, markers: &Labels) -> Labels {
    let (w, h) = (image.w, image.h);
    let mut out = markers.clone();
    let mut heap = BinaryHeap::new();
    for (i, &m) in markers.data.iter().enumerate() {
        if m != 0 {
            heap.push(Elem {
                value: image.data[i],
                age: 0,
                index: i,
            });
        }
    }
    let mut age = 0u64;
    while let Some(e) = heap.pop() {
        let (x, y) = (e.index % w, e.index / w);
        let lab = out.data[e.index];
        let mut visit = |n: usize, heap: &mut BinaryHeap<Elem>, out: &mut Labels| {
            if out.data[n] != 0 {
                return;
            }
            age += 1;
            out.data[n] = lab;
            heap.push(Elem {
                value: image.data[n],
                age,
                index: n,
            });
        };
        if y > 0 {
            visit(e.index - w, &mut heap, &mut out);
        }
        if x > 0 {
            visit(e.index - 1, &mut heap, &mut out);
        }
        if x + 1 < w {
            visit(e.index + 1, &mut heap, &mut out);
        }
        if y + 1 < h {
            visit(e.index + w, &mut heap, &mut out);
        }
    }
    out
}

/// Morphological reconstruction by dilation of `marker` under `mask` (`marker <= mask`), 8-neighbourhood.
/// Vincent's hybrid algorithm.
pub fn reconstruct_dilation(marker: &Grid, mask: &Grid) -> Grid {
    let (w, h) = (marker.w, marker.h);
    let mut m = marker.zip_map(mask, f64::min);
    let idx = |x: usize, y: usize| y * w + x;
    // forward raster scan: N+ = already visited neighbours (up-left, up, up-right, left)
    for y in 0..h {
        for x in 0..w {
            let mut v = m.data[idx(x, y)];
            if x > 0 {
                v = v.max(m.data[idx(x - 1, y)]);
            }
            if y > 0 {
                v = v.max(m.data[idx(x, y - 1)]);
                if x > 0 {
                    v = v.max(m.data[idx(x - 1, y - 1)]);
                }
                if x + 1 < w {
                    v = v.max(m.data[idx(x + 1, y - 1)]);
                }
            }
            m.data[idx(x, y)] = v.min(mask.data[idx(x, y)]);
        }
    }
    let mut q = VecDeque::new();
    let nminus = |x: usize, y: usize| -> Vec<(usize, usize)> {
        let mut v = Vec::with_capacity(4);
        if x + 1 < w {
            v.push((x + 1, y));
        }
        if y + 1 < h {
            v.push((x, y + 1));
            if x > 0 {
                v.push((x - 1, y + 1));
            }
            if x + 1 < w {
                v.push((x + 1, y + 1));
            }
        }
        v
    };
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let mut v = m.data[idx(x, y)];
            for (nx, ny) in nminus(x, y) {
                v = v.max(m.data[idx(nx, ny)]);
            }
            let v = v.min(mask.data[idx(x, y)]);
            m.data[idx(x, y)] = v;
            for (nx, ny) in nminus(x, y) {
                let q_v = m.data[idx(nx, ny)];
                if q_v < v && q_v < mask.data[idx(nx, ny)] {
                    q.push_back(idx(x, y));
                    break;
                }
            }
        }
    }
    while let Some(p) = q.pop_front() {
        let (x, y) = ((p % w) as isize, (p / w) as isize);
        let vp = m.data[p];
        for dy in -1..=1isize {
            for dx in -1..=1isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let n = ny as usize * w + nx as usize;
                let vq = m.data[n];
                let mq = mask.data[n];
                if vq < vp && mq != vq {
                    m.data[n] = vp.min(mq);
                    q.push_back(n);
                }
            }
        }
    }
    m
}

/// `skimage.morphology.h_minima(image, h)` for float images (footprint 3×3).
pub fn h_minima(image: &Grid, h: f64) -> Mask {
    let res = 2.0 * f64::EPSILON.max(1e-15);
    // skimage: shifted = image + h + 2*resolution*|image|; reconstruction by erosion(shifted, image)
    // = -reconstruction_by_dilation(-shifted, -image)
    let neg_seed = image.map(|v| -(v + h + res * v.abs()));
    let neg_mask = image.map(|v| -v);
    let rec = reconstruct_dilation(&neg_seed, &neg_mask);
    Mask {
        w: image.w,
        h: image.h,
        data: rec
            .data
            .iter()
            .zip(&image.data)
            .map(|(r, z)| (-r - z) >= h)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_basins() {
        // two valleys separated by a ridge at x = 4
        let g = Grid::from_fn(9, 3, |x, _| {
            [5.0, 2.0, 1.0, 3.0, 9.0, 3.0, 0.5, 2.0, 5.0][x]
        });
        let mut mk = Labels::new(9, 3);
        mk.data[9 + 2] = 1;
        mk.data[9 + 6] = 2;
        let l = watershed(&g, &mk);
        assert_eq!(l.get(0, 0), 1);
        assert_eq!(l.get(3, 2), 1);
        assert_eq!(l.get(5, 0), 2);
        assert_eq!(l.get(8, 2), 2);
        let hm = h_minima(&g, 1.0);
        assert!(hm.get(2, 1) && hm.get(6, 1));
        assert!(!hm.get(4, 1) && !hm.get(0, 1));
        // depth 2.5 only the deeper valley (bottom 0.5, spill at 9 > both): both are deep
        let hm = h_minima(&g, 8.6);
        assert!(!hm.get(2, 1) && hm.get(6, 1));
    }
}
