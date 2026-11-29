//! Connected components (`ndimage.label`) and bounding boxes (`ndimage.find_objects`).

use crate::grid::{Labels, Mask};

/// Bounding box `[x0, x1) × [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BBox {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

fn find(p: &mut [u32], mut a: u32) -> u32 {
    while p[a as usize] != a {
        p[a as usize] = p[p[a as usize] as usize];
        a = p[a as usize];
    }
    a
}

/// Label the true pixels of `m`. `eight = true` uses the 3×3 structure, else the cross.
/// Labels are numbered 1.. in raster order of first appearance, as scipy does. Returns (labels, count).
pub fn label(m: &Mask, eight: bool) -> (Labels, usize) {
    let (w, h) = (m.w, m.h);
    let mut lab = Labels::new(w, h);
    let mut parent: Vec<u32> = vec![0];
    for y in 0..h {
        for x in 0..w {
            if !m.get(x, y) {
                continue;
            }
            let mut neigh = [0u32; 4];
            let mut k = 0;
            if x > 0 && lab.data[y * w + x - 1] != 0 {
                neigh[k] = lab.data[y * w + x - 1];
                k += 1;
            }
            if y > 0 {
                if lab.data[(y - 1) * w + x] != 0 {
                    neigh[k] = lab.data[(y - 1) * w + x];
                    k += 1;
                }
                if eight {
                    if x > 0 && lab.data[(y - 1) * w + x - 1] != 0 {
                        neigh[k] = lab.data[(y - 1) * w + x - 1];
                        k += 1;
                    }
                    if x + 1 < w && lab.data[(y - 1) * w + x + 1] != 0 {
                        neigh[k] = lab.data[(y - 1) * w + x + 1];
                        k += 1;
                    }
                }
            }
            if k == 0 {
                let id = parent.len() as u32;
                parent.push(id);
                lab.data[y * w + x] = id;
            } else {
                let mut root = find(&mut parent, neigh[0]);
                for &n in &neigh[1..k] {
                    let r = find(&mut parent, n);
                    if r != root {
                        let (a, b) = if r < root { (r, root) } else { (root, r) };
                        parent[b as usize] = a;
                        root = a;
                    }
                }
                lab.data[y * w + x] = root;
            }
        }
    }
    // relabel consecutively in raster order of first appearance
    let mut map = vec![0u32; parent.len()];
    let mut next = 0u32;
    for v in lab.data.iter_mut() {
        if *v == 0 {
            continue;
        }
        let r = find(&mut parent, *v);
        if map[r as usize] == 0 {
            next += 1;
            map[r as usize] = next;
        }
        *v = map[r as usize];
    }
    (lab, next as usize)
}

/// `ndimage.find_objects`: bounding box of each label 1..=n (`None` if absent).
pub fn find_objects(lab: &Labels, n: usize) -> Vec<Option<BBox>> {
    let mut out: Vec<Option<BBox>> = vec![None; n];
    for y in 0..lab.h {
        for x in 0..lab.w {
            let v = lab.data[y * lab.w + x] as usize;
            if v == 0 || v > n {
                continue;
            }
            let b = out[v - 1].get_or_insert(BBox {
                x0: x,
                y0: y,
                x1: x + 1,
                y1: y + 1,
            });
            b.x0 = b.x0.min(x);
            b.y0 = b.y0.min(y);
            b.x1 = b.x1.max(x + 1);
            b.y1 = b.y1.max(y + 1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_connectivity() {
        let mut m = Mask::new(4, 4);
        m.set(0, 0, true);
        m.set(1, 1, true);
        m.set(3, 0, true);
        m.set(2, 1, true);
        let (_, n4) = label(&m, false);
        assert_eq!(n4, 3); // (1,1)-(2,1) touch horizontally
        let (l8, n8) = label(&m, true);
        assert_eq!(n8, 1);
        assert_eq!(l8.get(3, 0), 1);
        let b = find_objects(&l8, n8);
        assert_eq!(
            b[0],
            Some(BBox {
                x0: 0,
                y0: 0,
                x1: 4,
                y1: 2
            })
        );
    }
}
