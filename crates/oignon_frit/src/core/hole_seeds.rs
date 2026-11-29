//! Hole seeds (h-minima + open seeds) and the watershed basins (c.py `hole_seeds`).

use crate::grid::{Grid, Labels, Mask, Mode};
use crate::ndimage::gaussian::gaussian_filter;
use crate::ndimage::label::{find_objects, label};
use crate::ndimage::morph::{binary_dilation, square3_offsets};
use crate::ndimage::rank::minimum_filter;
use crate::ndimage::watershed::{h_minima, watershed};
use crate::stats::round_half_even;

#[derive(Clone, Debug)]
pub struct Seed {
    /// basin label
    pub label: u32,
    pub x: f64,
    pub y: f64,
    /// pixels in the bottom (h-minimum region)
    pub area: usize,
}

/// `(seeds, basin labels)`. Every valley of depth ≥ `h` becomes a marker; valleys with a bottom larger than
/// `max_area` px² are markers but not seeds. With `r_min > 0` the local minima of a slightly blurred image
/// (window `2·round(r_min)+1`) not near an h-minimum are added as markers too.
pub fn hole_seeds(zs: &Grid, h: f64, max_area: f64, r_min: f64) -> (Vec<Seed>, Labels) {
    let mut mins = h_minima(zs, h);
    if r_min > 0.0 {
        let zb = gaussian_filter(zs, (0.4 * r_min).max(0.6), Mode::Nearest);
        let w = 2 * round_half_even(r_min) as usize + 1;
        let mf = minimum_filter(&zb, w, Mode::Nearest);
        let near = binary_dilation(&mins, &square3_offsets(), 2);
        let loc = Mask {
            w: zs.w,
            h: zs.h,
            data: zb.data.iter().zip(&mf.data).map(|(a, b)| a == b).collect(),
        };
        mins = mins.or(&loc.and(&near.not()));
    }
    let (markers, n) = label(&mins, true);
    let labels = watershed(zs, &markers);
    let mut seeds = vec![];
    if n == 0 {
        return (seeds, labels);
    }
    for (k0, bb) in find_objects(&markers, n).into_iter().enumerate() {
        let Some(bb) = bb else { continue };
        let k = (k0 + 1) as u32;
        let mut area = 0usize;
        let mut zmax = f64::NEG_INFINITY;
        for y in bb.y0..bb.y1 {
            for x in bb.x0..bb.x1 {
                if markers.get(x, y) == k {
                    area += 1;
                    zmax = zmax.max(zs.get(x, y));
                }
            }
        }
        if area as f64 > max_area {
            continue;
        }
        let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for y in bb.y0..bb.y1 {
            for x in bb.x0..bb.x1 {
                if markers.get(x, y) == k {
                    let wv = zmax - zs.get(x, y) + 1e-3 * h;
                    sw += wv;
                    sx += wv * x as f64;
                    sy += wv * y as f64;
                }
            }
        }
        seeds.push(Seed {
            label: k,
            x: sx / sw,
            y: sy / sw,
            area,
        });
    }
    (seeds, labels)
}
