//! Candidates from the circle Hough transform of the skeletonised ridges (`b.py _hough_candidates`).

use super::skimage::{hough_circle, hough_circle_peaks};
use super::Params;
use crate::grid::{Grid, Mask, Mode};
use crate::ndimage::spline::linear_at;
use crate::stats::round_half_even;
use std::collections::HashMap;

/// One Hough candidate (pixels): vote fraction, centre, radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoughCand {
    pub acc: f64,
    pub x: f64,
    pub y: f64,
    pub r: f64,
}

/// `_hough_candidates(skel, r_min_px, r_max_px, p, smooth, sigma)`.
///
/// Peaks of the circle Hough transform (vote fraction ≥ `hough_threshold`, ranked by fraction·√(r/r_min)),
/// optionally prescreened on `smooth` (rim mean above the centre by `prescreen_k`·σ on 24 points, and
/// `prescreen_frac` of the points above half of that), then thinned greedily: a candidate closer than
/// max(1.5, 0.5·min radius) px to a kept one is dropped.
pub fn hough_candidates(
    skel: &Mask,
    r_min_px: f64,
    r_max_px: f64,
    p: &Params,
    smooth: Option<&Grid>,
    sigma: f64,
) -> Vec<HoughCand> {
    let r0 = 2usize.max(r_min_px.floor() as usize);
    let r1 = 3usize.max(r_max_px.ceil() as usize);
    let radii: Vec<usize> = (r0..=r1).collect();
    let hs = hough_circle(skel, &radii, true);
    let wgt: Vec<f64> = radii
        .iter()
        .map(|&r| (r as f64 / radii[0] as f64).sqrt())
        .collect();
    let hw: Vec<Grid> = hs
        .iter()
        .zip(&wgt)
        .map(|(h, &wg)| h.map(|v| if v >= p.hough_threshold { v * wg } else { 0.0 }))
        .collect();
    let sep = 2usize.max(round_half_even(p.min_sep_frac * r_min_px.max(2.0)) as usize);
    let peaks = hough_circle_peaks(&hw, &radii, sep, sep, 1e-9, 50 * p.max_candidates, false);
    let mut c: Vec<HoughCand> = peaks
        .iter()
        .map(|&(a, x, y, r)| HoughCand {
            acc: a / (r as f64 / radii[0] as f64).sqrt(),
            x: x as f64,
            y: y as f64,
            r: r as f64,
        })
        .collect();
    if let Some(sm) = smooth {
        if !c.is_empty() {
            let step = std::f64::consts::TAU / 24.0;
            let th: Vec<f64> = (0..24).map(|i| i as f64 * step).collect();
            c.retain(|k| {
                let cen = linear_at(sm, k.x, k.y, Mode::Nearest);
                let mut ok = false;
                for dr in [0.0, 0.5] {
                    let rim: Vec<f64> = th
                        .iter()
                        .map(|t| {
                            linear_at(
                                sm,
                                k.x + (k.r + dr) * t.cos(),
                                k.y + (k.r + dr) * t.sin(),
                                Mode::Nearest,
                            )
                        })
                        .collect();
                    let dip = rim.iter().sum::<f64>() / 24.0 - cen;
                    let frac = rim.iter().filter(|&&v| v - cen > 0.5 * dip).count() as f64 / 24.0;
                    ok |= dip > p.prescreen_k * sigma && frac >= p.prescreen_frac;
                }
                ok
            });
        }
    }
    // greedy thinning in rank order (the Hough order)
    let cell = 2f64.max(r_max_px);
    let mut kept: Vec<usize> = vec![];
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..c.len() {
        let (gx, gy) = (
            (c[i].x / cell).floor() as i64,
            (c[i].y / cell).floor() as i64,
        );
        let mut ok = true;
        'outer: for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(v) = grid.get(&(gx + dx, gy + dy)) {
                    for &j in v {
                        if (c[i].x - c[j].x).hypot(c[i].y - c[j].y)
                            < 1.5f64.max(0.5 * c[i].r.min(c[j].r))
                        {
                            ok = false;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if ok {
            kept.push(i);
            grid.entry((gx, gy)).or_default().push(i);
            if kept.len() >= p.max_candidates {
                break;
            }
        }
    }
    kept.into_iter().map(|i| c[i]).collect()
}
