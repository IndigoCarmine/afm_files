//! The mutual judgement of the rings that passed the individual checks (c.py / h.py `_detect_core` second
//! half, f.py `_finalize`): duplicates, gaps between rings, composites of small rings, rim-height bounds.
//!
//! The rings are given as [`PfItem`]s (centre, radii, score, rim height, crest points); the caller keeps its own
//! ring structs and maps the returned indices back.

use crate::spatial::PointIndex;
use crate::stats::median;

/// One ring as the post-filter sees it. Lengths in px.
#[derive(Clone, Debug, Default)]
pub struct PfItem {
    pub x: f64,
    pub y: f64,
    /// centre-line radius (`d_center_nm / 2 / nm_per_px`)
    pub r: f64,
    /// outer radius (`d_outer_nm` or `d_center_nm`, / 2 / nm_per_px)
    pub r_out: f64,
    pub score: f64,
    pub rim_height_nm: f64,
    /// valid ridge points (x, y) of the circle fit
    pub crest: (Vec<f64>, Vec<f64>),
}

/// Parameters of the post-filter (the method's `RingParams` fields it reads, and `r_max` in px).
#[derive(Clone, Copy, Debug)]
pub struct PostParams {
    pub r_max: f64,
    /// upper bound of the rim height; `None` = 3 × the median of the kept rings (when ≥ 5)
    pub max_rim_height_nm: Option<f64>,
    /// lower bound = this × the median rim height of the kept rings (when ≥ 5)
    pub min_rim_height_frac: f64,
}

/// Result: kept indices sorted by `(y, x)`, rejected indices with their reasons (in the order Python appends
/// them), warnings.
#[derive(Clone, Debug, Default)]
pub struct PostOutcome {
    pub kept: Vec<usize>,
    pub rejected: Vec<(usize, String)>,
    pub warnings: Vec<String>,
}

fn index_of(items: &[PfItem], ids: &[usize], cell: f64) -> PointIndex {
    PointIndex::new(
        ids.iter().map(|&i| (items[i].x, items[i].y)).collect(),
        cell,
    )
}

/// Fraction of `g`'s crest points that lie on the crest circle of each neighbour `k` (in `others`), for the
/// neighbours passing the size filters (c.py `on_rims`).
fn on_rims(
    items: &[PfItem],
    g: usize,
    others: &[usize],
    size_max: Option<f64>,
    size_min: Option<f64>,
) -> Vec<f64> {
    let gi = &items[g];
    let (px, py) = (&gi.crest.0, &gi.crest.1);
    if px.is_empty() {
        return vec![];
    }
    let rg = gi.r;
    let mut out = vec![];
    for &k in others {
        let ki = &items[k];
        let rk = ki.r;
        if k == g || size_max.is_some_and(|s| rk > s * rg) || size_min.is_some_and(|s| rg >= s * rk)
        {
            continue;
        }
        let dist = (gi.x - ki.x).hypot(gi.y - ki.y);
        if dist < 0.5 * rg.max(rk) || dist > rk + 2.0 * rg + 2.0 {
            continue;
        }
        let tol = (0.15 * rk).max(0.6);
        let n_on = px
            .iter()
            .zip(py)
            .filter(|(x, y)| ((*x - ki.x).hypot(*y - ki.y) - rk).abs() < tol)
            .count();
        out.push(n_on as f64 / px.len() as f64);
    }
    out
}

/// Neighbours of `g` among `ids` (through `idx`, built on `ids`) within `d`.
fn near(items: &[PfItem], idx: &PointIndex, ids: &[usize], g: usize, d: f64) -> Vec<usize> {
    idx.ball(items[g].x, items[g].y, d)
        .into_iter()
        .map(|j| ids[j])
        .collect()
}

/// The post-filter. `items` are the rings accepted individually, in the order they were accepted.
pub fn post_filter(items: &[PfItem], p: &PostParams) -> PostOutcome {
    let r_max = p.r_max;
    let mut rejected: Vec<(usize, String)> = vec![];
    let mut warnings = vec![];
    // duplicates, by decreasing score
    let mut accepted: Vec<usize> = (0..items.len()).collect();
    accepted.sort_by(|&a, &b| {
        items[b]
            .score
            .partial_cmp(&items[a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let cell = r_max.max(1.0);
    let idx = index_of(items, &accepted, cell);
    let mut is_kept = vec![false; items.len()];
    let mut kept: Vec<usize> = vec![];
    for &g in &accepted {
        let gi = &items[g];
        let dup = near(items, &idx, &accepted, g, 0.8 * r_max + 1.0)
            .into_iter()
            .any(|k| {
                is_kept[k]
                    && (gi.x - items[k].x).hypot(gi.y - items[k].y) < 0.8 * gi.r.max(items[k].r)
            });
        if dup {
            rejected.push((g, "重複".to_string()));
        } else {
            kept.push(g);
            is_kept[g] = true;
        }
    }

    // gaps between three rings: crest made of long arcs of ≥ 2 larger confirmed rings
    let idx = index_of(items, &kept, cell);
    let mut confirmed = vec![false; items.len()];
    let mut gap = vec![];
    for &g in &kept {
        let rg = items[g].r;
        let others: Vec<usize> = near(items, &idx, &kept, g, r_max * 1.05 + 2.0 * rg + 2.0)
            .into_iter()
            .filter(|&k| confirmed[k])
            .collect();
        let arcs: Vec<f64> = on_rims(items, g, &others, None, Some(0.85))
            .into_iter()
            .filter(|&f| f >= 0.22)
            .collect();
        if arcs.len() >= 2 && arcs.iter().sum::<f64>() >= 0.5 {
            gap.push(g);
        } else {
            confirmed[g] = true;
        }
    }
    if !gap.is_empty() {
        kept.retain(|g| !gap.contains(g));
        rejected.extend(
            gap.iter()
                .map(|&g| (g, "隙間(稜線が周りのリングのリム)".to_string())),
        );
    }

    // a space surrounded by small rings (a large false annulus)
    let idx = index_of(items, &kept, cell);
    let mut composite = vec![];
    for &g in &kept {
        let gi = &items[g];
        let big_r = gi.r;
        let n_small = near(items, &idx, &kept, g, big_r + 1.05 * r_max)
            .into_iter()
            .filter(|&k| {
                let ki = &items[k];
                k != g
                    && ki.r < 0.7 * big_r
                    && (gi.x - ki.x).hypot(gi.y - ki.y) < big_r + ki.r_out.max(ki.r + 1.0)
            })
            .count();
        let others = near(items, &idx, &kept, g, r_max * 1.05 + 2.0 * big_r + 2.0);
        if n_small >= 3
            || on_rims(items, g, &others, Some(0.7), None)
                .iter()
                .sum::<f64>()
                >= 0.5
        {
            composite.push(g);
        }
    }
    if !composite.is_empty() {
        kept.retain(|g| !composite.contains(g));
        rejected.extend(
            composite
                .iter()
                .map(|&g| (g, "小さいリングの集まり".to_string())),
        );
    }

    // rim height bounds
    let mut hmax = p.max_rim_height_nm;
    if kept.len() >= 5 {
        let hs: Vec<f64> = kept.iter().map(|&g| items[g].rim_height_nm).collect();
        let h_med = median(&hs);
        if hmax.is_none() {
            hmax = Some(3.0 * h_med);
        }
        let hmin = p.min_rim_height_frac * h_med;
        let too_low: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&g| items[g].rim_height_nm < hmin)
            .collect();
        kept.retain(|&g| items[g].rim_height_nm >= hmin);
        let why = format!("リムが低すぎる (< {} nm、雑音とみなす)", fmt_g(hmin, 3));
        rejected.extend(too_low.into_iter().map(|g| (g, why.clone())));
    }
    if let Some(hmax) = hmax {
        let too_high: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&g| items[g].rim_height_nm > hmax)
            .collect();
        kept.retain(|&g| items[g].rim_height_nm <= hmax);
        let why = format!("リムが高すぎる (> {} nm、凝集塊とみなす)", fmt_g(hmax, 3));
        rejected.extend(too_high.into_iter().map(|g| (g, why.clone())));
    }

    if !kept.is_empty() {
        let ds: Vec<f64> = kept.iter().map(|&g| 2.0 * items[g].r).collect();
        let med_px = median(&ds);
        if med_px < 4.0 {
            warnings.push(format!(
                "リムの直径が {med_px:.1} px しかない: 画素が粗く直径の誤差が大きい"
            ));
        }
    }
    kept.sort_by(|&a, &b| {
        (items[a].y, items[a].x)
            .partial_cmp(&(items[b].y, items[b].x))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    PostOutcome {
        kept,
        rejected,
        warnings,
    }
}

/// Python's `format(x, ".{prec}g")`.
pub fn fmt_g(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    let p = prec.max(1);
    let e_str = format!("{:.*e}", p - 1, x);
    let (mant, exp) = e_str.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if exp < -4 || exp >= p as i32 {
        let mant = strip_zeros(mant);
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        let dec = (p as i32 - 1 - exp).max(0) as usize;
        strip_zeros(&format!("{x:.dec$}"))
    }
}

fn strip_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::fmt_g;

    #[test]
    fn g_format_like_python() {
        assert_eq!(fmt_g(1.953125, 3), "1.95");
        assert_eq!(fmt_g(12.0, 3), "12");
        assert_eq!(fmt_g(0.000123456, 3), "0.000123");
        assert_eq!(fmt_g(1234.5, 3), "1.23e+03");
        assert_eq!(fmt_g(0.1, 3), "0.1");
        assert_eq!(fmt_g(99.96, 3), "100");
    }
}
