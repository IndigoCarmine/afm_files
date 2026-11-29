//! Neighbour queries over 2-D points (stands in for `scipy.spatial.cKDTree`).

use std::collections::HashMap;

pub struct PointIndex {
    pts: Vec<(f64, f64)>,
    cell: f64,
    map: HashMap<(i64, i64), Vec<usize>>,
}

impl PointIndex {
    /// `cell` should be about the typical query radius.
    pub fn new(pts: Vec<(f64, f64)>, cell: f64) -> Self {
        let cell = if cell.is_finite() && cell > 0.0 {
            cell
        } else {
            1.0
        };
        let mut map: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, &(x, y)) in pts.iter().enumerate() {
            map.entry(((x / cell).floor() as i64, (y / cell).floor() as i64))
                .or_default()
                .push(i);
        }
        Self { pts, cell, map }
    }

    pub fn len(&self) -> usize {
        self.pts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }

    /// Indices within distance `d` (inclusive) of `(x, y)`, ascending.
    pub fn ball(&self, x: f64, y: f64, d: f64) -> Vec<usize> {
        let mut out = vec![];
        if d.is_nan() || d < 0.0 {
            return out;
        }
        let c = self.cell;
        let (x0, x1) = (((x - d) / c).floor() as i64, ((x + d) / c).floor() as i64);
        let (y0, y1) = (((y - d) / c).floor() as i64, ((y + d) / c).floor() as i64);
        let d2 = d * d;
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 4 * self.map.len() as i64 + 16 {
            for (i, &(px, py)) in self.pts.iter().enumerate() {
                if (px - x).powi(2) + (py - y).powi(2) <= d2 {
                    out.push(i);
                }
            }
            return out;
        }
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                if let Some(v) = self.map.get(&(cx, cy)) {
                    for &i in v {
                        let (px, py) = self.pts[i];
                        if (px - x).powi(2) + (py - y).powi(2) <= d2 {
                            out.push(i);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// All pairs `(i, j)`, `i < j`, within distance `d`.
    pub fn pairs(&self, d: f64) -> Vec<(usize, usize)> {
        let mut out = vec![];
        for (i, &(x, y)) in self.pts.iter().enumerate() {
            for j in self.ball(x, y, d) {
                if j > i {
                    out.push((i, j));
                }
            }
        }
        out
    }
}
