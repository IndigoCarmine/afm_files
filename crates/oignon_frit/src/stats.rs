//! Small statistics with numpy's conventions (median, linear-interpolation percentile, MAD).

/// Median of the finite values (NaN if none). numpy's `np.median`.
pub fn median(v: &[f64]) -> f64 {
    let mut a: Vec<f64> = v.iter().cloned().filter(|x| !x.is_nan()).collect();
    median_inplace(&mut a)
}

/// Median that reorders `a`. NaN if empty.
pub fn median_inplace(a: &mut [f64]) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    let cmp = |x: &f64, y: &f64| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal);
    let (_, m, _) = a.select_nth_unstable_by(n / 2, cmp);
    let hi = *m;
    if n % 2 == 1 {
        hi
    } else {
        let lo = a[..n / 2].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// `np.percentile(v, q)` with the default (linear) method. `q` in 0..=100. NaN if empty.
pub fn percentile(v: &[f64], q: f64) -> f64 {
    let mut a: Vec<f64> = v.iter().cloned().filter(|x| !x.is_nan()).collect();
    percentile_inplace(&mut a, q)
}

pub fn percentile_inplace(a: &mut [f64], q: f64) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    a.sort_unstable_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    percentile_sorted(a, q)
}

/// Percentile of an already sorted slice.
pub fn percentile_sorted(a: &[f64], q: f64) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    let pos = (q / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let t = pos - lo as f64;
    // numpy's _lerp: a + (b - a) * t, with the symmetric form for t >= 0.5
    let (x0, x1) = (a[lo], a[hi]);
    let d = x1 - x0;
    if t >= 0.5 {
        x1 - d * (1.0 - t)
    } else {
        x0 + d * t
    }
}

/// `1.4826 * median(|a - median(a)|)` over the finite values (0 if none). The `_mad_sigma` of afmdb.
pub fn mad_sigma(v: &[f64]) -> f64 {
    let mut a: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
    if a.is_empty() {
        return 0.0;
    }
    let med = median_inplace(&mut a);
    for x in a.iter_mut() {
        *x = (*x - med).abs();
    }
    1.4826 * median_inplace(&mut a)
}

/// Raw MAD `median(|a - median(a)|)` (not scaled).
pub fn mad_raw(v: &[f64]) -> f64 {
    let mut a: Vec<f64> = v.iter().cloned().filter(|x| !x.is_nan()).collect();
    if a.is_empty() {
        return f64::NAN;
    }
    let med = median_inplace(&mut a);
    for x in a.iter_mut() {
        *x = (*x - med).abs();
    }
    median_inplace(&mut a)
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.iter().sum::<f64>() / v.len() as f64
}

/// Population standard deviation (`np.std`, ddof 0).
pub fn std(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// `np.interp(x, xp, fp)`: `xp` increasing; flat outside.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 0 {
        return f64::NAN;
    }
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    // first index with xp[i] > x
    let i = xp.partition_point(|&v| v <= x);
    let (x0, x1) = (xp[i - 1], xp[i]);
    let (y0, y1) = (fp[i - 1], fp[i]);
    if x1 == x0 {
        return y1;
    }
    let s = (y1 - y0) / (x1 - x0);
    s * (x - x0) + y0
}

/// Least-squares line `y = a x + b` (`np.polyfit(x, y, 1)` → `(a, b)`).
pub fn polyfit1(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    if x.is_empty() {
        return (0.0, 0.0);
    }
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        sxx += (a - mx) * (a - mx);
        sxy += (a - mx) * (b - my);
    }
    if sxx <= 0.0 {
        return (0.0, my);
    }
    let a = sxy / sxx;
    (a, my - a * mx)
}

/// `np.searchsorted(a, v)` (side="left"): first index with `a[i] >= v`.
pub fn searchsorted(a: &[f64], v: f64) -> usize {
    a.partition_point(|&x| x < v)
}

/// `np.arange(start, stop, step)` for floats.
pub fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..n).map(|i| start + i as f64 * step).collect()
}

/// `np.linspace(a, b, n, endpoint)`.
pub fn linspace(a: f64, b: f64, n: usize, endpoint: bool) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    let div = if endpoint {
        (n.max(2) - 1) as f64
    } else {
        n as f64
    };
    let step = (b - a) / div;
    (0..n)
        .map(|i| {
            if endpoint && i == n - 1 {
                b
            } else {
                a + i as f64 * step
            }
        })
        .collect()
}

/// Python's `round` (banker's rounding to even), used where afmdb does `int(round(x))`.
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

/// numpy's `np.rint` (also round half to even).
#[inline]
pub fn rint(x: f64) -> f64 {
    round_half_even(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_percentile() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        let v = [1.0, 2.0, 3.0, 4.0, 10.0];
        assert!((percentile(&v, 75.0) - 4.0).abs() < 1e-12);
        assert!((percentile(&v, 90.0) - 7.6).abs() < 1e-12);
        assert!((percentile(&v, 5.0) - 1.2).abs() < 1e-12);
    }

    #[test]
    fn rounding_is_half_even() {
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(-2.5), -2.0);
        assert_eq!(round_half_even(2.4), 2.0);
    }

    #[test]
    fn interp_flat_outside() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [0.0, 10.0, 20.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(1.5, &xp, &fp), 15.0);
        assert_eq!(interp(3.0, &xp, &fp), 20.0);
    }

    #[test]
    fn linspace_and_arange() {
        assert_eq!(linspace(0.0, 1.0, 5, true), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(0.0, 1.0, 4, false), vec![0.0, 0.25, 0.5, 0.75]);
        assert_eq!(arange(0.0, 1.0, 0.25).len(), 4);
    }
}
