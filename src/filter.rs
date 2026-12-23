//! Separable image filters on row-major grids.

/// How a filter treats samples that fall outside the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Repeat the border sample.
    Replicate,
    /// Leave them out and renormalise by the weights that remain.
    Renormalize,
}

/// Gaussian blur, truncated at 3σ. `sigma` is in pixels; `sigma <= 0` returns
/// the data unchanged.
pub fn gaussian_2d(data: &[f32], width: usize, height: usize, sigma: f32, edge: Edge) -> Vec<f32> {
    if sigma <= 0.0 {
        return data.to_vec();
    }
    let radius = (3.0 * sigma).ceil() as usize;
    let kernel: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let x = i as f32 - radius as f32;
            (-x * x / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = kernel.iter().sum();
    let kernel: Vec<f32> = kernel.iter().map(|k| k / sum).collect();
    separable_2d(data, width, height, &kernel, edge)
}

/// Apply the 1-D `kernel` (centred on element `len / 2`) along X, then along Y.
/// With [`Edge::Renormalize`] every output is divided by the sum of the weights
/// used, so the kernel need not be normalised; where that sum is zero (e.g. a
/// derivative kernel) the sample is passed through.
pub fn separable_2d(
    data: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    edge: Edge,
) -> Vec<f32> {
    if kernel.is_empty() || data.is_empty() {
        return data.to_vec();
    }
    let mut out = data.to_vec();
    let mut line = Vec::with_capacity(width.max(height));
    for row in out.chunks_exact_mut(width) {
        line.clear();
        line.extend_from_slice(row);
        for (i, v) in row.iter_mut().enumerate() {
            *v = convolve_at(&line, i, kernel, edge);
        }
    }
    for col in 0..width {
        line.clear();
        line.extend((0..height).map(|r| out[r * width + col]));
        for r in 0..height {
            out[r * width + col] = convolve_at(&line, r, kernel, edge);
        }
    }
    out
}

fn convolve_at(line: &[f32], i: usize, kernel: &[f32], edge: Edge) -> f32 {
    let half = (kernel.len() / 2) as isize;
    let last = line.len() as isize - 1;
    let mut sum = 0.0_f32;
    let mut weights = 0.0_f32;
    for (k, &w) in kernel.iter().enumerate() {
        let j = i as isize + k as isize - half;
        let j = match edge {
            Edge::Replicate => j.clamp(0, last),
            Edge::Renormalize if j < 0 || j > last => continue,
            Edge::Renormalize => j,
        };
        sum += line[j as usize] * w;
        weights += w;
    }
    match edge {
        Edge::Replicate => sum,
        Edge::Renormalize if weights.abs() > f32::EPSILON => sum / weights,
        Edge::Renormalize => line[i],
    }
}

/// Parse a comma-separated 1-D kernel such as `1, 2, 1`. Every entry must be a
/// finite number; the error names the first one that is not.
pub fn parse_kernel(text: &str) -> Result<Vec<f32>, String> {
    text.split(',')
        .map(|t| {
            let t = t.trim();
            match t.parse::<f32>() {
                Ok(v) if v.is_finite() => Ok(v),
                _ if t.is_empty() => Err("Kernel has an empty entry".to_string()),
                _ => Err(format!("Not a number in the kernel: \"{t}\"")),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_image_is_unchanged_by_either_edge_rule() {
        let data = vec![5.0_f32; 7 * 4];
        for edge in [Edge::Replicate, Edge::Renormalize] {
            for v in gaussian_2d(&data, 7, 4, 1.5, edge) {
                assert!((v - 5.0).abs() < 1e-4, "{edge:?}: {v}");
            }
        }
    }

    #[test]
    fn the_edge_rules_differ_only_at_the_border() {
        // One row, kernel 1,2,1.
        let data = [4.0, 0.0, 0.0, 8.0];
        let k = [0.25, 0.5, 0.25];
        assert_eq!(
            separable_2d(&data, 4, 1, &k, Edge::Replicate),
            vec![3.0, 1.0, 2.0, 6.0]
        );
        let r = separable_2d(&data, 4, 1, &k, Edge::Renormalize);
        assert_eq!(&r[1..3], &[1.0, 2.0]);
        assert!((r[0] - 2.0 / 0.75).abs() < 1e-6 && (r[3] - 4.0 / 0.75).abs() < 1e-6);
    }

    #[test]
    fn both_axes_are_filtered_on_a_non_square_grid() {
        let mut data = vec![0.0; 5 * 3];
        data[5 + 2] = 16.0;
        let out = separable_2d(&data, 5, 3, &[0.25, 0.5, 0.25], Edge::Replicate);
        assert_eq!(
            out,
            [
                [0.0, 1.0, 2.0, 1.0, 0.0],
                [0.0, 2.0, 4.0, 2.0, 0.0],
                [0.0, 1.0, 2.0, 1.0, 0.0]
            ]
            .concat()
        );
    }

    #[test]
    fn a_kernel_with_a_bad_entry_is_rejected_not_shortened() {
        assert_eq!(parse_kernel(" 1, 2 ,1").unwrap(), vec![1.0, 2.0, 1.0]);
        assert!(parse_kernel("1,x,1").unwrap_err().contains("\"x\""));
        assert!(parse_kernel("1,,1").is_err());
        assert!(parse_kernel("").is_err());
        assert!(parse_kernel("1,inf").is_err());
    }
}
