//! A file-format-independent AFM height map.
//!
//! [`HeightImage`] is what the viewer widget ([`crate::AfmImageView`]) and the
//! analysis helpers work on. It can be built from plain data — a simulation, a
//! different file format, a test fixture — or from a parsed Nanoscope file via
//! [`crate::parser::SpmImage::to_height_image`].

/// A rectangular grid of heights in nanometres.
///
/// Invariant: `data.len() == nx * ny` and both scan sizes are finite and
/// positive. [`HeightImage::new`] checks it; the fields are public for
/// convenience, so code that builds the struct literally should call
/// [`HeightImage::validate`] (the viewer does, and shows the error instead of
/// panicking).
#[derive(Clone, Debug, PartialEq)]
pub struct HeightImage {
    /// Number of columns (samples per line, the fast-scan / X axis).
    pub nx: usize,
    /// Number of rows (lines, the slow-scan / Y axis).
    pub ny: usize,
    /// Heights in nm, row-major: `data[row * nx + col]`. Row 0 is drawn at the
    /// top of the image.
    pub data: Vec<f32>,
    /// Physical extent spanned by the `nx` columns, in nm.
    pub scan_size_x_nm: f32,
    /// Physical extent spanned by the `ny` rows, in nm.
    pub scan_size_y_nm: f32,
    /// Position of the first sample (top-left corner) in nm, in whatever frame
    /// the caller uses. Informational: the viewer measures profile distances
    /// from the start of the drawn line, so the origin does not change them.
    pub origin_nm: [f32; 2],
    /// Display name (file name, simulation label, …).
    pub name: String,
}

impl HeightImage {
    /// Build an image from `nx * ny` row-major heights (nm) covering
    /// `scan_size_x_nm` × `scan_size_y_nm`.
    pub fn new(
        nx: usize,
        ny: usize,
        data: Vec<f32>,
        scan_size_x_nm: f32,
        scan_size_y_nm: f32,
    ) -> Result<Self, String> {
        let img = Self {
            nx,
            ny,
            data,
            scan_size_x_nm,
            scan_size_y_nm,
            origin_nm: [0.0, 0.0],
            name: String::new(),
        };
        img.validate()?;
        Ok(img)
    }

    /// Build an image from heights sampled on a grid with the given pixel
    /// pitch (nm per pixel along X and Y).
    pub fn from_pixel_size(
        nx: usize,
        ny: usize,
        data: Vec<f32>,
        pixel_size_x_nm: f32,
        pixel_size_y_nm: f32,
    ) -> Result<Self, String> {
        Self::new(
            nx,
            ny,
            data,
            pixel_size_x_nm * nx as f32,
            pixel_size_y_nm * ny as f32,
        )
    }

    /// Set the display name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the position of the first sample, in nm.
    pub fn with_origin(mut self, x_nm: f32, y_nm: f32) -> Self {
        self.origin_nm = [x_nm, y_nm];
        self
    }

    /// Check the invariant documented on the type.
    pub fn validate(&self) -> Result<(), String> {
        if self.nx == 0 || self.ny == 0 {
            return Err(format!("empty image ({}x{})", self.nx, self.ny));
        }
        let expected = self
            .nx
            .checked_mul(self.ny)
            .ok_or_else(|| format!("image size {}x{} overflows", self.nx, self.ny))?;
        if self.data.len() != expected {
            return Err(format!(
                "data has {} samples, expected {}x{} = {expected}",
                self.data.len(),
                self.nx,
                self.ny
            ));
        }
        for (axis, v) in [("X", self.scan_size_x_nm), ("Y", self.scan_size_y_nm)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("scan size {axis} must be positive, got {v}"));
            }
        }
        Ok(())
    }

    /// Pixel pitch `(x, y)` in nm.
    pub fn pixel_size_nm(&self) -> (f32, f32) {
        (
            self.scan_size_x_nm / self.nx.max(1) as f32,
            self.scan_size_y_nm / self.ny.max(1) as f32,
        )
    }

    /// Height at `(col, row)`, or `None` outside the grid.
    pub fn height_at(&self, col: usize, row: usize) -> Option<f32> {
        if col >= self.nx || row >= self.ny {
            return None;
        }
        self.data.get(row * self.nx + col).copied()
    }

    /// `(min, max)` of the finite heights, or `None` when there are none.
    pub fn data_range(&self) -> Option<(f32, f32)> {
        let (lo, hi) = self
            .data
            .iter()
            .filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        (lo <= hi).then_some((lo, hi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_checks_the_sample_count_and_extents() {
        assert!(HeightImage::new(2, 3, vec![0.0; 6], 10.0, 15.0).is_ok());
        assert!(HeightImage::new(2, 3, vec![0.0; 5], 10.0, 15.0).is_err());
        assert!(HeightImage::new(0, 3, vec![], 10.0, 15.0).is_err());
        assert!(HeightImage::new(2, 3, vec![0.0; 6], 0.0, 15.0).is_err());
        assert!(HeightImage::new(2, 3, vec![0.0; 6], 10.0, f32::NAN).is_err());
    }

    #[test]
    fn pixel_size_round_trips() {
        let img = HeightImage::from_pixel_size(4, 2, vec![0.0; 8], 0.5, 2.0)
            .unwrap()
            .with_name("sim")
            .with_origin(1.0, -1.0);
        assert_eq!((img.scan_size_x_nm, img.scan_size_y_nm), (2.0, 4.0));
        assert_eq!(img.pixel_size_nm(), (0.5, 2.0));
        assert_eq!(img.name, "sim");
        assert_eq!(img.origin_nm, [1.0, -1.0]);
    }

    #[test]
    fn height_at_and_data_range() {
        let img = HeightImage::new(2, 2, vec![1.0, 2.0, f32::NAN, -3.0], 1.0, 1.0).unwrap();
        assert_eq!(img.height_at(1, 0), Some(2.0));
        assert_eq!(img.height_at(1, 1), Some(-3.0));
        assert_eq!(img.height_at(2, 0), None);
        assert_eq!(img.data_range(), Some((-3.0, 2.0)));
    }
}
