//! Data passed between the stages.

use serde::{Deserialize, Serialize};
use std::fmt;

/// The detection methods of the pick stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Method {
    A,
    B,
    C,
    D,
    E,
    F,
    H,
    J,
}

impl Method {
    pub const ALL: [Method; 8] = [
        Method::A,
        Method::B,
        Method::C,
        Method::D,
        Method::E,
        Method::F,
        Method::H,
        Method::J,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Method::A => "A",
            Method::B => "B",
            Method::C => "C",
            Method::D => "D",
            Method::E => "E",
            Method::F => "F",
            Method::H => "H",
            Method::J => "J",
        }
    }

    pub fn from_name(s: &str) -> Option<Method> {
        Method::ALL.iter().copied().find(|m| m.name() == s)
    }

    /// One-line description for the UI.
    pub fn describe(self) -> &'static str {
        match self {
            Method::A => "matched filter (ring − centre disk)",
            Method::B => "Hessian ridge + circle Hough + torus fit",
            Method::C => "hole seeds + watershed + ridge circle",
            Method::D => "self-learned template NCC",
            Method::E => "polar unwrap + closed ridge (DP)",
            Method::F => "hole on local surface + dark-centre symmetry",
            Method::H => "C + Trace/Retrace checks",
            Method::J => "classifier trained on simulated images",
        }
    }

    /// Vote of the method in the ensemble: (weight, anchor, family).
    pub fn vote(self) -> (f64, bool, &'static str) {
        match self {
            Method::A => (1.0, false, "A"),
            Method::B => (1.0, true, "B"),
            Method::C => (1.0, true, "C"),
            Method::D => (1.0, true, "D"),
            Method::E => (0.5, false, "E"),
            Method::F => (1.0, false, "F"),
            Method::H => (1.0, true, "C"),
            Method::J => (1.0, false, "J"),
        }
    }
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One ring found by one method (the fields of the per-method `Ring` that the ensemble uses).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Detection {
    pub x_px: f64,
    pub y_px: f64,
    pub d_center_nm: f64,
    pub d_outer_nm: Option<f64>,
    pub d_inner_nm: Option<f64>,
    pub rim_height_nm: f64,
    pub dip_nm: f64,
    pub axis_ratio: f64,
    pub completeness: f64,
    pub resid_nm: f64,
    pub score: f64,
    pub at_edge: bool,
}

impl Detection {
    pub fn r_px(&self, nm_per_px: f64) -> f64 {
        self.d_center_nm / 2.0 / nm_per_px
    }

    pub fn r_out_px(&self, nm_per_px: f64) -> f64 {
        self.d_outer_nm.unwrap_or(self.d_center_nm) / 2.0 / nm_per_px
    }
}

/// A rejected candidate of one method: the ring if it was measured, the seed position, and the reason.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rejected {
    pub ring: Option<Detection>,
    pub x_px: f64,
    pub y_px: f64,
    pub reason: String,
}

/// Output of one method.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MethodResult {
    pub rings: Vec<Detection>,
    pub rejected: Vec<Rejected>,
    pub sigma_nm: f64,
    pub warnings: Vec<String>,
}

/// `at_edge`: the outer circle leaves the image.
pub fn at_edge(x: f64, y: f64, r_out: f64, w: usize, h: usize) -> bool {
    x - r_out < 0.0 || y - r_out < 0.0 || x + r_out > (w - 1) as f64 || y + r_out > (h - 1) as f64
}

/// A merged candidate of the pick stage (several methods that found the same ring).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Candidate {
    pub id: usize,
    pub x_px: f64,
    pub y_px: f64,
    pub x_nm: f64,
    pub y_nm: f64,
    pub d_center_nm: f64,
    pub d_outer_nm: Option<f64>,
    pub d_inner_nm: Option<f64>,
    pub rim_height_nm: f64,
    pub dip_nm: f64,
    pub axis_ratio: f64,
    pub completeness: f64,
    pub resid_nm: f64,
    pub score: f64,
    pub at_edge: bool,
    pub votes: usize,
    pub methods: Vec<Method>,
    /// d_center per supporting method
    pub d_center_by: Vec<(Method, f64)>,
    pub d_outer_by: Vec<(Method, Option<f64>)>,
    pub d_center_spread_nm: f64,
    pub support: f64,
    pub anchored: bool,
    pub grad_ncc: Option<f64>,
    pub contrast_trace_nm: Option<f64>,
    pub contrast_retrace_nm: Option<f64>,
}

/// Shape fit of a final ring (method S): rim ridge `r(θ) = r0 + Σ (a_n cos nθ + b_n sin nθ)`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShapeFit {
    pub order: usize,
    pub n_max: usize,
    /// (n, a_n / r0, b_n / r0) of the significant harmonics
    pub coef: Vec<(usize, f64, f64)>,
    pub amp: Vec<(usize, f64)>,
    pub amp_err: Vec<(usize, f64)>,
    pub phase_deg: Vec<(usize, f64)>,
    pub sig: Vec<usize>,
    pub x_px: f64,
    pub y_px: f64,
    pub r0_px: f64,
    pub d_mean_nm: f64,
    pub d_area_nm: f64,
    pub perimeter_nm: f64,
    pub feret_max_nm: f64,
    pub feret_min_nm: f64,
    pub d_outer_mean_nm: Option<f64>,
    pub d_outer_area_nm: Option<f64>,
    pub w_nm: f64,
    pub resid_nm: f64,
    pub rim_frac: f64,
}

impl ShapeFit {
    /// Rim contour radius at angle `th` (px).
    pub fn radius_at(&self, th: f64) -> f64 {
        let mut r = self.r0_px;
        for &(n, a, b) in &self.coef {
            let nt = n as f64 * th;
            r += self.r0_px * (a * nt.cos() + b * nt.sin());
        }
        r
    }
}

/// A ring after the final correction (centre fit and shape fit).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FinalRing {
    /// candidate id, `None` for a ring the user added
    pub id: Option<usize>,
    pub x_px: f64,
    pub y_px: f64,
    pub x_nm: f64,
    pub y_nm: f64,
    pub d_center_nm: f64,
    pub d_outer_nm: Option<f64>,
    pub d_inner_nm: Option<f64>,
    pub rim_height_nm: f64,
    pub dip_nm: f64,
    pub axis_ratio: f64,
    pub completeness: f64,
    /// RMS of the ridge points from the circle; `-1` when the centre fit failed (position kept as given)
    pub resid_nm: f64,
    pub at_edge: bool,
    pub methods: Vec<String>,
    pub manual_moved: bool,
    pub added: bool,
    pub shape: Option<ShapeFit>,
    /// geometry drawn by hand (not fitted; rim measures are NaN)
    #[serde(default)]
    pub hand: bool,
    /// uid of the added ring in [`crate::tune::Edits::added`]
    #[serde(default)]
    pub added_uid: Option<usize>,
}
