//! # oignon_frit
//!
//! Detection of supramolecular rings (toroids) in AFM height images, and measurement of their diameters.
//! A Rust port of the "ring tune" workflow of afmdb (`docs/rings/manual.typ`):
//!
//! 1. **pick** – run several detection methods (A B C D E F H J) on the same preprocessed image and merge their
//!    detections into candidates, without accepting or rejecting them;
//! 2. **reject** – score the candidates (strength of agreement between methods) and accept those above a
//!    threshold; the user then corrects the result (turn off / on, move, add);
//! 3. **finalize** – centre fit (circle through the rim ridge) and shape fit (circle + harmonic distortion).
//!
//! Inputs are plain arrays (height in nm, Peak Force Error in V) and the pixel size; nothing here reads files.
pub mod core;
pub mod ensemble;
pub mod front;
pub mod grid;
pub mod linalg;
pub mod methods;
pub mod ndimage;
pub mod optim;
pub mod shape;
pub mod session;
pub mod spatial;
pub mod stats;
pub mod tune;
pub mod types;

pub use grid::{Grid, Labels, Mask, Mode};
pub use types::*;
