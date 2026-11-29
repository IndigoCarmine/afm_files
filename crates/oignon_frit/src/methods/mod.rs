//! The detection methods of the pick stage. Each module ports one `afmdb/ringmethods/<x>.py`.
//!
//! How the ensemble calls them (rings.py `_run_one`):
//! * A, C, D, E, J: `preprocess(front.fused)` with the method's own settings, then `detect(zs, σ·sigma_ratio, ...)`;
//! * B: `detect(front.fused, ...)` (B preprocesses itself);
//! * F, H: `detect_prepared(front, ...)`.
pub mod a;
pub mod b;
pub mod c;
pub mod d;
pub mod e;
pub mod f;
pub mod h;
pub mod j;
