//! Saving and loading a ring tune session (JSON). The image the candidates were measured on is embedded
//! (float32, base64) so that a session can be reopened and finalized without the original file.

use crate::ensemble::{PickParams, PickResult};
use crate::grid::Grid;
use crate::tune::Edits;
use crate::types::{Candidate, FinalRing};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    pub version: u32,
    /// the file the channels came from
    pub source: Option<String>,
    pub pick_params: PickParams,
    pub candidates: Vec<Candidate>,
    pub feature_names: Vec<String>,
    pub features: Vec<Vec<f64>>,
    pub nm_per_px: f64,
    pub sigma: f64,
    pub lateral_scale: f64,
    pub psf_px: f64,
    pub zs_w: usize,
    pub zs_h: usize,
    /// `zs` as little-endian f32, base64
    pub zs_f32: String,
    /// number of detections per method
    pub method_counts: Vec<(String, usize)>,
    pub warnings: Vec<String>,
    pub threshold: f64,
    pub edits: Edits,
    pub final_rings: Option<Vec<FinalRing>>,
}

impl Session {
    pub fn new(
        source: Option<String>,
        params: &PickParams,
        r: &PickResult,
        threshold: f64,
    ) -> Self {
        Self {
            version: VERSION,
            source,
            pick_params: params.clone(),
            candidates: r.candidates.clone(),
            feature_names: r.feature_names.clone(),
            features: r.features.clone(),
            nm_per_px: r.nm_per_px,
            sigma: r.sigma,
            lateral_scale: r.lateral_scale,
            psf_px: r.psf_px,
            zs_w: r.zs.w,
            zs_h: r.zs.h,
            zs_f32: encode_f32(&r.zs.data),
            method_counts: r
                .per_method
                .iter()
                .map(|(m, mr, _)| (m.name().to_string(), mr.rings.len()))
                .collect(),
            warnings: r.warnings.clone(),
            threshold,
            edits: Edits::default(),
            final_rings: None,
        }
    }

    pub fn zs(&self) -> Result<Grid, String> {
        let d = decode_f32(&self.zs_f32)?;
        if d.len() != self.zs_w * self.zs_h {
            return Err("session image has the wrong size".into());
        }
        Ok(Grid::from_vec(self.zs_w, self.zs_h, d))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let s = serde_json::to_string(self).map_err(|e| e.to_string())?;
        std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut v: Session =
            serde_json::from_str(&s).map_err(|e| format!("{}: {e}", path.display()))?;
        v.edits.fix_uids();
        if v.version > VERSION {
            return Err(format!(
                "{}: session version {} is newer than this program ({VERSION})",
                path.display(),
                v.version
            ));
        }
        Ok(v)
    }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_f32(v: &[f64]) -> String {
    let bytes: Vec<u8> = v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len() * 4 / 3 + 4);
    for ch in bytes.chunks(3) {
        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if ch.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if ch.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn decode_f32(s: &str) -> Result<Vec<f64>, String> {
    let mut map = [255u8; 256];
    for (i, &c) in B64.iter().enumerate() {
        map[c as usize] = i as u8;
    }
    let s = s.as_bytes();
    if !s.len().is_multiple_of(4) {
        return Err("bad base64 length".into());
    }
    let mut bytes = Vec::with_capacity(s.len() / 4 * 3);
    for q in s.chunks(4) {
        let mut n = 0u32;
        let mut pad = 0;
        for &c in q {
            n <<= 6;
            if c == b'=' {
                pad += 1;
            } else {
                let v = map[c as usize];
                if v == 255 {
                    return Err("bad base64 character".into());
                }
                n |= v as u32;
            }
        }
        bytes.push((n >> 16) as u8);
        if pad < 2 {
            bytes.push((n >> 8) as u8);
        }
        if pad < 1 {
            bytes.push(n as u8);
        }
    }
    if bytes.len() % 4 != 0 {
        return Err("bad image byte length".into());
    }
    Ok(bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        for n in [0usize, 1, 2, 3, 7] {
            let v: Vec<f64> = (0..n).map(|i| i as f64 * 1.25 - 3.0).collect();
            assert_eq!(decode_f32(&encode_f32(&v)).unwrap(), v);
        }
    }
}

#[cfg(test)]
mod round_trip {
    use super::*;
    use crate::types::Method;

    #[test]
    fn save_and_load() {
        let r = PickResult {
            candidates: vec![Candidate {
                id: 0,
                x_px: 3.0,
                y_px: 4.0,
                d_center_nm: 8.0,
                methods: vec![Method::C],
                ..Default::default()
            }],
            features: vec![vec![1.0, 2.0]],
            feature_names: vec!["a".into(), "b".into()],
            methods: vec![Method::C],
            per_method: vec![],
            zs: Grid::from_fn(5, 3, |x, y| x as f64 * 0.5 - y as f64),
            sigma: 0.1,
            nm_per_px: 1.5,
            lateral_scale: 2.0,
            psf_px: 1.3,
            warnings: vec![],
            seconds_front: 0.0,
        };
        let mut s = Session::new(Some("x.spm".into()), &PickParams::default(), &r, 0.3);
        s.edits.off.insert(0);
        s.edits.add(1.0, 2.0, None);
        s.edits.add(3.0, 4.0, Some(12.5));
        s.edits.resized.insert(0, 9.0);
        let p = std::env::temp_dir().join("oignon_frit_session_test.json");
        s.save(&p).unwrap();
        let t = Session::load(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(t.zs().unwrap(), r.zs);
        assert_eq!(t.edits, s.edits);
        assert_eq!(t.candidates[0].methods, vec![Method::C]);
        assert_eq!((t.lateral_scale, t.psf_px, t.threshold), (2.0, 1.3, 0.3));
    }

    #[test]
    fn old_added_form_still_loads() {
        let mut e: Edits =
            serde_json::from_str(r#"{"off":[],"on":[],"moved":{},"added":[[1.0,2.0],[3.0,4.0]]}"#)
                .unwrap();
        e.fix_uids();
        assert_eq!(e.added.len(), 2);
        assert!(e.added[0].uid != 0 && e.added[0].uid != e.added[1].uid);
        assert_eq!(
            (e.added[1].x_px, e.added[1].y_px, e.added[1].d_nm),
            (3.0, 4.0, None)
        );
    }
}
