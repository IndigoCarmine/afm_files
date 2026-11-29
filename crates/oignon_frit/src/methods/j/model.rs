//! The two gradient-boosted tree ensembles of method J (j.py `TreeModel` / `JModel`), embedded as
//! `j_model.bin` (written by `tools/export_j_model.py` from afmdb's `j_model.npz`).

use std::sync::OnceLock;

static BLOB: &[u8] = include_bytes!("../j_model.bin");

#[derive(Clone, Copy, Debug)]
struct Node {
    feature: u32,
    threshold: f64,
    value: f64,
    left: u32,
    right: u32,
    leaf: bool,
    missing_left: bool,
}

/// One exported `HistGradientBoostingClassifier` (binary): `p = sigmoid(baseline + Σ_trees leaf value)`.
#[derive(Clone, Debug)]
pub struct TreeModel {
    pub baseline: f64,
    pub names: Vec<String>,
    roots: Vec<u32>,
    nodes: Vec<Node>,
}

impl TreeModel {
    pub fn n_trees(&self) -> usize {
        self.roots.len()
    }

    /// Raw score of one row (j.py `TreeModel.decision`): the inputs are float32 as in Python; NaN follows
    /// `missing_left`, otherwise left when `x <= threshold` (x promoted to float64).
    pub fn decision(&self, x: &[f32]) -> f64 {
        debug_assert_eq!(x.len(), self.names.len());
        let mut raw = self.baseline;
        for &root in &self.roots {
            let mut nd = &self.nodes[root as usize];
            while !nd.leaf {
                let v = x[nd.feature as usize];
                let go_left = if v.is_nan() {
                    nd.missing_left
                } else {
                    (v as f64) <= nd.threshold
                };
                nd = &self.nodes[if go_left { nd.left } else { nd.right } as usize];
            }
            raw += nd.value;
        }
        raw
    }

    /// `predict_proba` of one row.
    pub fn predict_proba(&self, x: &[f32]) -> f64 {
        1.0 / (1.0 + (-self.decision(x)).exp())
    }
}

/// The pixel classifier and the candidate classifier.
#[derive(Clone, Debug)]
pub struct JModel {
    pub pixel: TreeModel,
    pub ring: TreeModel,
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn string(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8(self.take(n).to_vec()).expect("j_model.bin: bad utf-8")
    }
}

fn read_model(r: &mut Reader, prefix: &str) -> TreeModel {
    let p = r.string();
    assert_eq!(p, prefix, "j_model.bin: unexpected model order");
    let baseline = r.f64();
    let nf = r.u32() as usize;
    let names: Vec<String> = (0..nf).map(|_| r.string()).collect();
    let n_trees = r.u32() as usize;
    let n_nodes = r.u32() as usize;
    let roots: Vec<u32> = (0..n_trees).map(|_| r.u32()).collect();
    let mut nodes = Vec::with_capacity(n_nodes);
    for _ in 0..n_nodes {
        let feature = r.i32();
        let threshold = r.f64();
        let value = r.f64();
        let left = r.u32();
        let right = r.u32();
        let fl = r.u8();
        let leaf = fl & 1 != 0;
        if !leaf {
            assert!(
                feature >= 0 && (feature as usize) < nf,
                "j_model.bin: bad feature index"
            );
            assert!(
                (left as usize) < n_nodes && (right as usize) < n_nodes,
                "j_model.bin: bad child index"
            );
        }
        nodes.push(Node {
            feature: feature.max(0) as u32,
            threshold,
            value,
            left,
            right,
            leaf,
            missing_left: fl & 2 != 0,
        });
    }
    TreeModel {
        baseline,
        names,
        roots,
        nodes,
    }
}

fn parse(b: &[u8]) -> JModel {
    let mut r = Reader { b, i: 0 };
    assert_eq!(r.take(4), b"JMDL", "j_model.bin: bad magic");
    assert_eq!(r.u32(), 1, "j_model.bin: unknown version");
    assert_eq!(r.u32(), 2, "j_model.bin: expected two models");
    let pixel = read_model(&mut r, "pix_");
    let ring = read_model(&mut r, "ring_");
    assert_eq!(r.i, b.len(), "j_model.bin: trailing bytes");
    JModel { pixel, ring }
}

/// The embedded model, parsed once. Panics if its feature names differ from this code's feature order
/// (as j.py `load_model` raises).
pub fn model() -> &'static JModel {
    static M: OnceLock<JModel> = OnceLock::new();
    M.get_or_init(|| {
        let m = parse(BLOB);
        assert_eq!(
            m.pixel.names,
            super::feature_names(),
            "j_model.bin: pixel features differ from the code"
        );
        assert_eq!(
            m.ring.names,
            super::ring_feature_names(),
            "j_model.bin: ring features differ from the code"
        );
        m
    })
}
