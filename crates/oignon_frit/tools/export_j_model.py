"""Convert afmdb's method-J model (``ringmethods/j_model.npz``) into the compact binary that oignon_frit embeds.

Run inside the afmdb environment::

    cd C:/repos/AFM && uv run python <repo>/crates/oignon_frit/tools/export_j_model.py [NPZ] [OUT]

Format (all little-endian)::

    b"JMDL"  u32 version (= 1)  u32 n_models (= 2: "pix_", "ring_")
    per model:
        u32 len + utf-8 prefix
        f64 baseline
        u32 n_features, then per name: u32 len + utf-8
        u32 n_trees, u32 n_nodes
        u32 root[n_trees]                       (absolute index of the first node of each tree)
        per node: i32 feature, f64 threshold, f64 value, u32 left, u32 right, u8 flags
                  (left/right are absolute node indices; flags bit 0 = leaf, bit 1 = missing goes left)

Evaluation (``TreeModel.decision``): raw = baseline + Σ_trees value[leaf]; at a split go left if the float32
feature is NaN and missing_left, or if ``x <= threshold`` (x promoted to float64); p = 1 / (1 + exp(−raw)).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
DEFAULT_NPZ = Path("C:/repos/AFM/afmdb/ringmethods/j_model.npz")
DEFAULT_OUT = HERE / "src" / "methods" / "j_model.bin"


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _model(d, prefix: str) -> bytes:
    g = lambda k: d[prefix + k]  # noqa: E731
    feat, thr, left, right = g("feature"), g("threshold"), g("left"), g("right")
    leaf, val, ml, offs = g("is_leaf"), g("value"), g("missing_left"), g("offsets")
    names = [str(s) for s in g("names")]
    n_trees = offs.size - 1
    n_nodes = int(offs[-1])
    assert feat.size == n_nodes
    out = [_str(prefix), struct.pack("<d", float(g("baseline")[0])), struct.pack("<I", len(names))]
    out += [_str(n) for n in names]
    out.append(struct.pack("<II", n_trees, n_nodes))
    out.append(np.asarray(offs[:-1], "<u4").tobytes())
    tree_of = np.repeat(np.arange(n_trees), np.diff(offs))
    base = offs[:-1][tree_of]
    rec = np.zeros(n_nodes, dtype=np.dtype([("f", "<i4"), ("t", "<f8"), ("v", "<f8"), ("l", "<u4"), ("r", "<u4"),
                                            ("fl", "u1")]))
    rec["f"] = feat
    rec["t"] = thr
    rec["v"] = val
    # leaves carry left = right = 0 in sklearn; keep them as the node itself (never followed)
    rec["l"] = np.where(leaf, np.arange(n_nodes), base + left)
    rec["r"] = np.where(leaf, np.arange(n_nodes), base + right)
    rec["fl"] = leaf.astype(np.uint8) | (ml.astype(np.uint8) << 1)
    inner = ~leaf
    assert (feat[inner] >= 0).all() and (feat[inner] < len(names)).all()
    assert (rec["l"][inner] < offs[1:][tree_of][inner]).all() and (rec["r"][inner] < offs[1:][tree_of][inner]).all()
    out.append(rec.tobytes())
    return b"".join(out)


def main(argv: list[str]) -> None:
    npz = Path(argv[0]) if argv else DEFAULT_NPZ
    out = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    d = np.load(npz, allow_pickle=False)
    blob = b"JMDL" + struct.pack("<II", 1, 2) + _model(d, "pix_") + _model(d, "ring_")
    out.write_bytes(blob)
    print(f"wrote {out} ({len(blob) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main(sys.argv[1:])
