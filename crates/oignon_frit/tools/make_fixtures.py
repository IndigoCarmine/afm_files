"""Reference data from the Python implementation (afmdb) for the oignon_frit tests.

Run inside the afmdb environment (C:\\repos\\AFM):

    uv run --project C:/repos/AFM python crates/oignon_frit/tools/make_fixtures.py prims   # small, committed
    uv run --project C:/repos/AFM python crates/oignon_frit/tools/make_fixtures.py sim     # synthetic scene
    uv run --project C:/repos/AFM python crates/oignon_frit/tools/make_fixtures.py spm PATH.spm

``prims`` writes ``tests/fixtures_prims/`` (scipy/skimage primitives on a 64×64 image).
``sim`` and ``spm`` write ``tests/fixtures/<name>/`` (git-ignored): the input channels, the front end, every
method's detections, the merged candidates with their features, and the ring tune final result.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent / "tests"


def _ring_json(g) -> dict:
    d = {}
    for f in dataclasses.fields(g):
        v = getattr(g, f.name)
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, tuple):
            v = [list(x) if isinstance(x, tuple) else x for x in v]
        if isinstance(v, (int, float, str, bool, list)) or v is None:
            d[f.name] = v
    return d


def _conv(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def prims() -> None:
    from scipy import ndimage, signal
    from skimage.morphology import h_minima
    from skimage.segmentation import watershed

    out = HERE / "fixtures_prims"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:64, 0:64]
    img = (np.sin(xx / 5.0) * np.cos(yy / 7.0) * 2 + 0.3 * rng.standard_normal((64, 64))
           + 0.02 * xx).astype(np.float64)
    # a few rings so that h-minima / watershed have structure
    for cx, cy, r in [(20, 20, 7), (44, 22, 6), (30, 46, 8)]:
        rho = np.hypot(xx - cx, yy - cy)
        img += 3 * np.exp(-((rho - r) ** 2) / 2.0)
    save = lambda k, a: np.save(out / f"{k}.npy", np.ascontiguousarray(a, dtype=np.float64))
    save("img", img)
    for mode in ("nearest", "reflect", "mirror", "constant"):
        save(f"gauss_1.3_{mode}", ndimage.gaussian_filter(img, 1.3, mode=mode))
    save("gauss_0.7_d01", ndimage.gaussian_filter(img, 0.7, order=(0, 1), mode="nearest"))
    save("gauss_2.0_d10", ndimage.gaussian_filter(img, 2.0, order=(1, 0), mode="nearest"))
    save("gauss_1.5_d11", ndimage.gaussian_filter(img, 1.5, order=(1, 1), mode="nearest"))
    save("gauss_3.0_d02", ndimage.gaussian_filter(img, 3.0, order=(0, 2), mode="nearest"))
    save("laplace_2.5", ndimage.gaussian_laplace(img, 2.5, mode="nearest"))
    save("gradmag_1.5", ndimage.gaussian_gradient_magnitude(img, 1.5, mode="nearest"))
    for mode in ("nearest", "mirror"):
        save(f"spline_{mode}", ndimage.spline_filter(img, order=3, mode=mode))
    pts = np.stack([rng.uniform(-3, 67, 500), rng.uniform(-3, 67, 500)])   # (y, x)
    save("pts", pts)
    coef_n = ndimage.spline_filter(img, order=3, mode="nearest")
    save("mc3_nearest_nopre", ndimage.map_coordinates(coef_n, pts, order=3, mode="nearest", prefilter=False))
    save("mc3_nearest_pre", ndimage.map_coordinates(img, pts, order=3, mode="nearest"))
    coef_m = ndimage.spline_filter(img, order=3)
    save("mc3_mirror_nopre", ndimage.map_coordinates(coef_m, pts, order=3, mode="mirror", prefilter=False))
    save("mc1_nearest", ndimage.map_coordinates(img, pts, order=1, mode="nearest"))
    save("mc1_constant", ndimage.map_coordinates(img, pts, order=1, mode="constant"))
    save("shift3", ndimage.shift(img, (0, -1.37), order=3, mode="nearest"))
    save("shift1", ndimage.shift(img, (0.4, 2.2), order=1, mode="nearest"))
    save("zoom_1.37", ndimage.zoom(img, (1.37, 1.0), order=1))
    save("maxf_5", ndimage.maximum_filter(img, size=5, mode="nearest"))
    save("minf_4", ndimage.minimum_filter(img, size=4, mode="nearest"))
    save("uniform_5", ndimage.uniform_filter(img, 5, mode="nearest"))

    def disk(r):
        h = int(np.ceil(r))
        y, x = np.mgrid[-h:h + 1, -h:h + 1]
        return x * x + y * y <= r * r + 1e-9

    save("gopen_3.5", ndimage.grey_opening(img, footprint=disk(3.5), mode="nearest"))
    save("gclose_4.2", ndimage.grey_closing(img, footprint=disk(4.2), mode="nearest"))
    hm = h_minima(img, 0.8).astype(bool)
    save("hmin_0.8", hm.astype(float))
    markers, n = ndimage.label(hm, structure=np.ones((3, 3), bool))
    save("markers", markers.astype(float))
    save("watershed", watershed(img, markers).astype(float))
    k = rng.standard_normal((9, 7))
    save("kern", k)
    save("fft_same", signal.fftconvolve(img, k, mode="same"))
    save("fft_valid", signal.fftconvolve(img, k, mode="valid"))
    print("wrote", out)


def run_case(name: str, channels: dict, nm_per_px, extra: dict) -> None:
    from afmdb import rings
    from afmdb.ringtune import core

    out = HERE / "fixtures" / name
    out.mkdir(parents=True, exist_ok=True)
    rings.enable_f()
    rings.enable_j()
    methods = ("A", "B", "C", "D", "E", "F", "H", "J")
    for k, (lab, a) in enumerate(channels.items()):
        np.save(out / f"ch{k}.npy", np.asarray(a, np.float64))
    meta = {"labels": list(channels), "nm_per_px": list(nm_per_px) if isinstance(nm_per_px, tuple) else
            [nm_per_px, nm_per_px], **extra}

    params = rings.RingParams(rescorer=None)
    fe = rings.front_end(channels, nm_per_px, params)
    np.save(out / "fused.npy", fe.fused)
    np.save(out / "zs.npy", fe.zs)
    np.save(out / "gx.npy", fe.gx)
    np.save(out / "xshift.npy", np.asarray(fe.pre.get("xshift", np.zeros(1)), np.float64))
    np.save(out / "scar_mask.npy", np.asarray(fe.pre["mask"], np.float64))
    meta["front"] = {"sigma": float(fe.sigma), "sigma_ratio": float(fe.sigma_ratio), "nm_per_px": fe.nm_per_px,
                     "info": {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                              for k, v in fe.pre["info"].items()}}

    np.save(out / "gx_h.npy", fe.pre["gx_h"])
    for d, a in fe.pre["aligned"].items():
        np.save(out / f"aligned_{d}.npy", a)
    for d, a in (fe.per_dir or {}).items():
        np.save(out / f"per_dir_{d}.npy", a)
    if fe.pre.get("half_diff") is not None:
        np.save(out / "half_diff.npy", fe.pre["half_diff"])
    meta["front"]["dirs"] = list(fe.pre["dirs"])
    meta["front"]["errors"] = list(fe.pre["errors"])
    meta["front"]["s_px"] = float(fe.pre["s_px"])
    meta["front"]["sigma_tr"] = fe.pre.get("sigma_tr")

    # each method on the fused image alone (no dual-input union), as rings._run_one runs it
    fused_only = {}
    for name in methods:
        m = rings.METHODS[name]
        pre = fe.pre if hasattr(m, "detect_rings_prepared") else None
        r, _ = rings._run_one(name, fe.fused, fe.nm_per_px, params, fe.sigma_ratio, pre)
        fused_only[name] = {"sigma_nm": float(r.sigma_nm), "rings": [_ring_json(g) for g in r.rings],
                            "n_rejected": len(r.rejected)}
    json.dump(fused_only, open(out / "methods_fused.json", "w"), indent=1, default=_conv)

    per, secs = rings.run_methods(fe.fused, fe.nm_per_px, params, methods, n_jobs=6, front=fe)
    meta["seconds"] = secs
    meta["sigma_by_method"] = {m: float(r.sigma_nm) for m, r in per.items()}
    json.dump({m: [_ring_json(g) for g in r.rings] for m, r in per.items()},
              open(out / "methods.json", "w"), indent=1, default=_conv)

    res = rings.detect_rings_multi(channels, nm_per_px, params, methods, mode="supervised", n_jobs=6, front=fe)
    cands = [core.ring_to_dict(g, i) for i, g in enumerate(res.rings)]
    json.dump(cands, open(out / "candidates.json", "w"), indent=1, default=_conv)
    np.save(out / "features.npy", np.asarray(res.stats["features"], np.float64))
    meta["feature_names"] = list(res.stats["feature_names"])

    score = core.rule_score(cands, methods)
    acc, why = core.accept(cands, score, 0.3, res.nm_per_px)
    meta["accepted"] = acc
    items = core.apply_edits(cands, acc, core.empty_edits())
    fin = core.finalize(items, res.z, res.nm_per_px, res.sigma_nm, shape=True, n_jobs=6)
    json.dump([_ring_json(g) for g in fin.rings], open(out / "final.json", "w"), indent=1, default=_conv)
    meta["final_info"] = {k: v for k, v in fin.info.items() if isinstance(v, (int, float, str, list))}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, default=_conv)
    print("wrote", out, {m: len(r.rings) for m, r in per.items()}, "candidates", len(cands), "final", len(fin.rings))


def sim() -> None:
    from afmdb import ringsim

    p = ringsim.moderate_params(size_px=200, d_range=(8.0, 16.0), p_isolated=1, p_packed=1, p_cluster=1,
                                p_island=1, p_aggregate=1, p_particle=1, p_depression=1, p_fibre=0.5)
    s = ringsim.simulate(7, p)
    truth = [[g.x_px, g.y_px, g.d_center_nm, bool(g.visible)] for g in s.truth]
    run_case("sim", s.channels, s.nm_per_px, {"truth": truth})


def spm(path: str) -> None:
    from afmdb import rings

    info, channels = rings.load_file_channels(path)
    if not channels:
        raise SystemExit("no usable channels")
    first = next(iter(channels.values()))
    rows, cols = first.shape
    nm = (info.scan_size_x_nm / cols, (info.scan_size_y_nm or info.scan_size_x_nm) / rows)
    run_case(Path(path).stem.replace(".", "_")[-16:], channels, nm, {"source": str(path)})


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "prims"
    if what == "prims":
        prims()
    elif what == "sim":
        sim()
    elif what == "spm":
        spm(sys.argv[2])
