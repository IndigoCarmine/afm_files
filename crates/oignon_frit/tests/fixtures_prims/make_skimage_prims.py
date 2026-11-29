"""Tiny skimage reference outputs for tests/method_b.rs (skimage 0.26).

Run inside the afmdb environment:  cd C:\\repos\\AFM && uv run python <this file>
"""
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.draw import circle_perimeter
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.morphology import remove_small_objects, skeletonize
from skimage.transform import hough_circle, hough_circle_peaks

HERE = Path(__file__).parent


def save(name, a):
    np.save(HERE / f"sk_{name}.npy", np.asarray(a, dtype=np.float64))


rng = np.random.default_rng(7)
# binary blobs: skeletonize / remove_small_objects
s = ndimage.gaussian_filter(rng.standard_normal((48, 40)), 1.2)
blobs = s > 0.1 * s.std()
save("blobs", blobs)
save("skel", skeletonize(blobs))
dots = rng.random((30, 30)) > 0.8
save("dots", dots)
save("rso3", remove_small_objects(dots, max_size=3))

# circle perimeter (Bresenham, with its duplicated points)
for r in (2, 5, 9):
    rr, cc = circle_perimeter(0, 0, r)
    save(f"circle_{r}", np.stack([rr, cc]))

# Hough on a few drawn circles + noise pixels
img = np.zeros((36, 44), bool)
for (cy, cx, r) in ((12, 12, 7), (22, 30, 8), (28, 9, 5), (10, 33, 6)):
    rr, cc = circle_perimeter(cy, cx, r, shape=img.shape)
    img[rr, cc] = True
img |= rng.random(img.shape) > 0.96
save("hough_img", img)
radii = np.arange(4, 10)
hs = hough_circle(img, radii, normalize=True)
save("hough_hs", hs.reshape(len(radii), -1))
wgt = np.sqrt(radii / radii[0])
hw = np.where(hs >= 0.33, hs * wgt[:, None, None], 0.0)
acc, cx, cy, rr = hough_circle_peaks(hw, radii, min_xdistance=3, min_ydistance=3, threshold=1e-9,
                                     total_num_peaks=10000, normalize=False)
save("hough_peaks", np.stack([acc, cx, cy, rr]))

# Hessian ridge (as b.py's _ridge_single) for sigma ≤ 1 (truncate 100) and > 1 (truncate 8)
z = ndimage.gaussian_filter(rng.standard_normal((40, 36)), 1.0)
save("hess_img", z)
for sg in (0.7, 1.6):
    H = hessian_matrix(z, sigma=sg, order="rc", mode="reflect", use_gaussian_derivatives=True)
    l1, l2 = hessian_matrix_eigvals(H)
    save(f"hess_{sg}", np.stack([H[0], H[1], H[2], l1, l2]))
print("wrote", HERE)
