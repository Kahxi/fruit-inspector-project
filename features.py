"""Interest points and matching across views (Task 1.3 / requirement b).

* ``harris_response`` / ``harris_corners`` - Harris detector implemented from scratch (NumPy + SciPy)
* ``detect_and_describe``  - ORB / SIFT via OpenCV, plus Harris + patch descriptor (from scratch)
* ``match_ratio_test``     - Lowe's ratio test on 2-NN matches
* ``estimate_homography``  - RANSAC verification of the matches
* ``synthetic_second_view`` - produces a second viewpoint with a KNOWN homography so that
                              match quality can be measured objectively
"""

from __future__ import annotations
import numpy as np
import cv2
from scipy import ndimage as ndi


# --------------------------------------------------------------------------- #
# Harris from scratch
# --------------------------------------------------------------------------- #
def harris_response(gray, sigma=1.5, k=0.05):
    """R = det(M) - k trace(M)^2 with M the Gaussian-weighted structure tensor."""
    g = gray.astype(np.float32) / 255.0
    Ix = ndi.sobel(g, axis=1) / 8.0
    Iy = ndi.sobel(g, axis=0) / 8.0
    Sxx = ndi.gaussian_filter(Ix * Ix, sigma)
    Syy = ndi.gaussian_filter(Iy * Iy, sigma)
    Sxy = ndi.gaussian_filter(Ix * Iy, sigma)
    det = Sxx * Syy - Sxy**2
    tr = Sxx + Syy
    return det - k * tr**2


def harris_corners(gray, sigma=1.5, k=0.05, rel_thresh=0.01, nms_size=9, max_pts=500):
    """Harris corners: threshold at ``rel_thresh * max(R)`` then 3x3.. NxN non-maximum suppression."""
    R = harris_response(gray, sigma, k)
    local_max = R == ndi.maximum_filter(R, size=nms_size)
    ys, xs = np.nonzero(local_max & (R > rel_thresh * R.max()))
    order = np.argsort(-R[ys, xs])[:max_pts]
    return np.stack([xs[order], ys[order]], 1), R


# --------------------------------------------------------------------------- #
# Detectors / descriptors / matching
# --------------------------------------------------------------------------- #
def _make(method, n):
    method = method.upper()
    if method == "ORB":
        return cv2.ORB_create(nfeatures=n, fastThreshold=10), cv2.NORM_HAMMING
    if method == "SIFT":
        return cv2.SIFT_create(nfeatures=n), cv2.NORM_L2
    if method == "HARRIS":  # our own detector + raw-patch descriptor
        return None, cv2.NORM_L2
    raise ValueError(f"unknown method {method}")


def harris_patch_descriptors(gray, n_features=1500, patch=11):
    """Harris corners described by the zero-mean, unit-norm raw intensity patch around them.

    Fast and simple but NOT rotation/scale invariant - used as a baseline to show why
    SIFT / ORB add orientation and scale handling.
    """
    pts, _ = harris_corners(gray, max_pts=n_features, rel_thresh=0.005)
    r = patch // 2
    g = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    kps, desc = [], []
    for x, y in pts:
        if r <= x < gray.shape[1] - r and r <= y < gray.shape[0] - r:
            p = g[y - r : y + r + 1, x - r : x + r + 1].ravel()
            p = p - p.mean()
            nrm = np.linalg.norm(p)
            if nrm > 1e-3:
                kps.append(cv2.KeyPoint(float(x), float(y), float(patch)))
                desc.append(p / nrm)
    return kps, (np.array(desc, np.float32) if desc else None)


def detect_and_describe(gray, method="ORB", n_features=1500):
    if method.upper() == "HARRIS":
        return harris_patch_descriptors(gray, n_features)
    det, _ = _make(method, n_features)
    kps, desc = det.detectAndCompute(gray, None)
    return kps, desc


def match_ratio_test(desc1, desc2, method="ORB", ratio=0.75):
    """2-NN brute-force matching followed by Lowe's ratio test (d1 < ratio * d2)."""
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return [], []
    _, norm = _make(method, 10)
    knn = cv2.BFMatcher(norm).knnMatch(desc1, desc2, k=2)
    good, all_pairs = [], [m for m in knn if len(m) == 2]
    for m, n in all_pairs:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good, all_pairs


def estimate_homography(kp1, kp2, matches, ransac_thresh=3.0):
    """RANSAC homography. Returns (H or None, inlier boolean mask)."""
    if len(matches) < 4:
        return None, np.zeros(len(matches), bool)
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    return H, (mask.ravel().astype(bool) if mask is not None else np.zeros(len(matches), bool))


def synthetic_second_view(img, seed=0, rot_deg=18, scale=0.85, persp=1.2e-4, gain=0.8, noise=6.0):
    """Create a second 'camera view': rotation + scale + perspective + photometric change + noise.

    Returns (view, H_gt) where H_gt maps pixels of ``img`` to pixels of ``view``.
    """
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    c = (w / 2, h / 2)
    A = np.vstack([cv2.getRotationMatrix2D(c, rot_deg, scale), [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [persp, -persp * 0.6, 1]])
    T = np.array([[1, 0, 0.03 * w], [0, 1, 0.02 * h], [0, 0, 1]])
    H = T @ P @ A
    view = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_REFLECT)
    view = np.clip(view.astype(np.float32) * gain + 15 + rng.normal(0, noise, view.shape), 0, 255).astype(np.uint8)
    return view, H


def evaluate_matching(img1, img2, H_gt, method="ORB", ratio=0.75, n_features=1500):
    """Match two views and score the result against the ground-truth homography."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if img2.ndim == 3 else img2
    kp1, d1 = detect_and_describe(g1, method, n_features)
    kp2, d2 = detect_and_describe(g2, method, n_features)
    good, pairs = match_ratio_test(d1, d2, method, ratio)
    H, inl = estimate_homography(kp1, kp2, good)
    out = dict(
        method=method,
        kp1=len(kp1),
        kp2=len(kp2),
        candidates=len(pairs),
        good=len(good),
        ransac_inliers=int(inl.sum()),
        inlier_ratio=float(inl.mean()) if len(good) else 0.0,
        kps=(kp1, kp2),
        matches=good,
        inlier_mask=inl,
        H=H,
    )
    if good and H is not None and H_gt is not None:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        gt = cv2.perspectiveTransform(src, H_gt).reshape(-1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good])
        err = np.linalg.norm(gt - dst, axis=1)
        out["precision@3px"] = float((err < 3).mean())  # matches that agree with ground truth
        out["median_err_px"] = float(np.median(err))
        h, w = g1.shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        out["H_corner_err_px"] = float(
            np.linalg.norm(
                cv2.perspectiveTransform(corners, H) - cv2.perspectiveTransform(corners, H_gt), axis=2
            ).mean()
        )
    return out


def draw_matches(img1, img2, res, only_inliers=True, max_draw=80):
    kp1, kp2 = res["kps"]
    ms = [m for m, ok in zip(res["matches"], res["inlier_mask"]) if ok or not only_inliers][:max_draw]
    return cv2.drawMatches(
        img1, kp1, img2, kp2, ms, None, matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )


def draw_keypoints(img, pts, color=(0, 0, 255), r=3):
    out = img.copy()
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), r, color, 1)
    return out
