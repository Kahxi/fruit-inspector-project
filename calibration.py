"""Image formation and camera calibration (Task 1.1 / requirement a).

Contents
--------
* ``project_points``            - pinhole projection  x ~ K [R|t] X  (+ radial/tangential distortion)
* ``render_checkerboard_views`` - synthetic checkerboard photos with KNOWN ground-truth K / distortion
* ``find_corners``              - cv2.findChessboardCorners + sub-pixel refinement
* ``calibrate_opencv``          - cv2.calibrateCamera wrapper (K, distortion, RMS error)
* ``homography_dlt``            - Direct Linear Transform, implemented from scratch
* ``zhang_calibration``         - Zhang's closed-form planar calibration, from scratch
* ``undistort_image``           - undistortion with optimal new camera matrix
"""

from __future__ import annotations
import numpy as np
import cv2

# Ground-truth camera used to synthesise the demo checkerboard photos.
GT_K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
GT_DIST = np.array([-0.25, 0.08, 0.001, -0.0005, 0.0])  # k1 k2 p1 p2 k3


# --------------------------------------------------------------------------- #
# Pinhole model
# --------------------------------------------------------------------------- #
def project_points(X_world, K, R, t, dist=None):
    """Project Nx3 world points with x ~ K [R|t] X, optionally with lens distortion."""
    rvec, _ = cv2.Rodrigues(R)
    d = np.zeros(5) if dist is None else dist
    pts, _ = cv2.projectPoints(X_world.astype(np.float64), rvec, t.astype(np.float64), K, d)
    return pts.reshape(-1, 2)


def board_object_points(pattern=(9, 6), square=0.025):
    """3-D coordinates (Z=0) of the inner corners of a checkerboard, in metres."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float64)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * square
    return objp


# --------------------------------------------------------------------------- #
# Synthetic data (no physical camera needed -> reproducible, has ground truth)
# --------------------------------------------------------------------------- #
def _board_texture(pattern, px_per_square=60, margin=1):
    cols, rows = pattern[0] + 1 + 2 * margin, pattern[1] + 1 + 2 * margin
    tex = np.full((rows * px_per_square, cols * px_per_square), 255, np.uint8)
    for r in range(margin, rows - margin):
        for c in range(margin, cols - margin):
            if (r + c) % 2 == 0:
                tex[r * px_per_square : (r + 1) * px_per_square, c * px_per_square : (c + 1) * px_per_square] = 0
    return tex, px_per_square, margin


def render_checkerboard_views(
    n_views=15, pattern=(9, 6), square=0.025, size=(640, 480), K=GT_K, dist=GT_DIST, seed=0, noise_sigma=2.0
):
    """Render ``n_views`` photos of a planar checkerboard from random poses.

    The ideal pinhole image is produced with a homography, then lens distortion is applied
    by inverse mapping (cv2.undistortPoints + cv2.remap). Returns (images, poses).
    """
    rng = np.random.default_rng(seed)
    w, h = size
    tex, ppsq, margin = _board_texture(pattern)
    # texture pixel -> board metres (board origin = first inner corner)
    S = np.array([[square / ppsq, 0, -(margin + 1) * square], [0, square / ppsq, -(margin + 1) * square], [0, 0, 1]])
    cx, cy = (pattern[0] - 1) * square / 2, (pattern[1] - 1) * square / 2
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float32)
    undist_pts = cv2.undistortPoints(grid, K, dist, P=K).reshape(h, w, 2)
    map_x, map_y = undist_pts[..., 0].astype(np.float32), undist_pts[..., 1].astype(np.float32)

    images, poses = [], []
    objp = board_object_points(pattern, square)
    while len(images) < n_views:
        rvec = rng.uniform(-0.55, 0.55, 3) * np.array([1, 1, 0.8])
        R, _ = cv2.Rodrigues(rvec)
        t_board = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.03, 0.03), rng.uniform(0.42, 0.75)])
        t = t_board - R @ np.array([cx, cy, 0.0])  # rotate about the board centre
        H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
        ideal = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=200)
        img = cv2.remap(ideal, map_x, map_y, cv2.INTER_LINEAR, borderValue=200)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.7)
        pts = project_points(objp, K, R, t, dist)  # keep views where the whole board is visible
        if 15 < pts[:, 0].min() and pts[:, 0].max() < w - 15 and 15 < pts[:, 1].min() and pts[:, 1].max() < h - 15:
            images.append(img)
            poses.append((R, t))
    return images, poses


# --------------------------------------------------------------------------- #
# Corner detection + OpenCV calibration
# --------------------------------------------------------------------------- #
def find_corners(gray, pattern=(9, 6)):
    """Return refined inner-corner positions (N,2) or None if the board is not found."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit).reshape(-1, 2)


def calibrate_opencv(images, pattern=(9, 6), square=0.025, flags=cv2.CALIB_FIX_K3):
    """Full cv2.calibrateCamera pipeline. Returns a dict (K, dist, rms, per-view error, ...).

    k3 is fixed to 0 by default: with a mild-distortion lens it is poorly observable and only fits noise.
    """
    objp = board_object_points(pattern, square)
    obj_pts, img_pts, used = [], [], []
    for i, im in enumerate(images):
        c = find_corners(im, pattern)
        if c is not None:
            obj_pts.append(objp.astype(np.float32))
            img_pts.append(c.astype(np.float32))
            used.append(i)
    if len(obj_pts) < 3:
        raise ValueError(f"Only {len(obj_pts)} usable checkerboard views found - need >= 3.")
    size = (images[0].shape[1], images[0].shape[0])
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    errs = []
    for o, p, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p) ** 2, axis=1)))))
    return dict(
        K=K,
        dist=dist.ravel(),
        rms=float(rms),
        per_view_error=errs,
        used_views=used,
        image_size=size,
        obj_pts=obj_pts,
        img_pts=img_pts,
        rvecs=rvecs,
        tvecs=tvecs,
    )


# --------------------------------------------------------------------------- #
# From scratch: DLT homography and Zhang's closed-form calibration
# --------------------------------------------------------------------------- #
def _normalise(pts):
    c = pts.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(pts - c, axis=1))
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (np.c_[pts, np.ones(len(pts))] @ T.T)[:, :2], T


def homography_dlt(src, dst):
    """Normalised Direct Linear Transform: find H (3x3) with dst ~ H src using SVD."""
    src_n, T1 = _normalise(np.asarray(src, np.float64))
    dst_n, T2 = _normalise(np.asarray(dst, np.float64))
    A = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    H = np.linalg.inv(T2) @ Vt[-1].reshape(3, 3) @ T1
    return H / H[2, 2]


def _v(H, i, j):
    return np.array(
        [
            H[0, i] * H[0, j],
            H[0, i] * H[1, j] + H[1, i] * H[0, j],
            H[1, i] * H[1, j],
            H[2, i] * H[0, j] + H[0, i] * H[2, j],
            H[2, i] * H[1, j] + H[1, i] * H[2, j],
            H[2, i] * H[2, j],
        ]
    )


def zhang_calibration(obj_pts_list, img_pts_list):
    """Zhang (2000) closed-form intrinsics from >=3 views of a planar target (no distortion model).

    For each view H = K [r1 r2 t] (up to scale), so r1 is orthogonal to r2 and |r1| = |r2| give two linear
    constraints on B = K^-T K^-1:  v12^T b = 0 and (v11 - v22)^T b = 0.
    Stack them, solve by SVD, then recover K from B in closed form.
    """
    V = []
    for obj, img in zip(obj_pts_list, img_pts_list):
        H = homography_dlt(np.asarray(obj)[:, :2], img)
        V.append(_v(H, 0, 1))
        V.append(_v(H, 0, 0) - _v(H, 1, 1))
    _, _, Vt = np.linalg.svd(np.asarray(V))
    b11, b12, b22, b13, b23, b33 = Vt[-1]
    v0 = (b12 * b13 - b11 * b23) / (b11 * b22 - b12**2)
    lam = b33 - (b13**2 + v0 * (b12 * b13 - b11 * b23)) / b11
    alpha = np.sqrt(abs(lam / b11))
    beta = np.sqrt(abs(lam * b11 / (b11 * b22 - b12**2)))
    gamma = -b12 * alpha**2 * beta / lam
    u0 = gamma * v0 / beta - b13 * alpha**2 / lam
    return np.array([[alpha, gamma, u0], [0, beta, v0], [0, 0, 1.0]])


# --------------------------------------------------------------------------- #
def undistort_image(img, K, dist, alpha=0.0):
    """Undistort ``img``. alpha=0 crops to valid pixels, alpha=1 keeps every source pixel."""
    h, w = img.shape[:2]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    return cv2.undistort(img, K, dist, None, newK), newK


def draw_corners(img, corners, pattern=(9, 6)):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    cv2.drawChessboardCorners(vis, pattern, corners.reshape(-1, 1, 2).astype(np.float32), True)
    return vis
