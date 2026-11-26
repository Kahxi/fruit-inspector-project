"""Segmentation, decay measurement and pinhole-based size/distance estimation (requirements a + b).

The pinhole model links pixels to metres:   w_px = f * W / Z   ->   Z = f * W / w_px
so, with the focal length ``f`` (pixels) from calibration and an assumed real fruit size W,
the camera-to-fruit distance Z can be measured from one image.
"""

from __future__ import annotations
import numpy as np
import cv2

# Typical real-world sizes (metres) of the object's longest side. Assumptions, documented in the report.
TYPICAL_SIZE_M = {"apple": 0.08, "orange": 0.075, "banana": 0.19}


def segment_fruit(bgr, iters=4, margin=0.04):
    """GrabCut segmentation initialised with an inset rectangle. Returns a uint8 mask {0,1}."""
    h, w = bgr.shape[:2]
    scale = 160 / max(h, w) if max(h, w) > 160 else 1.0  # speed: segment at <=160 px
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    sh, sw = small.shape[:2]
    rect = (int(sw * margin), int(sh * margin), int(sw * (1 - 2 * margin)), int(sh * (1 - 2 * margin)))
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.ones((h, w), np.uint8)
    m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if m.sum() < 0.05 * m.size:  # failed -> fall back to full frame
        m[:] = 1
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def largest_component_bbox(mask):
    """Bounding box (x, y, w, h) of the largest connected component of a binary mask."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return 0, 0, mask.shape[1], mask.shape[0]
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return tuple(int(v) for v in stats[i, :4])


def decay_ratio(bgr, mask=None):
    """Fraction of fruit pixels that look brown / dark / mouldy (a classical freshness score).

    HSV rules: dark pixels (V < 70) or brown hues with medium saturation, or whitish mould patches
    (very low S, high V) *inside* the fruit mask. It is a hand-crafted baseline that the CNN is
    compared with in the report.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if mask is None:
        mask = segment_fruit(bgr)
    dark = v < 70
    brown = (h >= 5) & (h <= 22) & (s > 60) & (v < 130)
    mould = (s < 35) & (v > 170)
    bad = (dark | brown | mould) & (mask > 0)
    return float(bad.sum() / max(1, (mask > 0).sum())), bad.astype(np.uint8)


def measure_distance(bbox_wh_px, fruit, K, real_size_m=None):
    """Distance Z (m) and metric size per pixel from the pinhole model Z = f * W / w_px."""
    real = real_size_m or TYPICAL_SIZE_M.get(fruit, 0.08)
    longest = max(bbox_wh_px)
    f = float((K[0, 0] + K[1, 1]) / 2)
    Z = f * real / max(longest, 1)
    return dict(distance_m=Z, metres_per_pixel=real / max(longest, 1), focal_px=f, assumed_size_m=real)


def overlay_mask(bgr, mask, color=(0, 255, 0), alpha=0.22):
    out = bgr.copy()
    out[mask > 0] = (out[mask > 0] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out
