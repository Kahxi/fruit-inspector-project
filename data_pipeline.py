"""Task 2 - data pipeline for the fruit-freshness classifier.

Pipeline stages (each one is a function; ``build_cache`` runs them in order)
---------------------------------------------------------------------------
1. INGEST     parse the Pascal-VOC XML annotations -> one record per labelled fruit
2. CLEAN      drop unreadable images, clip boxes, drop tiny boxes and (near-)duplicate crops
3. RELABEL    9 raw classes -> 6 target classes  (fruit type x {fresh, rotten}); "normal_*" -> fresh
4. TRANSFORM  square crop around each box (+10 % context, grey padding) -> resize to 96x96
5. SPLIT      group-aware stratified split 70/15/15 (crops of the same photo never straddle splits)
6. CACHE      uint8 arrays + metadata CSV on disk so that training is fast and reproducible

Augmentation / normalisation are applied on-the-fly by ``dl.torch_data`` (training split only).
"""

from __future__ import annotations
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["fresh_apple", "rotten_apple", "fresh_banana", "rotten_banana", "fresh_orange", "rotten_orange"]
RAW_TO_TARGET = {
    "fresh_apple": "fresh_apple",
    "normal_apple": "fresh_apple",
    "rotten_apple": "rotten_apple",
    "fresh_banana": "fresh_banana",
    "normal_banana": "fresh_banana",
    "rotten_banana": "rotten_banana",
    "fresh_orange": "fresh_orange",
    "normal_orange": "fresh_orange",
    "rotten_orange": "rotten_orange",
}
IMG_SIZE = 96
MIN_SIDE_PX = 40  # boxes smaller than this are too small to judge freshness
CONTEXT = 1.10  # crop = 110 % of the longest box side


# --------------------------------------------------------------------------- #
# 1. Ingest
# --------------------------------------------------------------------------- #
def parse_voc(root):
    """Read every VOC annotation. Returns a DataFrame (one row per object)."""
    root = Path(root)
    rows = []
    for xml in sorted((root / "Annotations").glob("*.xml")):
        txt = xml.read_text()
        fname = re.search(r"<filename>(.*?)</filename>", txt).group(1)
        for obj in re.findall(r"<object>(.*?)</object>", txt, flags=re.S):
            name = re.search(r"<name>(.*?)</name>", obj).group(1).strip()
            box = [
                int(float(re.search(rf"<{t}>(.*?)</{t}>", obj).group(1))) for t in ("xmin", "ymin", "xmax", "ymax")
            ]
            rows.append(dict(image=fname, raw_class=name, xmin=box[0], ymin=box[1], xmax=box[2], ymax=box[3]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2-4. Clean / relabel / transform
# --------------------------------------------------------------------------- #
def square_crop(img, box, context=CONTEXT, size=IMG_SIZE):
    """Square crop centred on the box (grey padding outside the frame), resized to size x size."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * context
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    pad = s
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    crop = padded[b + pad : b + pad + s, a + pad : a + pad + s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def dhash(img, hash_size=8):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def build_cache(root, out_dir, seed=42, verbose=True):
    """Run the whole pipeline and write ``crops.npy`` + ``meta.csv`` + ``stats.json`` to ``out_dir``."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = parse_voc(root)
    log = {"raw_objects": int(len(df)), "raw_images": int(df.image.nunique())}

    crops, keep, hashes = [], [], []
    drop = dict(unreadable=0, too_small=0, duplicate=0, bad_box=0)
    cache_img = {}
    for i, r in df.iterrows():
        if r.image not in cache_img:
            cache_img = {r.image: cv2.imread(str(root / "JPEGImages" / r.image))}  # keep one image in memory
        img = cache_img[r.image]
        if img is None:
            drop["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        x0, y0, x1, y1 = max(0, r.xmin), max(0, r.ymin), min(w, r.xmax), min(h, r.ymax)  # clip to frame
        if x1 <= x0 or y1 <= y0:
            drop["bad_box"] += 1
            continue
        if min(x1 - x0, y1 - y0) < MIN_SIDE_PX:
            drop["too_small"] += 1
            continue
        crop = square_crop(img, (x0, y0, x1, y1))
        hsh = dhash(crop)
        if any((hsh != h2).sum() <= 1 for h2 in hashes[-400:]):  # near-identical to a recent crop
            drop["duplicate"] += 1
            continue
        hashes.append(hsh)
        crops.append(crop)
        keep.append(i)
    meta = df.loc[keep].reset_index(drop=True)
    meta["target"] = meta.raw_class.map(RAW_TO_TARGET)
    meta["label"] = meta.target.map({c: k for k, c in enumerate(CLASSES)})
    meta["source"] = np.where(meta.raw_class.str.startswith("normal"), "scene", "closeup")
    meta["fruit"] = meta.target.str.split("_").str[1]
    meta["state"] = meta.target.str.split("_").str[0]

    # 5. group-aware stratified split: 7 folds -> 5 train, 1 val, 1 test  (~71/14/14 %)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fold = np.zeros(len(meta), int)
    for k, (_, idx) in enumerate(sgkf.split(meta, meta.label, groups=meta.image)):
        fold[idx] = k
    meta["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))

    X = np.stack(crops).astype(np.uint8)
    np.save(out_dir / "crops.npy", X)
    meta.to_csv(out_dir / "meta.csv", index=False)
    log.update(
        dropped=drop,
        kept=int(len(meta)),
        class_counts=meta.target.value_counts().to_dict(),
        split_counts=meta.split.value_counts().to_dict(),
        split_by_class=meta.groupby(["split", "target"]).size().unstack(fill_value=0).to_dict(),
        source_counts=meta.source.value_counts().to_dict(),
    )
    (out_dir / "stats.json").write_text(json.dumps(log, indent=2))
    if verbose:
        print(json.dumps({k: v for k, v in log.items() if k != "split_by_class"}, indent=2))
    return X, meta, log


def load_cache(out_dir):
    out_dir = Path(out_dir)
    return np.load(out_dir / "crops.npy"), pd.read_csv(out_dir / "meta.csv")


if __name__ == "__main__":
    import sys

    build_cache(sys.argv[1], sys.argv[2])
