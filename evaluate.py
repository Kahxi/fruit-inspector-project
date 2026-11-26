"""Evaluate the trained FruitNet on the held-out test split (Task 2.3) and write figures + metrics.

python -m dl.evaluate --data /path/to/Fruit-freshness-detection-dataset-main
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, roc_auc_score

from dl.data_pipeline import load_cache, CLASSES
from dl.model import FruitNet
from dl.torch_data import make_transforms
from dl.gradcam import GradCAM, overlay_heatmap
from cv_engine import measure as M

OUT = Path("outputs")


def predict(net, X_rgb, mean, std, size):
    tf = make_transforms(mean, std, train=False)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_rgb), 128):
            xb = torch.stack([tf(x) for x in X_rgb[i : i + 128]])
            probs.append(torch.softmax(net(xb), 1).numpy())
    return np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/fruitnet.pt")
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    net = FruitNet(n_classes=len(CLASSES))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    X, meta = load_cache("outputs/cache")
    Xr = X[..., ::-1].copy()
    te = (meta.split == "test").values
    mt, Xt = meta[te].reset_index(drop=True), Xr[te]
    probs = predict(net, Xt, ck["mean"], ck["std"], ck["input_size"])
    y, p = mt.label.values, probs.argmax(1)

    res = dict(
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(y, p, average="macro"),
        weighted_f1=f1_score(y, p, average="weighted"),
        n_test=int(len(y)),
        report=classification_report(y, p, target_names=CLASSES, output_dict=True, zero_division=0),
    )
    fruit_true, fruit_pred = mt.fruit.values, np.array([CLASSES[i].split("_")[1] for i in p])
    state_true, state_pred = mt.state.values, np.array([CLASSES[i].split("_")[0] for i in p])
    res["fruit_type_accuracy"] = float((fruit_true == fruit_pred).mean())
    res["freshness_accuracy"] = float((state_true == state_pred).mean())
    rot_idx = [i for i, c in enumerate(CLASSES) if c.startswith("rotten")]
    p_rot = probs[:, rot_idx].sum(1)
    res["rotten_vs_fresh_auc"] = float(roc_auc_score(state_true == "rotten", p_rot))
    res["by_source_accuracy"] = {
        s: float((p[mt.source.values == s] == y[mt.source.values == s]).mean()) for s in ("closeup", "scene")
    }
    res["by_source_n"] = mt.source.value_counts().to_dict()
    for s in ("closeup", "scene"):
        m = mt.source.values == s
        res.setdefault("by_source_freshness_acc", {})[s] = float((state_true[m] == state_pred[m]).mean())

    # classical baseline: HSV decay ratio alone -> rotten vs fresh AUC (on the same test crops)
    ratios = np.array([M.decay_ratio(x[..., ::-1].copy(), np.ones(x.shape[:2], np.uint8))[0] for x in Xt])
    res["baseline_hsv_decay_auc"] = float(roc_auc_score(state_true == "rotten", ratios))

    # confusion matrix
    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels([c.replace("_", "\n") for c in CLASSES], fontsize=8)
    ax.set_yticklabels([c.replace("_", " ") for c in CLASSES], fontsize=8)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix (acc {res['accuracy']:.3f})")
    plt.tight_layout()
    plt.savefig(OUT / "figures/confusion_matrix.png", dpi=110)
    plt.close()
    res["confusion_matrix"] = cm.tolist()

    # training curves
    h = json.load(open(Path(a.model).with_suffix(".history.json")))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([r["train_loss"] for r in h], label="train")
    ax[0].plot([r["val_loss"] for r in h], label="val")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot([r["train_f1"] for r in h], label="train")
    ax[1].plot([r["val_f1"] for r in h], label="val")
    ax[1].set_title("Macro-F1")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures/training_curves.png", dpi=110)
    plt.close()

    # Grad-CAM gallery: 4 correct + 4 wrong
    tf = make_transforms(ck["mean"], ck["std"], train=False)
    cam = GradCAM(net, net.features[-1])
    wrong, right = np.where(p != y)[0][:4], np.where(p == y)[0][:: max(1, len(y) // 40)][:4]
    idxs = list(right) + list(wrong)
    fig, ax = plt.subplots(2, 4, figsize=(12, 7.2))
    for a_, i in zip(ax.ravel(), idxs):
        c, _, pr = cam(tf(Xt[i]).unsqueeze(0))
        a_.imshow(overlay_heatmap(cv2.resize(Xt[i][..., ::-1].copy(), (240, 240)), c)[..., ::-1])
        ok = p[i] == y[i]
        a_.set_title(
            f"true: {CLASSES[y[i]]}\npred: {CLASSES[p[i]]} ({pr.max():.2f})",
            fontsize=8,
            color="green" if ok else "red",
            pad=6,
        )
        a_.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "figures/gradcam_examples.png", dpi=110)
    plt.close()

    # sample of the training augmentation (for the report)
    from dl.torch_data import make_transforms as mk

    tr_tf = mk(ck["mean"], ck["std"], True)
    mean, std = np.array(ck["mean"]), np.array(ck["std"])
    fig, ax = plt.subplots(3, 6, figsize=(12, 6.2))
    for r in range(3):
        base = Xt[r * 40]
        ax[r, 0].imshow(base)
        ax[r, 0].set_title("original crop", fontsize=8)
        for c in range(1, 6):
            t = tr_tf(base).numpy().transpose(1, 2, 0) * std + mean
            ax[r, c].imshow(np.clip(t, 0, 1))
            ax[r, c].set_title("augmented", fontsize=8)
    for a_ in ax.ravel():
        a_.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "figures/augmentation_samples.png", dpi=110)
    plt.close()

    (OUT / "eval_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("report", "confusion_matrix")}, indent=1))
    print(classification_report(y, p, target_names=CLASSES, zero_division=0))


if __name__ == "__main__":
    main()
