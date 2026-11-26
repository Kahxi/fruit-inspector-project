"""Train FruitNet and save the best checkpoint (Task 2.2 / 2.3).

python -m dl.train --cache outputs/cache --epochs 22 --out models/fruitnet.pt
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dl.data_pipeline import load_cache, CLASSES
from dl.torch_data import make_loaders, TRAIN_SIZE
from dl.model import FruitNet, count_parameters


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, preds, ys = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
            tot_loss += loss.item() * len(y)
            preds.append(out.argmax(1).numpy())
            ys.append(y.numpy())
    p, t = np.concatenate(preds), np.concatenate(ys)
    return tot_loss / len(t), float((p == t).mean()), float(f1_score(t, p, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/cache")
    ap.add_argument("--out", default="models/fruitnet.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    X, meta = load_cache(a.cache)
    loaders, info = make_loaders(X, meta, a.batch)

    counts = np.array(info["class_counts"], float)
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)  # inverse-frequency
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    model = FruitNet(n_classes=len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=len(loaders["train"])
    )
    print(
        f"params: {count_parameters(model):,} | train {len(loaders['train'].dataset)} "
        f"val {len(loaders['val'].dataset)} test {len(loaders['test'].dataset)}",
        flush=True,
    )

    hist, best = [], -1.0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tl, ta, tf = run_epoch(model, loaders["train"], criterion, optimizer, scheduler)
        vl, va, vf = run_epoch(model, loaders["val"], criterion)
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, train_f1=tf, val_loss=vl, val_acc=va, val_f1=vf))
        if vf > best:
            best = vf
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    classes=CLASSES,
                    mean=info["mean"],
                    std=info["std"],
                    input_size=TRAIN_SIZE,
                    epoch=ep,
                    val_f1=vf,
                    args=vars(a),
                ),
                a.out,
            )
        print(
            f"ep {ep:02d} | loss {tl:.3f}/{vl:.3f} | acc {ta:.3f}/{va:.3f} | macroF1 {tf:.3f}/{vf:.3f} "
            f"| {time.time() - t0:.0f}s{' *' if vf == best else ''}",
            flush=True,
        )
        Path(a.out).with_suffix(".history.json").write_text(json.dumps(hist, indent=1))
    print(f"best val macro-F1 {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
