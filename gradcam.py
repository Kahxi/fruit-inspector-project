"""Grad-CAM (Selvaraju et al., 2017) for FruitNet - shows which pixels drove the prediction."""

import numpy as np
import torch
import torch.nn.functional as F
import cv2


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.layer = model, layer
        self.acts = self.grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, class_idx=None):
        """x: (1,3,H,W) normalised tensor. Returns (heatmap in [0,1] at input size, class_idx, probs)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        probs = F.softmax(logits, 1)[0].detach().cpu().numpy()
        idx = int(logits.argmax(1)) if class_idx is None else class_idx
        self.model.zero_grad()
        logits[0, idx].backward()
        w = self.grads.mean((2, 3), keepdim=True)  # channel importance
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, idx, probs


def overlay_heatmap(bgr, cam, alpha=0.45):
    cam = cv2.resize(cam, (bgr.shape[1], bgr.shape[0]))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1 - alpha, heat, alpha, 0)
