"""Overlay floor boundaries on panoramas."""

import cv2
import numpy as np
import torch


def draw_floors_on_pano_cvpr(img_path, vs_pred, cs_gt=None, img=None):
    """Draw the paper's three-pixel prediction and reference boundaries in OpenCV BGR."""
    width = len(vs_pred if vs_pred is not None else cs_gt)
    if img is None:
        img = np.zeros((width // 2, width, 3), dtype=np.uint8)
    height = img.shape[0]

    for boundary, color in ((vs_pred, (240, 176, 0)), (cs_gt, (0, 223, 102))):
        if boundary is None:
            continue
        rows = torch.as_tensor(boundary).detach().cpu().numpy().reshape(-1)
        # Rays behind the camera are represented by rows beyond the bottom edge.
        cols = np.flatnonzero((rows > 0) & (rows <= 2 * (height - 1)))
        ys = rows[cols].astype(int)
        ys = np.minimum(ys, 2 * (height - 1) - ys)
        for delta in (-1, 0, 1):
            img[np.clip(ys + delta, 0, height - 1), cols] = color

    if not cv2.imwrite(str(img_path), img):
        raise OSError(f"Could not write panorama preview to {img_path}")
