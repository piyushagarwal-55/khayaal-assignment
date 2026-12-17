"""Blend the gated experts inside the tube, lock the cel style, paste back into the 2x frame."""
import numpy as np
import cv2

from .tube import TUBE


def fuse_tube(t, cands, names, weights, regions, orig_tube):
    """Weighted mix of experts per region; outside the face the original is kept."""
    if regions is None:
        return orig_tube
    out = orig_tube.astype(np.float32)
    for r in ("skin", "eyes", "mouth"):
        mix = np.zeros_like(out)
        for k, n in enumerate(names):
            w = weights[r][t, k]
            if w > 0 and cands[n][t] is not None:
                mix += w * cands[n][t].astype(np.float32)
        a = regions[r][..., None]
        out = out * (1 - a) + mix * a
    return np.clip(out, 0, 255).astype(np.uint8)


def style_lock(tube, mask, palette, strength=0.35, max_dist=14.0):
    """Flatten face colour noise toward cel fills, without inventing texture.

    1. An edge-preserving filter (bilateral) removes the generator's colour noise
       but keeps ink lines and hard shadow edges.
    2. Each pixel is pulled a little toward the nearest sheet-palette colour,
       choosing the colour on the FILTERED image so neighbours agree (no speckle).
    """
    smooth = cv2.bilateralFilter(tube, 9, 25, 7)
    lab_s = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    d = np.linalg.norm(lab_s[:, None, :] - palette[None], axis=2)
    target, near = palette[d.argmin(1)], (d.min(1) < max_dist)
    lab_s = np.where(near[:, None], lab_s * (1 - strength) + target * strength, lab_s)
    locked = cv2.cvtColor(lab_s.reshape(tube.shape).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    a = mask[..., None].astype(np.float32)
    return np.clip(tube * (1 - a) + locked * a, 0, 255).astype(np.uint8)


def paste_back(frame_up, tube, face_mask, M, scale):
    """Inverse-warp the fixed tube into the upscaled frame with a feathered alpha."""
    M2 = M.copy()
    M2[:, :2] = M[:, :2] / scale                           # frame_up -> tube
    Minv = cv2.invertAffineTransform(M2)
    H, W = frame_up.shape[:2]
    face = cv2.warpAffine(tube, Minv, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    alpha = cv2.warpAffine(face_mask.astype(np.float32), Minv, (W, H), flags=cv2.INTER_LINEAR)
    k = max(3, int(0.01 * W) | 1)
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)[..., None]
    out = frame_up.astype(np.float32) * (1 - alpha) + face.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
