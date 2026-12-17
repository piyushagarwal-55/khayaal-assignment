"""Face tube: a stabilised, zoomed square crop of the face for every frame.

The morph happens because the face is tiny in the frame, so the generator
gave it very few latent tokens. Every expert works inside this tube, where
the face fills a TUBE x TUBE canvas, and the result is pasted back.
"""
import numpy as np
import cv2

from .config import LM

TUBE = 512          # tube resolution (pixels)
MARGIN = 1.7        # tube side = MARGIN * face box size (keeps hair edge + some context)


def tube_transforms(records):
    """One affine (frame -> tube) per frame, from the smoothed face box."""
    Ms = []
    for r in records:
        x0, y0, x1, y1 = r["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.08 * (y1 - y0)   # shift up a little to include the forehead
        side = MARGIN * max(x1 - x0, y1 - y0, 8)
        s = TUBE / side
        Ms.append(np.array([[s, 0, TUBE / 2 - s * cx], [0, s, TUBE / 2 - s * cy]], np.float32))
    return Ms


def to_tube(frame, M):
    return cv2.warpAffine(frame, M, (TUBE, TUBE), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def pts_to_tube(pts, M):
    p = np.asarray(pts, np.float32)[:, :2]
    return p @ M[:, :2].T + M[:, 2]


def region_masks(lm_tube):
    """Soft masks (TUBE x TUBE, 0..1) for the regions the gate decides separately."""
    def hull(idx, grow):
        p = lm_tube[idx]
        c = p.mean(0)
        p = c + (p - c) * grow
        m = np.zeros((TUBE, TUBE), np.float32)
        cv2.fillConvexPoly(m, cv2.convexHull(p.astype(np.int32)), 1.0)
        return m

    eyes = np.maximum(hull(LM["eye_l"] + LM["brow_l"], 1.35), hull(LM["eye_r"] + LM["brow_r"], 1.35))
    mouth = hull(LM["mouth"], 1.8)
    face = hull(LM["contour"] + LM["brow_l"] + LM["brow_r"], 1.05)
    skin = np.clip(face - eyes - mouth, 0, 1)
    k = max(3, int(0.03 * TUBE) | 1)
    feather = lambda m: cv2.GaussianBlur(m, (k, k), 0)
    return {"eyes": feather(eyes), "mouth": feather(mouth), "skin": feather(skin), "face": feather(face)}
