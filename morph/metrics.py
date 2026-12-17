"""Morph metrics. Each one measures a different way a face can morph.

eye_purple_score  identity cue from the sheet: Kiro's eyes are purple (morph turns them blue)
ccip_head         anime character-identity distance to the sheet (CCIP; lower = more like Kiro)
"""
import numpy as np
import cv2
from PIL import Image

from .config import LM, HUE_PURPLE, HUE_BLUE

_REF = {}


def eye_purple_score(frame_bgr, lm):
    """Share of the eye area that is saturated purple (Kiro's sheet eye colour).

    Calibrated on clip 1: purple-eye frames 41-51 score 0.60-0.74, the blue-eye
    morph frames 38-40 score 0.05-0.22 (their irises are small and grey-blue).
    Returns None when the eye area is too small to judge.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = np.zeros(frame_bgr.shape[:2], np.uint8)
    for eye in (LM["eye_l"], LM["eye_r"]):
        cv2.fillConvexPoly(m, cv2.convexHull(np.asarray(lm)[eye, :2].astype(np.int32)), 1)
    px = hsv[m > 0]
    if len(px) < 20:
        return None
    purple = (px[:, 0] >= HUE_PURPLE[0]) & (px[:, 0] <= HUE_PURPLE[1]) & (px[:, 1] > 50) & (px[:, 2] > 40)
    return round(float(purple.mean()), 3)


def _sheet_head(sheet_rgb):
    """The face close-up panel of the character sheet, cropped like a head (hair + goggles)."""
    if "head" not in _REF:
        from imgutils.detect import detect_heads
        w, h = sheet_rgb.size
        panel = sheet_rgb.crop((int(w * 0.67), 0, w, int(h * 0.62)))
        (a, b, c, d), _, _ = detect_heads(panel)[0]
        _REF["head"] = panel.crop((a, b, c, d))
    return _REF["head"]


def ccip_head(frame_bgr, face_box, sheet_rgb):
    """CCIP distance between the head around the face box and the sheet's head.

    CCIP needs hair and goggles in view to judge identity (a tight face crop
    loses that and stops separating the blue-eye frames), so we crop the head.
    """
    from imgutils.metrics import ccip_difference
    x0, y0, x1, y1 = face_box
    w, h = x1 - x0, y1 - y0
    H, W = frame_bgr.shape[:2]
    box = [max(0, x0 - 0.25 * w), max(0, y0 - 0.6 * h), min(W, x1 + 0.25 * w), min(H, y1 + 0.1 * h)]
    crop = frame_bgr[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
    if crop.size == 0:
        return None
    im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return round(float(ccip_difference(im, _sheet_head(sheet_rgb))), 4)


# ---------------------------------------------------------------- clip-level metrics
def rigid_jitter(records):
    """Shape change of the RIGID face points between consecutive frames, after removing
    head motion (similarity transform), divided by the inter-eye distance.
    Mouth points are excluded, so acting (laugh -> 'o') is not counted as morph."""
    from .config import RIGID
    vals = {}                      # frame t -> jitter of the pair (t, t+1)
    for a, b in zip(records[:-1], records[1:]):
        if a.get("lm_source") != "det" or b.get("lm_source") != "det":
            continue
        if a["label"] != "frontal" or b["label"] != "frontal":
            continue
        pa = np.asarray(a["landmarks"], np.float32)[RIGID]
        pb = np.asarray(b["landmarks"], np.float32)[RIGID]
        A, _ = cv2.estimateAffinePartial2D(pa, pb)
        if A is None:
            continue
        resid = np.linalg.norm(pa @ A[:, :2].T + A[:, 2] - pb, axis=1).mean()
        la = np.asarray(b["landmarks"])[LM["eye_l"]].mean(0); ra = np.asarray(b["landmarks"])[LM["eye_r"]].mean(0)
        vals[a["i"]] = float(resid / (np.linalg.norm(la - ra) + 1e-6))
    return vals


def flow_flicker(frames, records, device="cpu"):
    """Temporal warping error inside the face box: warp frame t+1 back to t with RAFT
    optical flow and measure what is left (0-255 scale). Real motion is explained by
    the flow; flicker and morphing are not. Occluded pixels are skipped (fwd-bwd check)."""
    import torch
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    w = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=w).to(device).eval()
    tf = w.transforms()
    H, W = frames[0].shape[:2]
    H8, W8 = H // 8 * 8, W // 8 * 8

    def T(f):
        return torch.from_numpy(cv2.resize(f, (W8, H8))[..., ::-1].copy()).permute(2, 0, 1)[None]
    errs = {}                      # frame t -> warp error of the pair (t, t+1)
    gy, gx = np.mgrid[0:H8, 0:W8].astype(np.float32)
    for t in range(len(frames) - 1):
        ra, rb = records[t], records[t + 1]
        if ra["label"] in ("back", "occluded") or rb["label"] in ("back", "occluded"):
            continue
        a, b = T(frames[t]), T(frames[t + 1])
        with torch.no_grad():
            x1, x2 = tf(a, b)
            fw = model(x1.to(device), x2.to(device))[-1][0].cpu().numpy()
            y1, y2 = tf(b, a)
            bw = model(y1.to(device), y2.to(device))[-1][0].cpu().numpy()
        mx, my = gx + fw[0], gy + fw[1]
        bimg = cv2.resize(frames[t + 1], (W8, H8)).astype(np.float32)
        warped = cv2.remap(bimg, mx, my, cv2.INTER_LINEAR)
        bwx = cv2.remap(bw[0], mx, my, cv2.INTER_LINEAR); bwy = cv2.remap(bw[1], mx, my, cv2.INTER_LINEAR)
        ok = (np.hypot(fw[0] + bwx, fw[1] + bwy) < 1.5)
        x0, y0, x1b, y1b = [v * (W8 / W if k % 2 == 0 else H8 / H) for k, v in enumerate(ra["box"])]
        box = np.zeros((H8, W8), bool)
        box[int(max(0, y0)):int(y1b), int(max(0, x0)):int(x1b)] = True
        m = box & ok
        if m.sum() < 20:
            continue
        aimg = cv2.resize(frames[t], (W8, H8)).astype(np.float32)
        errs[t] = float(np.abs(aimg - warped)[m].mean())
    return errs


def paired_mean(before, after):
    """Mean of a per-pair metric over the frame pairs measured on BOTH sides only."""
    keys = sorted(set(before) & set(after))
    if not keys:
        return None, None, 0
    return (round(float(np.mean([before[k] for k in keys])), 4),
            round(float(np.mean([after[k] for k in keys])), 4), len(keys))


def summarise(records):
    """Per-label means of eye purple and CCIP, plus the worst frame."""
    out = {}
    for lab in ("frontal", "profile", "partial", "tiny", "all_visible"):
        rs = [r for r in records if (r["label"] == lab) or (lab == "all_visible" and r["label"] in ("frontal", "profile", "partial", "tiny"))]
        ep = [r["eye_purple"] for r in rs if r.get("eye_purple") is not None]
        cc = [r["ccip_head"] for r in rs if r.get("ccip_head") is not None]
        out[lab] = {"frames": len(rs),
                    "eye_purple_mean": round(float(np.mean(ep)), 3) if ep else None,
                    "eye_purple_min": round(float(np.min(ep)), 3) if ep else None,
                    "ccip_mean": round(float(np.mean(cc)), 4) if cc else None,
                    "ccip_worst": round(float(np.max(cc)), 4) if cc else None}
    return out
