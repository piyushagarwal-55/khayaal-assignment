"""Shared front-end: find Kiro's face in every frame and describe it.

Steps
  1. detect faces + heads (imgutils, anime-trained)
  2. fuse them into ONE face box per frame and associate to a single track
  3. smooth the track forward+backward (Kalman RTS), which fills gaps
  4. 28 landmarks from the anime landmark model (zoomed for tiny faces),
     kept only if their rigid shape looks like a face
  5. CoTracker3 carries landmarks through frames where detection fails,
     and says which points are visible (hands, blur)
  6. label every frame: frontal / profile / partial / occluded / back / smear / tiny
"""
import numpy as np
import cv2
from PIL import Image

from .config import CFG, LM, RIGID
from .smoothing import smooth_boxes
from .metrics import eye_purple_score, ccip_head


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _rgb(f):
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------- 1-3 boxes
def detect_all(frames):
    from imgutils.detect import detect_faces, detect_heads
    raw = []
    for f in frames:
        im = _rgb(f)
        raw.append({"faces": [(list(map(float, b)), float(s)) for b, _, s in detect_faces(im)],
                    "heads": [(list(map(float, b)), float(s)) for b, _, s in detect_heads(im)]})
    return raw


def head_to_face_mapping(raw):
    """Learn where the face sits inside the head box, from frames that have both."""
    rel = []
    for r in raw:
        if r["faces"] and r["heads"]:
            fb = max(r["faces"], key=lambda t: t[1])[0]
            hb = max(r["heads"], key=lambda t: t[1])[0]
            hw, hh = hb[2] - hb[0], hb[3] - hb[1]
            rel.append([(fb[0] - hb[0]) / hw, (fb[1] - hb[1]) / hh, (fb[2] - hb[0]) / hw, (fb[3] - hb[1]) / hh])
    rel = np.median(np.array(rel), 0)

    def face_from_head(hb):
        hw, hh = hb[2] - hb[0], hb[3] - hb[1]
        return [hb[0] + rel[0] * hw, hb[1] + rel[1] * hh, hb[0] + rel[2] * hw, hb[1] + rel[3] * hh]
    return face_from_head, rel


def fuse_and_track(raw, face_from_head):
    """One fused observation per frame (or None), kept on a single track."""
    obs, source, prev = [None] * len(raw), [None] * len(raw), None
    for i, r in enumerate(raw):
        cands = [(b, s, "face") for b, s in r["faces"]] + \
                [(face_from_head(b), 0.8 * s, "head") for b, s in r["heads"]]
        if not cands:
            continue
        best = max(cands, key=lambda c: c[1] + (1.5 * iou(c[0], prev) if prev is not None else 0))
        if prev is not None and iou(best[0], prev) < 0.05 and best[1] < 0.6:
            continue                                        # weak and off-track: probably a fist
        agree = [c for c in cands if iou(c[0], best[0]) > 0.3]   # weighted box fusion
        w = np.array([c[1] for c in agree])
        obs[i] = (w[:, None] * np.array([c[0] for c in agree])).sum(0) / w.sum()
        source[i], prev = best[2], obs[i]
    return obs, source


# ---------------------------------------------------------------- 4 landmarks
def _normalise(p):
    p = p - p.mean(0)
    return p / (np.linalg.norm(p) + 1e-9)


def procrustes_resid(p, template):
    a = _normalise(p)
    u, _, vt = np.linalg.svd(a.T @ template)
    return float(np.linalg.norm(a @ (u @ vt) - template))


def detect_landmarks(frames, boxes, lmdet):
    H, W = frames[0].shape[:2]
    out = [None] * len(frames)
    for i, (f, b) in enumerate(zip(frames, boxes)):
        cands = []
        for p in lmdet(f):                                     # full frame first
            cands.append(p["keypoints"].copy())
        if (b[3] - b[1]) < CFG["tiny_face_px"] or not cands:     # zoom fallback
            m = 0.6 * max(b[2] - b[0], b[3] - b[1])
            X0, Y0 = int(max(0, b[0] - m)), int(max(0, b[1] - m))
            X1, Y1 = int(min(W, b[2] + m)), int(min(H, b[3] + m))
            z = CFG["zoom"]
            crop = cv2.resize(f[Y0:Y1, X0:X1], None, fx=z, fy=z, interpolation=cv2.INTER_LANCZOS4)
            for p in lmdet(crop):
                kp = p["keypoints"].copy()
                kp[:, 0] = kp[:, 0] / z + X0
                kp[:, 1] = kp[:, 1] / z + Y0
                cands.append(kp)
        # keep the prediction that belongs to OUR tracked face
        best = None
        for kp in cands:
            kb = [kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()]
            if iou(kb, b) > 0.15 and kp[:, 2].mean() > CFG["lm_conf"]:
                if best is None or kp[:, 2].mean() > best[:, 2].mean():
                    best = kp
        out[i] = best
    # shape check on rigid points only (open mouths are acting, not errors)
    good = [_normalise(k[RIGID, :2]) for k in out if k is not None]
    template = _normalise(np.median(np.stack(good), 0))
    resid = [None if k is None else procrustes_resid(k[RIGID, :2], template) for k in out]
    for i in range(len(out)):
        if resid[i] is not None and resid[i] > CFG["rigid_resid"]:
            out[i] = None
    return out, resid


# ---------------------------------------------------------------- 5 CoTracker
def track_landmarks(frames, det_lms, device):
    """Track every accepted landmark through the whole clip with CoTracker3 (offline).

    Each frame with detector landmarks is an anchor. For a frame without
    landmarks, every point is the visibility- and distance-weighted average of
    where the anchors' tracks put it.
    """
    import torch
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device).eval()
    anchors = [i for i, k in enumerate(det_lms) if k is not None]
    if len(anchors) > 20:                                     # cap the point count for T4 memory
        anchors = [anchors[int(j)] for j in np.linspace(0, len(anchors) - 1, 20)]
    queries = [[t, x, y] for t in anchors for x, y in det_lms[t][:, :2]]
    vid = torch.from_numpy(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]))
    vid = vid.permute(0, 3, 1, 2)[None].float().to(device)
    q = torch.tensor(queries, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        tracks, vis = model(vid, queries=q)
    tracks = tracks[0].cpu().numpy().reshape(len(frames), len(anchors), 28, 2)
    vis = vis[0].float().cpu().numpy().reshape(len(frames), len(anchors), 28)
    fused, vis_frac = [None] * len(frames), np.zeros(len(frames))
    for t in range(len(frames)):
        near = np.exp(-np.abs(t - np.array(anchors)) / CFG["track_tau"])[:, None]   # (A, 1) closer anchors count more
        vis_frac[t] = float((vis[t] * near).sum() / (near.sum() * 28))            # weighted share of visible points
        w = vis[t] * near                                                          # (A, 28)
        if w.sum() > 1e-3:
            pts = (w[..., None] * tracks[t]).sum(0) / (w.sum(0)[:, None] + 1e-9)
            fused[t] = pts
    return fused, vis_frac, vis


# ---------------------------------------------------------------- 6 labels
def sharpness(f, b):
    x0, y0, x1, y1 = [int(round(t)) for t in b]
    c = cv2.cvtColor(f[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(c, cv2.CV_64F).var()) if c.size else 0.0


def run_frontend(frames, sheet_rgb, device="cpu", use_tracker=True):
    from anime_face_detector import create_detector
    N = len(frames)
    raw = detect_all(frames)
    face_from_head, rel = head_to_face_mapping(raw)
    obs, source = fuse_and_track(raw, face_from_head)
    boxes = smooth_boxes(obs, CFG["kalman_q"], CFG["kalman_r"])

    lmdet = create_detector("yolov3", device=device)
    det_lms, resid = detect_landmarks(frames, boxes, lmdet)

    trk_lms, trk_vis = [None] * N, np.ones(N)
    if use_tracker:
        try:
            trk_lms, trk_vis, _ = track_landmarks(frames, det_lms, device)
        except Exception as e:                    # tracker is an improvement, never a single point of failure
            print("CoTracker failed, continuing without it:", repr(e)[:200])

    sharp = np.array([sharpness(f, b) for f, b in zip(frames, boxes)])
    sharp_med = float(np.median(sharp))
    ref_ix = [i for i in range(N) if det_lms[i] is not None]
    width_ref = np.median([np.ptp(det_lms[i][:, 0]) / (boxes[i][2] - boxes[i][0]) for i in ref_ix])

    records = []
    for i in range(N):
        b, fh = boxes[i], boxes[i][3] - boxes[i][1]
        lm = det_lms[i] if det_lms[i] is not None else trk_lms[i]
        lm_src = "det" if det_lms[i] is not None else ("track" if trk_lms[i] is not None else None)
        has_face_det = bool(raw[i]["faces"])
        face_ok = has_face_det and max(s for _, s in raw[i]["faces"]) >= 0.5
        vis = float(trk_vis[i]) if use_tracker else (1.0 if has_face_det else 0.0)
        if det_lms[i] is not None:
            vis = max(vis, 0.9)
        # a confident face detection lowers the bar: CoTracker under-reports visibility
        # on profiles (the far eye is hidden), but fists over the eyes stay near 0
        occl_thr = 0.15 if face_ok else CFG["min_visible"]

        if sharp[i] < CFG["smear_ratio"] * sharp_med:
            label = "smear"
        elif not face_ok and vis < 0.25 and fh >= CFG["tiny_face_px"]:
            label = "back"
        elif fh < CFG["tiny_face_px"]:
            label = "tiny"           # too small for the tracker to judge visibility
        elif vis < occl_thr:
            label = "occluded"
        elif lm is not None:
            el = lm[LM["eye_l"], :2].mean(0); er = lm[LM["eye_r"], :2].mean(0)
            ratio = np.linalg.norm(el - er) / (b[2] - b[0])
            label = "profile" if ratio < CFG["profile_eye_ratio"] else "frontal"
        else:
            label = "partial"

        rec = {"i": i, "label": label, "box": [round(float(t), 1) for t in b], "box_source": source[i],
               "visible": round(vis, 3), "sharpness": round(float(sharp[i]), 1),
               "lm_source": lm_src, "rigid_resid": None if resid[i] is None else round(resid[i], 3),
               "landmarks": None if lm is None else np.round(lm[:, :2], 1).tolist()}
        if lm is not None and label in ("frontal", "profile", "tiny", "partial"):
            rec["eye_purple"] = eye_purple_score(frames[i], lm)
        if label in ("frontal", "profile", "tiny", "partial"):
            rec["ccip_head"] = ccip_head(frames[i], b, sheet_rgb)
        records.append(rec)
    return {"cfg": CFG, "face_from_head": rel.tolist(), "frames": records}
