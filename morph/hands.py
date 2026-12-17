"""Bonus: the same detect -> track -> tube -> detect-morph -> repair design, applied to hands.

Hands in clip 2 are 15-25 px gloved fists that keep changing shape (fist -> claw -> fingers).
1. Detect hands (imgutils anime hand detector, run at 2x because they are tiny); drop boxes on
   the head and implausible sizes.
2. Associate detections into tracks by nearest centre (gated by hand size), keep tracks seen
   in >= 8 frames, smooth each with the Kalman + RTS smoother, fill gaps <= 3 frames.
3. Cut a stabilised 128 px hand tube per frame.
4. DINOv2 identity of each hand tube vs. the track's own typical hand -> sudden dips = morph.
5. Rebuild dip frames from their good neighbours by RAFT flow interpolation (E5); keep only
   if DINOv2 agrees; paste back with a feathered ellipse.
"""
import cv2
import numpy as np

from .smoothing import rts_smooth
from .identity import embed, reference, find_dips
from .temporal import interpolate_run

HT = 128


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6)


def detect_hands_clip(frames):
    from PIL import Image
    from imgutils.detect import detect_hands, detect_heads
    out = []
    for f in frames:
        im = Image.fromarray(f[..., ::-1])
        big = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
        hands = [([v / 2 for v in b], float(s)) for b, _, s in detect_hands(big, conf_threshold=0.25)]
        heads = [list(b) for b, _, s in detect_heads(im)]
        out.append({"hands": hands, "heads": heads})
    return out


def track_hands(dets, conf=0.35, min_len=8, max_miss=4):
    tracks, active = [], []
    for t, d in enumerate(dets):
        cand = []
        for b, s in d["hands"]:
            side = max(b[2] - b[0], b[3] - b[1])
            if s < conf or not (8 <= side <= 90) or any(_iou(b, h) > 0.2 for h in d["heads"]):
                continue
            cand.append(b)
        used = set()
        for tr in active:
            lb = tr["obs"][tr["last"]]; c0 = np.array([(lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2])
            gate = 2.5 * max(lb[2] - lb[0], lb[3] - lb[1]) + 20
            best, bd = None, gate
            for k, b in enumerate(cand):
                if k in used: continue
                dd = np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - c0)
                if dd < bd: best, bd = k, dd
            if best is not None:
                used.add(best); tr["obs"][t] = cand[best]; tr["last"] = t
        for k, b in enumerate(cand):
            if k not in used:
                tr = {"obs": {t: b}, "last": t}; tracks.append(tr); active.append(tr)
        active = [tr for tr in active if t - tr["last"] <= max_miss]
    out = []
    for tr in tracks:
        if len(tr["obs"]) < min_len: continue
        t0, t1 = min(tr["obs"]), max(tr["obs"])
        cols = [[None] * (t1 - t0 + 1) for _ in range(4)]
        for t, b in tr["obs"].items():
            cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
            for j, v in enumerate((cx, cy, s, s)): cols[j][t - t0] = v
        sm = [rts_smooth(c, 4.0, 9.0) for c in cols[:3]]
        out.append({"t0": t0, "frames": list(range(t0, t1 + 1)),
                    "detected": [t in tr["obs"] for t in range(t0, t1 + 1)],
                    "centre": np.stack([sm[0], sm[1]], 1), "side": np.asarray(sm[2])})
    return out


def _M(cx, cy, side):
    s = HT / (2.2 * side)
    return np.array([[s, 0, HT / 2 - s * cx], [0, s, HT / 2 - s * cy]], np.float32)


def repair_hands(frames, tracks, device="cpu", log=None):
    out = [f.copy() for f in frames]
    H, W = frames[0].shape[:2]
    ell = np.zeros((HT, HT), np.float32); cv2.ellipse(ell, (HT // 2, HT // 2), (HT // 3, HT // 3), 0, 0, 360, 1, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), HT / 16)
    for k, tr in enumerate(tracks):
        Ms = [_M(c[0], c[1], s) for c, s in zip(tr["centre"], tr["side"])]
        tubes = [cv2.warpAffine(frames[t], M, (HT, HT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                 for t, M in zip(tr["frames"], Ms)]
        emb = embed(tubes, device=device)
        ok = np.array(tr["detected"])
        ref = reference(emb, np.nonzero(ok)[0]); sim = emb @ ref
        for a, b in find_dips(sim, ok, thr=0.10):
            if a - 1 < 0 or b + 1 >= len(tubes) or not ok[a - 1] or not ok[b + 1]:
                continue
            rep, _ = interpolate_run(tubes, tubes, a, b, device=device)
            if not rep:
                continue
            new = embed(list(rep.values()), device=device) @ ref
            for j, t in enumerate(rep):
                keep = bool(new[j] > sim[t] + 0.05)
                if log is not None:
                    log.append({"track": k, "frame": tr["frames"][t], "dino_before": round(float(sim[t]), 3),
                                "dino_interp": round(float(new[j]), 3), "kept": keep})
                if not keep: continue
                f = tr["frames"][t]; Mi = cv2.invertAffineTransform(Ms[t])
                patch = cv2.warpAffine(rep[t], Mi, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                a_ = cv2.warpAffine(ell, Mi, (W, H))[..., None]
                out[f] = np.clip(out[f] * (1 - a_) + patch * a_, 0, 255).astype(np.uint8)
    return out
