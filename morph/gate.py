"""Gated fusion of the repair experts, per frame and per face region.

For every frame t, region r (eyes / mouth / skin) and expert k we compute a cost:

    cost = l_id * identity + l_fid * fidelity + l_tmp * flicker + l_sty * style

  identity  1 - purple-eye score (eyes only): is it Kiro?
  fidelity  1 - edge IoU with the original: did it keep the pose / acting / lines?
  flicker   how much more it changes from t-1 to t than the original does
  style     distance of its colours to the character-sheet palette (cel look)

A softmax over -cost gives the gate weights (logged). The final choice is a
Viterbi path with a switch penalty, so the chosen expert does not jump every
frame (switching itself would flicker), cross-faded over 3 frames.
An expert that is missing for a frame (None, crash, no GPU) has cost = inf.
"""
import numpy as np
import cv2

from .metrics import eye_purple_score

LAMBDA = {   # identity, fidelity, flicker, style
    "eyes":  (1.0, 0.4, 0.6, 0.3),
    "mouth": (0.0, 1.0, 0.6, 0.3),
    "skin":  (0.0, 0.5, 0.6, 0.6),
}
SWITCH_PENALTY = 0.15
TEMPERATURE = 0.1


def _edges(img):
    return cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 60, 140) > 0


def palette_from_sheet(sheet_rgb, k=16):
    """k-means colours of the sheet's face close-up (minus the grey background)."""
    w, h = sheet_rgb.size
    panel = np.asarray(sheet_rgb.crop((int(w * 0.67), 0, w, int(h * 0.62))).convert("RGB"))
    lab = cv2.cvtColor(panel[..., ::-1].copy(), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    bg = np.median(lab[: panel.shape[1] * 5], 0)                     # top rows = background
    lab = lab[np.linalg.norm(lab - bg, axis=1) > 12]
    lab = lab[np.random.default_rng(0).choice(len(lab), min(40000, len(lab)), replace=False)]
    _, _, centers = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                               3, cv2.KMEANS_PP_CENTERS)
    return centers


def palette_distance(img, mask, palette):
    m = mask > 0.5
    if m.sum() < 10:
        return 0.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)[m]
    d = np.linalg.norm(lab[:, None, :] - palette[None], axis=2).min(1)
    return float(np.clip(d.mean() / 40.0, 0, 1))


def costs_for(cands, orig, regions, lm_tubes, palette):
    """cands: {name: [tube or None]} ; returns {region: (T, K) cost array}, expert names."""
    names = list(cands)
    T = len(orig)
    out = {r: np.full((T, len(names)), np.inf) for r in LAMBDA}
    e_orig = [_edges(o) for o in orig]
    for t in range(T):
        if regions[t] is None:                       # no face to repair: only the original is allowed
            for r in LAMBDA:
                out[r][t, names.index("original")] = 0.0
            continue
        for k, n in enumerate(names):
            c = cands[n][t]
            if c is None:
                continue
            e_c = _edges(c)
            prev_c = cands[n][t - 1] if t > 0 and cands[n][t - 1] is not None else None
            for r, (l_id, l_fid, l_tmp, l_sty) in LAMBDA.items():
                m = regions[t][r] > 0.5
                if m.sum() < 10:
                    out[r][t, k] = 0.0 if n == "original" else np.inf
                    continue
                inter = (e_c & e_orig[t] & m).sum(); union = ((e_c | e_orig[t]) & m).sum()
                fid = 1.0 - (inter / union if union else 1.0)
                if prev_c is not None and t > 0:
                    d_c = np.abs(c[m].astype(np.float32) - prev_c[m].astype(np.float32)).mean() / 255
                    d_o = np.abs(orig[t][m].astype(np.float32) - orig[t - 1][m].astype(np.float32)).mean() / 255
                    tmp = max(0.0, d_c - d_o) * 5
                else:
                    tmp = 0.0
                ident = 0.0
                if r == "eyes" and l_id > 0:
                    s = eye_purple_score(c, lm_tubes[t])
                    ident = 1.0 - min(1.0, s / 0.6) if s is not None else 0.5   # 0.6 = typical on-model value
                sty = palette_distance(c, regions[t][r], palette)
                out[r][t, k] = l_id * ident + l_fid * fid + l_tmp * tmp + l_sty * sty
    return out, names


def softmax_weights(cost):
    z = -cost / TEMPERATURE
    z = z - np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1, keepdims=True)
    e = np.where(np.isfinite(cost), np.exp(z), 0.0)
    return e / np.maximum(e.sum(1, keepdims=True), 1e-12)


def viterbi(cost, penalty=SWITCH_PENALTY):
    """Cheapest expert sequence when switching experts costs `penalty`."""
    T, K = cost.shape
    c = np.where(np.isfinite(cost), cost, 1e6)
    acc, back = c[0].copy(), np.zeros((T, K), int)
    for t in range(1, T):
        trans = acc[:, None] + penalty * (1 - np.eye(K))          # [from, to]
        back[t] = trans.argmin(0)
        acc = trans.min(0) + c[t]
    path = [int(acc.argmin())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    return path[::-1]


def gate(costs, names, fade=3):
    """-> {region: (T, K) weights}, plus the softmax weights for the log."""
    weights, soft = {}, {}
    for r, C in costs.items():
        path = viterbi(C)
        W = np.zeros_like(C)
        W[np.arange(len(path)), path] = 1.0
        if fade > 1:                                               # cross-fade at switches
            kern = np.ones(fade) / fade
            W = np.stack([np.convolve(W[:, k], kern, mode="same") for k in range(W.shape[1])], 1)
            W = np.where(np.isfinite(C), W, 0.0)
            W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        weights[r], soft[r] = W, softmax_weights(C)
    return weights, soft


def remove_eye_pops(W_eyes, names, cands, lm_tubes, max_run=15, purple=0.2):
    """A fix must be sustainable in time. If the eyes switch to another expert for a short run and
    that run makes them purple while the output on BOTH sides of the run is not purple, the colour
    would pop in and out (clip 2: the original keeps 'shock eyes' with tiny pupils the whole time -
    acting, not a morph). Such runs are reverted to the original. Returns the frames reverted."""
    T = len(W_eyes)
    o = names.index("original")
    chosen = [int(np.argmax(w)) if w.sum() > 0 else o for w in W_eyes]

    def score(t):
        k = chosen[t]; c = cands[names[k]][t]
        if c is None or lm_tubes[t] is None:
            return None
        return eye_purple_score(c, lm_tubes[t])
    reverted, t = [], 0
    while t < T:
        if chosen[t] == o:
            t += 1; continue
        a = t
        while t + 1 < T and chosen[t + 1] != o:
            t += 1
        b = t; t += 1
        if b - a + 1 > max_run:
            continue
        inside = [s for s in (score(i) for i in range(a, b + 1)) if s is not None]
        left = next((s for s in (score(i) for i in range(a - 1, max(-1, a - 4), -1)) if s is not None), None)
        right = next((s for s in (score(i) for i in range(b + 1, min(T, b + 4))) if s is not None), None)
        if inside and np.mean(inside) >= purple and (left is None or left < purple) and (right is None or right < purple) \
                and not (left is None and right is None):
            for i in range(a, b + 1):
                W_eyes[i] = 0.0; W_eyes[i, o] = 1.0
            reverted += list(range(a, b + 1))
    return reverted
