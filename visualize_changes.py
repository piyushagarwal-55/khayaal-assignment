"""Show what the pipeline changed in every frame. In the video the change is often too small or too fast to see.

    python visualize_changes.py original.mp4 fixed.mp4 --log fixed_gate_log.json --tracks work/tracks.json --out viz/clip1

Writes:
  <out>_changes.mp4      per frame: original | fixed (scaled back to input size) | change heatmap on the frame,
                         with the frame number, its label and which branch acted
  <out>_face_zoom.mp4    the same three panels, zoomed on the face
  <out>_sheet.jpg        contact sheet of the frames with the largest face change (zoomed, with heatmap)
  <out>_chart.png        change per frame inside the face vs the background, with the repair branches marked

Change = CIE Lab colour distance (Delta E 76) between the original and the fixed frame, after the fixed frame is
scaled back to the input size (INTER_AREA), the same way the metrics compare them. The 2x upscale alone leaves
a small change everywhere (the background line in the chart); repairs show up as bright blobs on the face.
"""
import argparse
import json

import cv2
import numpy as np

VMAX = 40.0          # Delta E mapped to the hottest colour
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out, cap.get(cv2.CAP_PROP_FPS) or 24


def delta_e(a, b):
    la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    la[..., 0] *= 100 / 255; lb[..., 0] *= 100 / 255          # OpenCV 8-bit Lab -> L in 0..100
    la[..., 1:] -= 128; lb[..., 1:] -= 128
    return np.linalg.norm(la - lb, axis=2)


def heat_overlay(frame, d):
    h = cv2.applyColorMap((np.clip(d / VMAX, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = np.clip(d / 12.0, 0, 1)[..., None] * 0.85                 # faint changes stay see-through
    g = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.6
    return (g * (1 - a) + h * a).astype(np.uint8)


def actions(log, n):
    """Per frame: list of short strings naming what acted."""
    act = [[] for _ in range(n)]
    for region, names in (log.get("chosen") or {}).items():
        for t, e in enumerate(names[:n]):
            if e != "original":
                act[t].append(f"{region}:{e}")
    for e in log.get("e5_temporal_repair", []):
        if e.get("kept"):
            act[e["frame"]].append("E5 interpolation")
    for e in log.get("e6_identity", []):
        if e.get("kept"):
            act[e["frame"]].append("E6 identity")
    for e in log.get("style_rescue", []):
        if e.get("kept"):
            act[e["frame"]].append("style rescue (E2+LoRA)")
    for t in log.get("eye_pops_reverted", []):
        act[t].append("eye pop reverted")
    for e in log.get("hands", []):
        if e.get("kept"):
            act[e.get("frame", 0)].append("hand repair")
    return act


def label_bar(w, lines, h=46):
    bar = np.full((h, w, 3), 24, np.uint8)
    for k, (txt, col) in enumerate(lines):
        cv2.putText(bar, txt, (10, 19 + 21 * k), FONT, 0.55, col, 1, cv2.LINE_AA)
    return bar


def panel_titles(w):
    bar = np.full((24, w * 3, 3), 40, np.uint8)
    for k, t in enumerate(("ORIGINAL", "FIXED (scaled to input size)", f"CHANGE heatmap (Delta E, 0-{int(VMAX)})")):
        cv2.putText(bar, t, (k * w + 8, 17), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return bar


def face_crop(img, box, scale=1.0, size=300):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [v * scale for v in box]
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.1 + 8 * scale
    a, b = int(max(0, cx - r)), int(min(W, cx + r))
    c, d = int(max(0, cy - r)), int(min(H, cy + r))
    return cv2.resize(img[c:d, a:b], (size, size), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original"); ap.add_argument("fixed")
    ap.add_argument("--log", required=True, help="gate log JSON written by fix.py")
    ap.add_argument("--tracks", required=True, help="tracks.json from fix.py's work dir (face boxes, labels)")
    ap.add_argument("--out", required=True, help="output prefix, e.g. viz/clip1")
    a = ap.parse_args()

    orig, fps = read(a.original)
    fixed, _ = read(a.fixed)
    n = min(len(orig), len(fixed))
    H, W = orig[0].shape[:2]
    R = json.load(open(a.tracks))["frames"]
    log = json.load(open(a.log))
    act = actions(log, n)

    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    four = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(a.out + "_changes.mp4", four, fps, (W * 3, H + 24 + 46))
    zs = 360
    zw = cv2.VideoWriter(a.out + "_face_zoom.mp4", four, fps, (zs * 3, zs + 24 + 46))
    face_mean, bg_mean, records = [], [], []
    for t in range(n):
        o = orig[t]
        f = cv2.resize(fixed[t], (W, H), interpolation=cv2.INTER_AREA)
        d = delta_e(o, f)
        box = R[t].get("box") if t < len(R) else None
        lab = R[t].get("label", "-") if t < len(R) else "-"
        m = np.zeros((H, W), bool)
        if box:
            x0, y0, x1, y1 = [int(v) for v in box]
            m[max(0, y0):y1, max(0, x0):x1] = True
        fm = float(d[m].mean()) if m.any() else 0.0
        bm = float(d[~m].mean())
        face_mean.append(fm); bg_mean.append(bm)
        hm = heat_overlay(o, d)
        if box:
            cv2.rectangle(hm, (x0, y0), (x1, y1), (255, 255, 0), 1)
        what = ", ".join(act[t]) if act[t] else "no repair (only style lock / stabiliser / 2x upscale)"
        col = (80, 220, 255) if act[t] else (180, 180, 180)
        info = [(f"frame {t:3d}   label: {lab}   face change {fm:5.1f}   background {bm:4.1f}  (Delta E)", (255, 255, 255)),
                (f"acted: {what}", col)]
        vw.write(np.vstack([panel_titles(W), np.hstack([o, f, hm]), label_bar(W * 3, info)]))
        if box:
            z = np.hstack([face_crop(o, box, 1, zs), face_crop(fixed[t], box, fixed[t].shape[1] / W, zs), face_crop(hm, box, 1, zs)])
        else:
            z = np.full((zs, zs * 3, 3), 30, np.uint8)
            cv2.putText(z, "no face in this frame", (zs, zs // 2), FONT, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        zw.write(np.vstack([panel_titles(zs), z, label_bar(zs * 3, info)]))
        records.append((t, lab, fm, box, what))
    vw.release(); zw.release()

    # contact sheet: frames where something acted, plus the largest face changes
    acted = [r for r in records if r[3] and act[r[0]]]
    others = sorted([r for r in records if r[3] and not act[r[0]]], key=lambda r: -r[2])
    pick = sorted((acted + others)[:max(12, len(acted))][:16], key=lambda r: r[0])
    s = 220
    tiles = []
    for t, lab, fm, box, what in pick:
        o = orig[t]; f = cv2.resize(fixed[t], (W, H), interpolation=cv2.INTER_AREA)
        hm = heat_overlay(o, delta_e(o, f))
        tile = np.hstack([face_crop(o, box, 1, s), face_crop(fixed[t], box, fixed[t].shape[1] / W, s), face_crop(hm, box, 1, s)])
        tiles.append(np.vstack([label_bar(s * 3, [(f"frame {t}  {lab}  face dE {fm:.1f}", (255, 255, 255)),
                                                   (what[:70], (80, 220, 255) if act[t] else (180, 180, 180))]), tile]))
    if tiles:
        cols = 2
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(a.out + "_sheet.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.2), dpi=120)
    x = np.arange(n)
    ax.plot(x, face_mean, color="#d1495b", lw=1.8, label="inside the face box")
    ax.plot(x, bg_mean, color="#8d99ae", lw=1.2, label="background (upscale noise only)")
    kinds = {"E5 interpolation": ("#2a9d8f", "E5 melted-face rebuild"), "eyes:": ("#7b2cbf", "eye repair (gate)"),
             "style rescue": ("#e9c46a", "style rescue"), "eye pop reverted": ("#264653", "eye pop reverted")}
    seen = set()
    for t in range(n):
        for key, (c, name) in kinds.items():
            if any(s_.startswith(key) for s_ in act[t]):
                ax.axvspan(t - 0.5, t + 0.5, color=c, alpha=0.25, label=None if name in seen else name, lw=0)
                seen.add(name)
    ax.set_xlabel("frame"); ax.set_ylabel("mean change (Delta E)")
    ax.set_xlim(0, n - 1); ax.set_ylim(bottom=0)
    ax.set_title("What changed in each frame: original vs fixed (fixed scaled back to input size)")
    ax.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(a.out + "_chart.png"); plt.close(fig)
    print("wrote", a.out + "_changes.mp4", a.out + "_face_zoom.mp4", a.out + "_sheet.jpg", a.out + "_chart.png")


if __name__ == "__main__":
    main()
