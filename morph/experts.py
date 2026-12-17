"""Repair experts. Each returns a list of tube frames (or None where it has no opinion).

E0 original   : passthrough. Never hallucinates, keeps the acting. Weak at the morph itself.
E1 vace       : Wan2.1-VACE video inpainting of the whole tube at once, character sheet as
                reference. Strong identity + temporal consistency; can drift or hallucinate.
E3 eye_warp   : the eyes/brows of the best on-model frame, warped onto each frame's eye
                landmarks. Structurally exact, no generation. Fails for big pose changes.
"""
import os
import numpy as np
import cv2

from .config import LM
from .tube import TUBE, pts_to_tube


def expert_original(tubes):
    return list(tubes)


# ------------------------------------------------------------------ E3
def pick_reference(records):
    """The most on-model frontal frame: purple eyes, detector landmarks, centre of the clip."""
    cands = [r for r in records if r["label"] == "frontal" and r["lm_source"] == "det"
             and (r.get("eye_purple") or 0) >= 0.55]
    if not cands:
        cands = [r for r in records if r["label"] == "frontal" and r["landmarks"]]
    return min(cands, key=lambda r: r.get("ccip_head") or 1.0)["i"]


def eye_openness(tube, lm):
    """Share of visible eye-white (bright, unsaturated) pixels in the more open eye.
    On clip 1: open eyes >= 0.10, squinting / closed laughing eyes <= 0.09. Landmarks
    cannot tell this on tracked frames (they keep the anchor's eye shape)."""
    hsv = cv2.cvtColor(tube, cv2.COLOR_BGR2HSV)
    best = 0.0
    for eye in (LM["eye_l"], LM["eye_r"]):
        m = np.zeros(tube.shape[:2], np.uint8); p = lm[eye]; c = p.mean(0)
        cv2.fillConvexPoly(m, cv2.convexHull((c + (p - c) * 1.2).astype(np.int32)), 1)
        px = hsv[m > 0]
        if len(px):
            best = max(best, float(((px[:, 2] > 185) & (px[:, 1] < 60)).mean()))
    return best


def expert_eye_warp(tubes, records, Ms):
    ref = pick_reference(records)
    ref_tube, ref_lm = tubes[ref], pts_to_tube(records[ref]["landmarks"], Ms[ref])
    out = [None] * len(tubes)
    for i, r in enumerate(records):
        if r["label"] not in ("frontal", "partial") or not r["landmarks"]:
            continue
        if (r.get("visible") or 0) < 0.6:      # hands over the face (e.g. frame 88): never paint eyes on fists
            continue
        lm = pts_to_tube(r["landmarks"], Ms[i])
        if eye_openness(tubes[i], lm) < 0.095:  # squint / closed laugh: keep the acting, colour-only (E4) may still apply
            continue
        img = tubes[i].astype(np.float32)
        for eye, brow in ((LM["eye_l"], LM["brow_l"]), (LM["eye_r"], LM["brow_r"])):
            idx = eye + brow
            A, _ = cv2.estimateAffinePartial2D(ref_lm[idx].astype(np.float32), lm[idx].astype(np.float32))
            if A is None:
                continue
            warped = cv2.warpAffine(ref_tube, A, (TUBE, TUBE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            m = np.zeros((TUBE, TUBE), np.float32)
            p = lm[eye]; c = p.mean(0)
            cv2.fillConvexPoly(m, cv2.convexHull((c + (p - c) * 1.3).astype(np.int32)), 1.0)
            m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
            img = img * (1 - m) + warped.astype(np.float32) * m
        out[i] = np.clip(img, 0, 255).astype(np.uint8)
    return out, ref


# ------------------------------------------------------------------ E1
def expert_vace(tubes, records, Ms, sheet_rgb, cache_dir, steps=20, device_te="cuda:1", device="cuda:0"):
    """Wan2.1-VACE inpainting over the tube. Cached to disk; runs only with a GPU."""
    cache = os.path.join(cache_dir, "e1_vace.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return [z["frames"][i] if z["valid"][i] else None for i in range(len(tubes))]
    import torch
    if not torch.cuda.is_available():
        print("E1 skipped: no GPU and no cache at", cache)
        return [None] * len(tubes)
    from .vace import run_vace_tube
    frames, valid = run_vace_tube(tubes, records, Ms, sheet_rgb, steps=steps,
                                  device_te=device_te if torch.cuda.device_count() > 1 else device, device=device)
    np.savez_compressed(cache, frames=np.stack(frames), valid=np.array(valid))
    return [f if v else None for f, v in zip(frames, valid)]


# ------------------------------------------------------------------ E4
def iris_palette(tube, lm):
    """Median hue/saturation/value of the purple iris pixels in an on-model frame."""
    hsv = cv2.cvtColor(tube, cv2.COLOR_BGR2HSV)
    m = np.zeros(tube.shape[:2], np.uint8)
    for eye in (LM["eye_l"], LM["eye_r"]):
        cv2.fillConvexPoly(m, cv2.convexHull(lm[eye].astype(np.int32)), 1)
    px = hsv[m > 0]
    px = px[(px[:, 0] >= 125) & (px[:, 0] <= 165) & (px[:, 1] > 50)]
    return np.median(px, 0) if len(px) > 20 else np.array([138, 120, 150])


def sheet_iris(sheet_rgb):
    """Kiro's iris colour (OpenCV HSV median) from the character sheet's face close-up: the ground truth,
    also when a clip has no on-model frame at all (clip 2 never shows purple eyes)."""
    # the close-up panel shows Kiro laughing with closed eyes: the eye colour is on the FRONT panel's head
    panel = np.asarray(sheet_front_head(sheet_rgb))[..., ::-1]
    hsv = cv2.cvtColor(panel.copy(), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    px = hsv[(hsv[:, 0] >= 125) & (hsv[:, 0] <= 165) & (hsv[:, 1] > 50) & (hsv[:, 2] > 40)]
    return np.median(px, 0) if len(px) > 30 else None


def sheet_front_head(sheet_rgb):
    """Head of the front-view panel (open purple eyes), as fractions of the 1344x756 sheet."""
    w, h = sheet_rgb.size
    return sheet_rgb.crop((int(w * 0.097), int(h * 0.04), int(w * 0.238), int(h * 0.265)))


def expert_iris_recolour(tubes, records, Ms, ref, sheet_rgb=None):
    """OpenCV colour transfer: blue/grey iris pixels -> Kiro's purple, measured on the
    reference frame. Shape, lines and acting are untouched, so it is safe on any pose
    (profile, tiny, half-hidden) where a geometric warp would fail."""
    tgt = sheet_iris(sheet_rgb) if sheet_rgb is not None else None
    if tgt is None:
        tgt = iris_palette(tubes[ref], pts_to_tube(records[ref]["landmarks"], Ms[ref]))
    print("E4 iris target HSV:", np.round(tgt).tolist())
    out = [None] * len(tubes)
    for i, r in enumerate(records):
        if r["label"] not in ("frontal", "profile", "partial", "tiny") or not r["landmarks"]:
            continue
        lm = pts_to_tube(r["landmarks"], Ms[i])
        hsv = cv2.cvtColor(tubes[i], cv2.COLOR_BGR2HSV).astype(np.float32)
        m = np.zeros((TUBE, TUBE), np.float32)
        for eye in (LM["eye_l"], LM["eye_r"]):
            p = lm[eye]; c = p.mean(0)
            cv2.fillConvexPoly(m, cv2.convexHull((c + (p - c) * 1.15).astype(np.int32)), 1.0)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        sclera = (v > 185) & (s < 60)                                 # white of the eye, highlights
        ink = v < 28                                                  # pupil, lashes, line art
        cool = (h >= 70) & (h < 125) & (s > 12)                       # blue / teal / grey-blue iris
        grey = (s < 25) & (v < 150)                                   # desaturated grey iris (blurred frames)
        cand = (cool | grey) & ~sclera & ~ink & (m > 0)
        w = cv2.GaussianBlur(cand.astype(np.float32), (0, 0), 1.0) * m
        h2 = np.where(cand, tgt[0], h)                                # hue switched outright: no teal halfway hues
        s2 = s * (1 - w) + np.maximum(s, tgt[1]) * w
        hsv2 = np.stack([h2, s2, v], -1)
        out[i] = cv2.cvtColor(hsv2.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


# ------------------------------------------------------------------ E2
SD_MODELS = ["stablediffusionapi/anything-v5", "xyn-ai/anything-v4.0", "stable-diffusion-v1-5/stable-diffusion-v1-5"]
SD_PROMPT = ("Kiro, anime boy, 2d cel shading, flat colors, clean lineart, purple eyes, white spiky hair, "
             "brass goggles on forehead, small mole on cheek, consistent character")
SD_NEG = ("realistic, photo, 3d, blue eyes, grey eyes, extra eyes, sketch, hatching, noise, messy lines, blush, "
          "old, wrinkles, deformed, blurry, painterly, gradient shading")


def sheet_face(sheet_rgb):
    """IP-Adapter reference: the front-view head (eyes open), not the laughing close-up."""
    from PIL import Image
    im = sheet_front_head(sheet_rgb); side = max(im.size)
    c = Image.new("RGB", (side, side), im.getpixel((2, 2))); c.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return c.resize((512, 512), Image.LANCZOS)


def expert_sd(tubes, records, regions, sheet_rgb, cache_dir, strength=0.35, steps=25, device="cuda", lora=None,
              variants_for=(), seeds=(1234, 7, 42, 2024), strengths=(0.3, 0.35)):
    """Stable Diffusion 1.5 (anime) img2img on each repairable tube frame:
       - ControlNet canny (CNN encoder) on the ORIGINAL's OpenCV Canny edges: pose, lines and
         expression are locked, so only colours/details inside the lines can change;
       - IP-Adapter (CLIP ViT image encoder = transformer) with the sheet's face: identity;
       - low strength + the same seed every frame: little per-frame randomness (flicker).
    Cached; GPU only."""
    cache = os.path.join(cache_dir, "e2_sd.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return [z["frames"][i] if z["valid"][i] else None for i in range(len(tubes))], {}
    import torch
    if not torch.cuda.is_available():
        print("E2 skipped: no GPU and no cache at", cache)
        return [None] * len(tubes), {}
    from PIL import Image
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
    # fp32: SD1.5's VAE overflows to NaN (black frames) in fp16 on some inputs
    cn = ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_canny", torch_dtype=torch.float32)
    pipe = None
    for mid in SD_MODELS:
        try:
            pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                mid, controlnet=cn, torch_dtype=torch.float32, safety_checker=None)
            print("E2 base model:", mid); break
        except Exception as e:
            print("E2 base", mid, "failed:", repr(e)[:120])
    pipe = pipe.to(device)
    if lora and os.path.exists(lora):          # Kiro identity LoRA (train_lora.py), trained on the sheet + on-model frames
        pipe.load_lora_weights(os.path.dirname(lora), weight_name=os.path.basename(lora)); print("E2 Kiro LoRA loaded")
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
    pipe.set_ip_adapter_scale(0.4)
    pipe.set_progress_bar_config(disable=True)
    ref = sheet_face(sheet_rgb)
    out, valid = [], []
    for i, t in enumerate(tubes):
        if regions[i] is None:
            out.append(np.zeros_like(t)); valid.append(False); continue
        edges = cv2.Canny(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), 60, 140)
        g = torch.Generator(device).manual_seed(1234)
        img = pipe(SD_PROMPT, negative_prompt=SD_NEG, image=Image.fromarray(t[..., ::-1].copy()),
                   control_image=Image.fromarray(np.stack([edges] * 3, -1)), ip_adapter_image=ref,
                   strength=strength, num_inference_steps=steps, guidance_scale=6.0,
                   controlnet_conditioning_scale=0.8, generator=g).images[0]
        out.append(np.asarray(img.resize((TUBE, TUBE)))[..., ::-1].copy()); valid.append(True)
    # E8 best-of-N: extra samples (seeds x strengths) only for the frames the style rescue will judge
    variants = {}
    for i in variants_for:
        if regions[i] is None:
            continue
        t = tubes[i]
        edges = cv2.Canny(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), 60, 140)
        vs = []
        for st in strengths:
            for sd in seeds:
                g = torch.Generator(device).manual_seed(sd)
                img = pipe(SD_PROMPT, negative_prompt=SD_NEG, image=Image.fromarray(t[..., ::-1].copy()),
                           control_image=Image.fromarray(np.stack([edges] * 3, -1)), ip_adapter_image=ref,
                           strength=st, num_inference_steps=steps, guidance_scale=6.0,
                           controlnet_conditioning_scale=0.8, generator=g).images[0]
                vs.append(np.asarray(img.resize((TUBE, TUBE)))[..., ::-1].copy())
        variants[i] = vs
    np.savez_compressed(cache, frames=np.stack(out), valid=np.array(valid))
    del pipe; torch.cuda.empty_cache()
    return [f if v else None for f, v in zip(out, valid)], variants


# ------------------------------------------------------------------ E6
def _triangles(pts):
    """Delaunay triangles over the landmark points, as index triples."""
    r = cv2.boundingRect(pts.astype(np.float32))
    sub = cv2.Subdiv2D((r[0] - 2, r[1] - 2, r[2] + 4, r[3] + 4))
    for p in pts:
        sub.insert((float(p[0]), float(p[1])))
    tris = []
    for t in sub.getTriangleList():
        idx = []
        for k in range(3):
            d = np.linalg.norm(pts - t[2 * k:2 * k + 2], axis=1)
            if d.min() > 1.0:
                break
            idx.append(int(d.argmin()))
        if len(idx) == 3 and len(set(idx)) == 3:
            tris.append(idx)
    return tris


def _reinhard(src, ref, m):
    """Match src's Lab mean/std to ref's inside mask m (keeps the frame's lighting)."""
    a = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = m > 0.5
    for c in range(3):
        ms, ss = a[..., c][sel].mean(), a[..., c][sel].std() + 1e-6
        mr, sr = b[..., c][sel].mean(), b[..., c][sel].std() + 1e-6
        a[..., c] = (a[..., c] - ms) * (sr / ss) + mr
    return cv2.cvtColor(a.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def expert_identity_transfer(tubes, records, Ms, ref):
    """Character-identity specialist. The on-model reference face (same frame E3 uses) is warped
    onto every frame's 28 landmarks triangle by triangle (Delaunay piecewise-affine), so the face
    takes the current pose but Kiro's on-model proportions, eyes, nose and mole. Then:
      - its colours are matched to the frame (Reinhard in Lab), so lighting stays the frame's;
      - the ORIGINAL mouth is kept (expression = acting), and squinting / closed eyes are kept;
      - frames with hands over the face or no landmarks are skipped.
    The gate decides per region whether this is better than the original."""
    ref_tube = tubes[ref]
    ref_lm = pts_to_tube(records[ref]["landmarks"], Ms[ref]).astype(np.float32)
    out = [None] * len(tubes)
    for i, r in enumerate(records):
        if r["label"] not in ("frontal", "partial") or not r["landmarks"] or (r.get("visible") or 0) < 0.6:
            continue
        lm = pts_to_tube(r["landmarks"], Ms[i]).astype(np.float32)
        if eye_openness(tubes[i], lm) < 0.095:          # squint / closed laugh: acting, leave the face alone
            continue
        # shape check: the rigid points must be a similarity transform of the reference's (else the
        # landmarks are wrong - e.g. tracked through fists - and the warp would stretch the face)
        from .config import RIGID
        A, _ = cv2.estimateAffinePartial2D(ref_lm[RIGID], lm[RIGID])
        if A is None:
            continue
        eye_d = np.linalg.norm(lm[LM["eye_l"]].mean(0) - lm[LM["eye_r"]].mean(0)) + 1e-6
        resid = np.linalg.norm(ref_lm[RIGID] @ A[:, :2].T + A[:, 2] - lm[RIGID], axis=1).mean() / eye_d
        if resid > 0.12:
            continue
        warped = tubes[i].copy()                         # start from the frame: no black gaps between triangles
        for tri in _triangles(lm):
            s, d = ref_lm[tri], lm[tri]
            if abs(cv2.contourArea(d)) < 4:
                continue
            A = cv2.getAffineTransform(s, d)
            w = cv2.warpAffine(ref_tube, A, (TUBE, TUBE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            tm = np.zeros((TUBE, TUBE), np.uint8); cv2.fillConvexPoly(tm, d.astype(np.int32), 1)
            tm = cv2.dilate(tm, np.ones((3, 3), np.uint8))   # close 1-px seams between triangles
            warped[tm > 0] = w[tm > 0]
        face = np.zeros((TUBE, TUBE), np.float32)
        cv2.fillConvexPoly(face, cv2.convexHull(lm.astype(np.int32)), 1.0)
        face = cv2.erode(face, np.ones((5, 5), np.uint8))

        def hull(idx, g):
            p = lm[idx]; c = p.mean(0); m = np.zeros((TUBE, TUBE), np.float32)
            cv2.fillConvexPoly(m, cv2.convexHull((c + (p - c) * g).astype(np.int32)), 1.0); return m
        keep = hull(LM["mouth"], 1.6)                                   # acting: original mouth
        eyes = np.maximum(hull(LM["eye_l"] + LM["brow_l"], 1.3), hull(LM["eye_r"] + LM["brow_r"], 1.3))
        # occluders (gloves, hair strands): outside the eye areas, only replace pixels of the frame
        # that look like Kiro's skin (Lab distance to the reference's skin colour)
        lab = cv2.cvtColor(tubes[i], cv2.COLOR_BGR2LAB).astype(np.float32)
        skin_ref = np.median(lab[(face > 0) & (eyes == 0) & (keep == 0)], 0)
        skinlike = (np.linalg.norm(lab - skin_ref, axis=2) < 28).astype(np.float32)
        skinlike = cv2.morphologyEx(skinlike, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = np.clip(face - keep, 0, 1) * np.maximum(skinlike, eyes)
        if m.sum() < 200:
            continue
        warped = _reinhard(warped, tubes[i], m)
        m = cv2.GaussianBlur(m, (0, 0), 4)[..., None]
        out[i] = np.clip(tubes[i] * (1 - m) + warped * m, 0, 255).astype(np.uint8)
    return out
