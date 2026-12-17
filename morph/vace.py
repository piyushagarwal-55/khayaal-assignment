"""Wan2.1-VACE-1.3B video inpainting of the face tube (expert E1).

Memory plan for a 16 GB T4 (measured): the umT5-XXL text encoder alone is 12.5 GB,
so we encode the prompt first, free it, then load transformer + VAE (~6.6 GB peak).
The 97 frames are done as two overlapping 81-frame windows, cross-faded in the overlap.
"""
import gc
import numpy as np
import cv2
from PIL import Image

from .tube import TUBE, pts_to_tube
from .config import LM

MODEL = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
R = 480                       # VACE works in multiples of 16; 480 is its native 480p size
PROMPT = ("2D cel-shaded anime boy, white spiky hair, brass goggles on forehead, purple eyes, "
          "small mole on cheek, clean ink outlines, flat colours, hard-edged shadows")
NEG = ("realistic, photo, 3d render, skin texture, soft gradient, painterly, blurry, "
       "deformed face, extra eyes, eyes on hands")
REPAIR_LABELS = ("frontal", "profile", "partial", "tiny")


def repair_mask(rec, M):
    """Where VACE may repaint: the face hull, only on frames whose face is visible."""
    m = np.zeros((TUBE, TUBE), np.uint8)
    if rec["label"] in REPAIR_LABELS and rec["landmarks"]:
        p = pts_to_tube(rec["landmarks"], M)[LM["contour"] + LM["brow_l"] + LM["brow_r"]]
        c = p.mean(0)
        cv2.fillConvexPoly(m, cv2.convexHull((c + (p - c) * 1.1).astype(np.int32)), 255)
    return m


def _sheet_ref(sheet_rgb):
    w, h = sheet_rgb.size
    return sheet_rgb.crop((int(w * 0.67), 0, w, int(h * 0.62))).resize((R, R), Image.LANCZOS)


def run_vace_tube(tubes, records, Ms, sheet_rgb, steps=20, device_te="cuda:0", device="cuda:0", seed=0):
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    # 1) prompt embeddings, then free the 12.5 GB text encoder
    pte = WanVACEPipeline.from_pretrained(MODEL, transformer=None, vae=None, torch_dtype=torch.float16)
    pte.text_encoder.to(device_te)
    with torch.no_grad():
        pe, ne = pte.encode_prompt(prompt=PROMPT, negative_prompt=NEG, do_classifier_free_guidance=True,
                                   device=device_te, dtype=torch.float16)
    pe, ne = pe.to(device), ne.to(device)
    del pte; gc.collect(); torch.cuda.empty_cache()

    # 2) transformer (fp16, measured NaN-free on T4) + VAE (fp32, tiled)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(MODEL, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.float16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    pipe.to(device)

    N = len(tubes)
    masks = [repair_mask(r, M) for r, M in zip(records, Ms)]
    valid = [bool(m.any()) for m in masks]
    vid = [cv2.resize(cv2.cvtColor(t, cv2.COLOR_BGR2RGB), (R, R), interpolation=cv2.INTER_AREA) for t in tubes]
    msk = [cv2.resize(m, (R, R), interpolation=cv2.INTER_NEAREST) for m in masks]
    ref = _sheet_ref(sheet_rgb)

    win = 81 if N >= 81 else ((N - 1) // 4) * 4 + 1
    starts = sorted({0, N - win})
    acc = np.zeros((N, R, R, 3), np.float32)
    wsum = np.zeros((N, 1, 1, 1), np.float32)
    for s in starts:
        print(f"VACE window {s}..{s + win - 1}", flush=True)
        out = pipe(video=[Image.fromarray(v) for v in vid[s:s + win]],
                   mask=[Image.fromarray(m) for m in msk[s:s + win]],
                   reference_images=[ref], prompt_embeds=pe, negative_prompt_embeds=ne,
                   height=R, width=R, num_frames=win, num_inference_steps=steps, guidance_scale=5.0,
                   generator=torch.Generator("cpu").manual_seed(seed), output_type="np").frames[0]
        # triangular weights: a window counts most in its middle -> smooth cross-fade in the overlap
        w = 1.0 - np.abs(np.linspace(-1, 1, win)) * 0.9
        acc[s:s + win] += out * w[:, None, None, None]
        wsum[s:s + win] += w[:, None, None, None]
    del pipe, vae; gc.collect(); torch.cuda.empty_cache()

    res = (acc / np.maximum(wsum, 1e-6) * 255).clip(0, 255).astype(np.uint8)
    frames = [cv2.cvtColor(cv2.resize(f, (TUBE, TUBE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR) for f in res]
    return frames, valid
