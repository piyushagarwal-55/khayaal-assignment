"""Identity by a vision transformer (DINOv2), used to DETECT morph frames and inside the gate.

DINOv2 (self-supervised ViT) embeds the face tube. We compare every frame with the mean
embedding of the clip's own on-model frames. A morph is a sudden identity DIP relative to
the frame's temporal neighbours - a laugh or a head turn changes slowly, a melted face
drops in one or two frames. (CCIP, the anime identity model, is kept out of the pipeline
and used only for evaluation.)
"""
import numpy as np

_M = {}


def _model(device):
    if "m" not in _M:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        _M["p"] = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        _M["m"] = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    return _M["p"], _M["m"]


def embed(tubes_bgr, device="cpu", batch=16):
    import torch
    from PIL import Image
    p, m = _model(device)
    out = []
    for k in range(0, len(tubes_bgr), batch):
        ims = [Image.fromarray(t[..., ::-1].copy()) for t in tubes_bgr[k:k + batch]]
        with torch.no_grad():
            e = m(**p(images=ims, return_tensors="pt").to(device)).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out)


def reference(emb, good_idx):
    r = emb[good_idx].mean(0)
    return r / np.linalg.norm(r)


def find_dips(sim, ok, radius=3, thr=0.12, max_run=4):
    """Frames whose identity drops `thr` below the median of their ok neighbours.
    Returns runs [(a, b)] of consecutive flagged frames, at most `max_run` long."""
    T = len(sim)
    flag = np.zeros(T, bool)
    for t in range(T):
        if not ok[t]:
            continue
        nb = [sim[j] for j in range(max(0, t - radius), min(T, t + radius + 1)) if j != t and ok[j]]
        if len(nb) >= 2 and np.median(nb) - sim[t] > thr:
            flag[t] = True
    runs, t = [], 0
    while t < T:
        if flag[t]:
            a = t
            while t + 1 < T and flag[t + 1]:
                t += 1
            if t - a + 1 <= max_run:
                runs.append((a, t))
        t += 1
    return runs


STYLE_TEXT = ["a clean 2d anime cel-shaded character face with sharp lineart",
              "a distorted melted blurry face",
              "a realistic semi-realistic painted face"]


def clip_realism(tubes_bgr, device="cpu", batch=16):
    """Zero-shot CLIP (ViT-B/32) probability that a face looks realistic rather than cel-shaded.
    On clip 1 the realistic profile (94-95) scores 0.24-0.29, every other face <= 0.14."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    if "clip" not in _M:
        _M["clip_p"] = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _M["clip"] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    p, m = _M["clip_p"], _M["clip"]
    out = []
    for k in range(0, len(tubes_bgr), batch):
        ims = [Image.fromarray(t[..., ::-1].copy()) for t in tubes_bgr[k:k + batch]]
        with torch.no_grad():
            x = p(text=STYLE_TEXT, images=ims, return_tensors="pt", padding=True).to(device)
            out.append(m(**x).logits_per_image.softmax(-1)[:, 2].cpu().numpy())
    return np.concatenate(out)
