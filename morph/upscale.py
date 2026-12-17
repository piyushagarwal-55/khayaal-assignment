"""2x upscale of whole frames with an anime super-resolution model.

Tried in order, so one failing download or model never stops the run:
  Real-ESRGAN animevideov3 (video-trained, temporally stable)  ->  APISR 2x  ->  Lanczos
The same model runs on every pixel of the frame, so the pasted face never
sits sharp on a blurry background.
"""
import os
import urllib.request
import numpy as np
import cv2

WEIGHTS = [
    ("realesr_animevideov3", 4, "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"),
    ("apisr_2x", 2, "https://github.com/Kiteretsu77/APISR/releases/download/v0.1.0/2x_APISR_RRDB_GAN_generator.pth"),
]


def _load(name, url, cache_dir):
    import spandrel
    path = os.path.join(cache_dir, name + ".pth")
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return spandrel.ModelLoader().load_from_file(path)


def upscale_frames(frames, cache_dir, device="cuda", scale=2):
    try:
        import torch
        dev = device if torch.cuda.is_available() else "cpu"
        for name, native, url in WEIGHTS:
            try:
                model = _load(name, url, cache_dir).to(dev).eval()
                out = []
                with torch.no_grad():
                    for f in frames:
                        x = torch.from_numpy(f[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).to(dev)
                        y = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()[..., ::-1]
                        y = (y * 255).round().astype(np.uint8)
                        if native != scale:
                            h, w = f.shape[:2]
                            y = cv2.resize(y, (w * scale, h * scale), interpolation=cv2.INTER_AREA)
                        out.append(y)
                print("upscaler:", name)
                return out, name
            except Exception as e:
                print(f"upscaler {name} failed, trying next:", repr(e)[:200])
    except ImportError:
        pass
    h, w = frames[0].shape[:2]
    print("upscaler: lanczos fallback")
    return [cv2.resize(f, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4) for f in frames], "lanczos"
