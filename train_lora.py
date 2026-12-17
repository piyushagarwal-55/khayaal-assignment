"""Train the Kiro identity LoRA used by expert E2 (SD1.5 anime + ControlNet + IP-Adapter).

    python train_lora.py morph_test_1.mp4 --sheet kiro_character_sheet.png --tracks work/tracks.json

Data: the 3 character-sheet panels + the clip's own on-model frames (face tubes), 16 images.
No horizontal flips: Kiro's cheek mole is on one side. LoRA rank 16 on the U-Net attention
(q, k, v, out), 1200 steps, lr 1e-4, fp16 frozen weights / fp32 LoRA. ~10 min on a T4.
"""
import argparse, json, os, random
import numpy as np, cv2, torch
from PIL import Image
from morph.tube import tube_transforms, to_tube

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("--sheet", default="kiro_character_sheet.png")
ap.add_argument("--tracks", default="work/tracks.json", help="front-end output of fix.py for this clip")
ap.add_argument("--frames", default="41-53", help="on-model frames to learn from (purple eyes, frontal)")
ap.add_argument("--steps", type=int, default=1200); ap.add_argument("--out", default="weights")
A = ap.parse_args()
clip, sheet = A.clip, Image.open(A.sheet).convert("RGB")
R = json.load(open(A.tracks))["frames"]
cap = cv2.VideoCapture(clip); F = []
while True:
    ok, x = cap.read()
    if not ok: break
    F.append(x)
Ms = tube_transforms(R)
BASE = "kiro, anime boy, 2d cel shading, flat colors, clean lineart, white spiky hair, brass goggles on forehead, purple eyes, small mole on cheek"
data = []
f0, f1 = map(int, A.frames.split("-"))
for i in range(f0, f1 + 1):
    data.append((Image.fromarray(to_tube(F[i], Ms[i])[..., ::-1].copy()), BASE + ", face close-up, teal vest, fur collar"))
w, h = sheet.size
def pad(im):
    s = max(im.size); c = Image.new("RGB", (s, s), im.getpixel((2, 2))); c.paste(im, ((s - im.width) // 2, (s - im.height) // 2)); return c.resize((512, 512), Image.LANCZOS)
data.append((pad(sheet.crop((0, 0, w // 3, h))), BASE + ", full body, front view, standing"))
data.append((pad(sheet.crop((w // 3, 0, 2 * w // 3, h))), "kiro, anime boy, 2d cel shading, white spiky hair, brass goggles strap, back view, full body"))
data.append((pad(sheet.crop((int(w * 0.67), 0, w, int(h * 0.62)))), BASE + ", face close-up, character sheet"))
print("train images", len(data))

from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from diffusers.utils import convert_state_dict_to_diffusers
MODEL = "stablediffusionapi/anything-v5"
dev = "cuda"
pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, safety_checker=None).to(dev)
unet, vae, te, tok = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")
for m in (unet, vae, te): m.requires_grad_(False)
unet.add_adapter(LoraConfig(r=16, lora_alpha=16, init_lora_weights="gaussian", target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
params = [p for p in unet.parameters() if p.requires_grad]
for p in params: p.data = p.data.float()
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-2)
scaler = torch.cuda.amp.GradScaler()

def aug(im):
    s = random.uniform(0.8, 1.0); W = int(512 * s)
    x, y = random.randint(0, 512 - W), random.randint(0, 512 - W)
    im = im.crop((x, y, x + W, y + W)).resize((512, 512), Image.BICUBIC)
    a = (np.asarray(im).astype(np.float32) / 127.5 - 1.0)
    return torch.from_numpy(a).permute(2, 0, 1)[None]
with torch.no_grad():
    emb = {c: te(tok(c, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(dev))[0] for _, c in data}
STEPS = A.steps
unet.train()
for step in range(STEPS):
    im, cap_ = random.choice(data)
    with torch.no_grad():
        lat = vae.encode(aug(im).to(dev, torch.float16)).latent_dist.sample() * vae.config.scaling_factor
    noise = torch.randn_like(lat); t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
    noisy = sched.add_noise(lat, noise, t)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = unet(noisy, t, encoder_hidden_states=emb[cap_]).sample
    loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    if step % 100 == 0: print("step", step, "loss", round(loss.item(), 4), flush=True)
unet.eval()
os.makedirs(A.out, exist_ok=True)
StableDiffusionPipeline.save_lora_weights(A.out,
    unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)), safe_serialization=True)
os.replace(os.path.join(A.out, "pytorch_lora_weights.safetensors"), os.path.join(A.out, "kiro_lora.safetensors"))
print("saved", os.path.join(A.out, "kiro_lora.safetensors"))

