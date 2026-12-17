"""Run the whole pipeline on a free Kaggle GPU notebook (2x T4) - the setup used for the submitted results.

Attach as Kaggle inputs (all private):
  - this repository (as a dataset)
  - a dataset with morph_test_1.mp4, morph_test_2.mp4 and kiro_character_sheet.png
  - optional: the output of a notebook that ran train_lora.py (pytorch_lora_weights.safetensors)
Then run this file. Results land in /kaggle/working/out.
"""
import glob
import os
import shutil
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "-r",
                glob.glob("/kaggle/input/**/requirements.txt", recursive=True)[0]], check=True)

src = os.path.dirname(glob.glob("/kaggle/input/**/fix.py", recursive=True)[0])
repo = "/kaggle/working/repo"
shutil.copytree(src, repo, dirs_exist_ok=True)            # /kaggle/input is read-only
sheet = glob.glob("/kaggle/input/**/kiro_character_sheet.png", recursive=True)[0]
lora = (glob.glob("/kaggle/input/**/*lora*.safetensors", recursive=True) or [""])[0]
print("LoRA:", lora or "none (E2 runs without it)")

out = "/kaggle/working/out"
os.makedirs(out, exist_ok=True)
for n, extra in (("1", []), ("2", ["--hands"])):          # clip 1: faces (required); clip 2: + hands (bonus)
    clip = glob.glob(f"/kaggle/input/**/morph_test_{n}.mp4", recursive=True)[0]
    work = f"/kaggle/working/work{n}"
    r = subprocess.run([sys.executable, "fix.py", clip, f"{out}/clip{n}_fixed.mp4", "--sheet", sheet,
                        "--work", work, "--lora", lora] + extra, cwd=repo)
    for f in glob.glob(work + "/*.json"):                  # tracks, gate log
        shutil.copy(f, f"{out}/clip{n}_" + os.path.basename(f))
    print("clip", n, "exit", r.returncode, flush=True)
