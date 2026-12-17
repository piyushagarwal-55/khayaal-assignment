# Stop the Morph

AI-generated anime video has a well-known flaw: faces slowly turn into someone else. The eyes change colour, the face melts for a frame, or it suddenly looks like a realistic painting instead of a cartoon. Upscaling doesn't help, because it only makes the broken face sharper.

This project fixes that. Give it a clip:

```bash
python fix.py input.mp4 output.mp4
```

You get back a video at **2× resolution** where Kiro's face stays Kiro: the same eyes, the same face, and the same flat cel-shaded style, with no flicker and no visible seams.

| | Clip 1 vs original | Clip 1 vs upscale only | Clip 2 vs original |
|---|---|---|---|
| Face shape jitter | **−6.5%** | **−16.8%** | **−11.7%** |
| Flicker | **−8.6%** | **−19.1%** | **−13.7%** |
| Identity distance to the character sheet | +3.8% (see §4) | — | **−3.3%** |

"Upscale only" is the same 2× anime upscaler with no repair at all. It makes the face *worse* (jitter +12%, flicker +13%), which is the brief's point: a sharper broken face is still a broken face.

The rest of this README tells the story in order: what was broken, the idea, how the system is built, what it achieved, and what failed along the way.

---

## 1. What was actually broken

Before writing any code, I went through clip 1 frame by frame next to the character sheet. Kiro is easy to recognise by his **purple eyes**, a small mole on his cheek, brass goggles and white spiky hair. Here is what happens to him:

| Frames | What I saw | Is it a morph? |
|---|---|---|
| 0–28 | He's far away; his face is only 13–36 pixels tall | No, just small |
| 29–36 | He laughs with his eyes squeezed shut | No, that's acting |
| **33–34** | **His face melts into a blur** for two frames | **Yes** |
| **37–40** | **His eyes turn blue** | **Yes** |
| 41–55 | On-model; his mouth goes from a laugh to an "o" | No, that's acting |
| 56–70 | He spins, and we see the back of his head | No face to fix |
| 71–88 | His fists cover his face | No face to fix |
| 89–93, 96 | Motion-blur "smear" frames during a head whip | No, it's an animation technique |
| **94–95** | **His profile turns realistic**, like a painting | **Yes** |

Two things stood out:

1. **The real cause is that the face is tiny.** At 480p the video generator spent very few pixels on Kiro's face, so it couldn't hold onto his identity. Any fix has to work on a bigger version of the face.
2. **Most "changes" are not morphs.** Laughing, closing his eyes, covering his face and smear frames are all intended. A tool that "fixes" those would ruin the animation. So the system must know **when not to touch a frame** just as well as how to fix one.

---

## 2. The idea

Different morphs need different fixes. Blue eyes need a colour fix. A melted face needs to be rebuilt from the frames around it. A realistic face needs to be redrawn in the anime style. One model can't do all of that well, and if everything depends on one model, one bad output ruins the video.

So the system works like a small team:

1. **Detectors** look at every frame and say *which kind* of morph it has, if any.
2. Several **repair experts** each propose a fix, in parallel.
3. A **gate** picks the best proposal for each part of the face (eyes, mouth, skin) in each frame, while keeping the choices smooth over time.
4. Every big repair must pass an **acceptance test**. If the fix isn't measurably better, the original frame is kept.

This way a bad expert can never break the output. Its proposal just doesn't get picked.

---

## 3. The architecture

![Architecture](docs/figures/architecture.png)

*(The diagram is written in Mermaid: [`docs/architecture.mmd`](docs/architecture.mmd).)*

Here is what each stage does, following one frame through the system.

### ① Find the face and understand the frame
`morph/frontend.py`

- An anime-trained detector (imgutils YOLO) finds Kiro's face and head. A **Kalman filter with RTS smoothing** turns the jumpy boxes into a smooth track. Because the whole clip is known, it can use future frames as well as past ones.
- An anime landmark model finds **28 points** on the face (eyes, brows, nose, mouth, jaw).
- **CoTracker3**, a transformer that tracks points through the whole video, follows those points through frames where detection fails. It also tells us **which points are visible**, which is how we know a fist is covering the face.
- Every frame gets a label. *Frontal, profile, partial* and *tiny* frames can be repaired. *Occluded, back of head* and *smear* frames are left exactly as they are.

### ② Zoom in on the face
`morph/tube.py`

Each frame's face is cut out into a steady **512×512 crop**, the "face tube". This fixes the root cause: inside the tube the face has plenty of pixels to work with. All repairs happen here, and the result is pasted back at the end.

### ③ Detect what kind of morph it is
`morph/metrics.py`, `morph/identity.py`

| Detector | How it works | What it catches |
|---|---|---|
| **Eye colour** | OpenCV measures how much of the eye area is Kiro's purple | Blue eyes: 0.00–0.11, versus 0.43–0.59 when correct |
| **Identity dip** | **DINOv2** (a vision transformer) compares each face to the clip's best frames. A *sudden* drop compared with the neighbouring frames means a morph | Melted face: 0.45, between neighbours at about 0.72 |
| **Realism** | **CLIP** answers "does this look like a realistic painting or a cel-shaded cartoon?" | Realistic profile: 0.41, versus ≤ 0.14 for normal frames |

### ④ Propose repairs in parallel
`morph/experts.py`

| Expert | What it does | Built with |
|---|---|---|
| **E0 Original** | Keeps the frame as it is. Often the right answer | — |
| **E3 Eye warp** | Copies the eyes from Kiro's best frame and warps them onto the current eye position | OpenCV |
| **E4 Iris recolour** | Changes only the iris colour to the purple measured from the character sheet | OpenCV |
| **E2 Anime redraw** | Redraws the face in anime style with Stable Diffusion 1.5. A **Kiro LoRA I trained** keeps his identity, **ControlNet** locks the original lines so the pose can't change, and **IP-Adapter** shows it the character sheet | Diffusion (CNN + transformers) |
| **E6 Identity transfer** | Warps Kiro's best face onto the current pose, triangle by triangle | OpenCV |
| **E1 Video model** | Wan2.1-VACE video inpainting. Optional, off by default (see §5) | Video diffusion transformer |

Each expert has guards. For example, E3 only touches **open** eyes on a **visible** face, so it never opens a laughing squint and never paints eyes onto a fist.

### ⑤ The gate picks the best proposal
`morph/gate.py`

For every frame and every face region, each proposal gets a cost made of four parts:

- **identity:** does it look like Kiro?
- **fidelity:** does it keep the original lines and pose?
- **flicker:** does it change more than the original did?
- **style:** does it use the character sheet's colours?

Picking the cheapest proposal in each frame separately would make the face jump between experts. So the gate uses the **Viterbi algorithm** with a penalty for switching, and crossfades over 3 frames when it does switch. A final filter removes short colour "pops", where the eye colour flips for a few frames and then flips back.

### ⑥ Whole-face repairs, each with an acceptance test
`fix.py`, `morph/temporal.py`

- **Melted face → E5 temporal repair.** The good frames before and after the melt are blended into the gap along **RAFT optical flow**, which is how slow-motion interpolation works. It is kept only if DINOv2 says the face is clearly more like Kiro (+0.05). It is skipped when the motion is too fast, because that would create a ghost image.
- **Realistic face → style rescue.** E2 produces **9 different anime redraws**. One is accepted only if CLIP says it's *less* realistic **and** DINOv2 says it's *more* like Kiro. Among the ones that pass, the one that changes the frame least wins.

### ⑦ Finish: style, stability, 2×
`morph/compose.py`, `morph/temporal.py`, `morph/upscale.py`

1. **Style lock:** a bilateral filter removes colour noise, and colours are pulled gently toward the sheet's palette. This keeps the fills flat.
2. **Temporal stabiliser:** the previous output is warped along RAFT flow and blended in, but only where the original video was still. This removes small per-frame noise without freezing real motion like a mouth opening.
3. **Paste back** the repaired face into the frame *at input size*, with a soft-edged mask, so there are no seams or boxes.
4. **2× upscale** of the whole frame, face included, with **Real-ESRGAN animevideov3**, a model trained on anime *video*. Because the face goes through the upscaler with the rest of the picture, its lines are as crisp as everything around it.
5. **Final stabiliser** on the 2× frames, to remove the flicker the upscaler adds.

The stabiliser strengths were chosen by a sweep on clip 1 (see §4): the strongest setting that left no visible ghost on the face.

---

## 4. Results

### How I measured, and why it's fair

I used four numbers. All of them compare the **same frames with the same labels**, before and after, with the output scaled back down to the input size so the higher resolution can't help it.

| Metric | What it tells you | Better |
|---|---|---|
| **CCIP identity distance** | How different the face is from the character sheet, judged by an anime character-recognition model. **This model is never used inside the pipeline**, so the system can't "cheat" against it | lower |
| **Face shape jitter** | How much the eyes, nose and jaw move *relative to each other* between frames. Head movement and the mouth are excluded, because those are acting | lower |
| **Flicker** | How much of the change between frames is *not* explained by real motion (RAFT optical flow) | lower |
| **Eye colour** | How much of the eye area is Kiro's purple | higher |

### Clip 1: the required clip

| Metric | Original | Upscale only (control) | **Fixed** | vs original | vs upscale only |
|---|---|---|---|---|---|
| Identity distance (CCIP, frontal frames) | 0.1459 | 0.1468 | 0.1514 | +3.8% | +3.1% |
| Face shape jitter | 0.0292 | 0.0328 | **0.0273** | **−6.5%** | **−16.8%** |
| Flicker | 14.64 | 16.55 | **13.39** | **−8.6%** | **−19.1%** |
| Eye colour (frontal frames) | 0.263 | 0.245 | **0.293** | **+11%** | **+20%** |
| Face sharpness at 2× (higher = crisper) | — | 878 | 618 | — | 70% of the upscaler's |

The last row is a guard: a "fix" that blurs the face would win on jitter and flicker for free. The fixed face keeps 70% of the upscaler's sharpness and stays sharper than the original (Laplacian 1947 → 2810 at input size).

Each morph from §1, and what happened to it:

| Morph | Frames | Caught by | Fixed by | Before → after |
|---|---|---|---|---|
| Eyes turn blue | 37–40 | Eye colour | E3 eye warp | eye colour **0.04 → 0.48** |
| Face melts | 33–34 | DINOv2 identity dip | E5 interpolation | identity **0.45 → 0.75** and **0.53 → 0.68** |
| Profile turns realistic | 95 | CLIP realism | Style rescue | realism **0.41 → 0.24** |
| Profile turns realistic | 94 | CLIP realism | *not fixed*: none of the 9 redraws passed the test | — |
| Laughing squint, fists, back of head, smears | various | Frame labels | *left alone on purpose* | — |

![Change per frame, clip 1](docs/figures/clip1_change_chart.png)

The chart shows how much each frame changed. The grey line is the background, which only went through the 2× upscale. The red line is the face. It sits a little above the background everywhere, because the stabiliser smooths every face frame, and it peaks only at the three repairs.

### Clip 2: the bonus clip

| Metric | Before | After | Change |
|---|---|---|---|
| Identity distance (CCIP) | 0.1347 | **0.1303** | **−3.3%** |
| Face shape jitter | 0.0342 | **0.0302** | **−11.7%** |
| Flicker | 10.88 | **9.39** | **−13.7%** |

On this clip Kiro has wide "shock" eyes on every frame. That's acting, so there is nothing to recolour. At first the gate wanted to paint purple irises on a few frames, which would have made the colour flash in and out. The pop filter caught that and reverted it.

**Hands** (bonus): the system detects and tracks the gloved hands (2 stable tracks), but it doesn't fix them yet. The hand morph (fist → claw → fingers) happens gradually, and my detector only catches sudden changes. See §5.

**Feet** (bonus): not attempted. The anime detector I use has no foot class, the boots are often cut off by the frame edge, and during the run they are mostly motion blur, so there is no stable track to repair. The plan is in §6.

### An honest note on the numbers

- Two identity measures disagree on the melted frames 33–34. DINOv2, and my own eyes, say the rebuilt face is much better. CCIP says it's slightly worse. CCIP also scored the *melted* original as better than the sharp frames around it, so it doesn't see melting well. I report both instead of picking the one that agrees with me.
- On clip 1, CCIP gets slightly worse (+3.8%). Part of that is the upscaler alone (+0.6% in the control), and part is the stronger stabiliser: when I made it stronger, jitter and flicker fell and CCIP rose a little. I chose stability, because flicker is what the brief asks to remove and what a viewer sees first. An earlier, weaker version kept CCIP equal (0.1456) but removed only 2.5% of the flicker and left the face blurry (next point).
- **My earlier submitted version had a blurry face.** I pasted the repaired 512 px face *after* upscaling, so the face never went through the anime upscaler and was visibly softer than the rest of the frame (sharpness 393 vs the upscaler's 878). Pasting it before upscaling fixed that (618) and is now the default.

### How I got here: every full run

| Run | What changed | CCIP ↓ | Jitter ↓ | Flicker ↓ | What I learned |
|---|---|---|---|---|---|
| *original* | | *0.1459* | *0.0292* | *14.64* | |
| 1 | Eye warp + VACE video model | — | — | 15.21 | The gate rejected VACE on every frame |
| 2 | + iris recolour, SD redraw, APISR upscaler | — | 0.033 | 23.28 | APISR is sharp but **adds 59% flicker** |
| 3 | Real-ESRGAN anime *video* upscaler | 0.157 | 0.0277 | 14.97 | Flicker back to normal |
| 4 | + DINOv2 detector + E5 interpolation | 0.157 | 0.0277 | 14.98 | The melted face is rebuilt |
| 5 | + Kiro LoRA, style rescue, blink guard | 0.143 | 0.0279 | 15.12 | First real identity improvement |
| 6–9 | + sheet colours, ghost guard, pop filter | **0.1434** | 0.0280 | 15.15 | Clean on both clips, but flicker +3.5% |
| 10 | + E6, final stabiliser, 9-sample rescue | 0.1493 | 0.0269 | 14.29 | Flicker fixed, but the rescue chose a bad sample |
| 11 | Rescue picks the **least-change** sample | 0.1456 | 0.0269 | 14.28 | Every metric equal or better, but the face is soft |
| 12 | Upscale-only control + stabiliser sweep | 0.1468 | 0.0260 | 12.38 | Stronger stabiliser works, but the face is still soft |
| 13 | Paste the face **before** upscaling | 0.1500 | 0.0300 | 14.59 | Face as crisp as the frame; the upscaler adds flicker back |
| **14** | Stronger final stabiliser for the crisp face | 0.1514 | **0.0273** | **13.39** | **Final: crisp, −19% flicker vs upscale only, no visible ghost** |

*Runs 1–2 compared "before" and "after" on different frames, which wasn't fair, so their identity numbers aren't shown. From run 3 on, everything is measured on the same frames.*

---

## 5. What didn't work, and why

**Ideas that failed**

- **The big video model (Wan2.1-VACE).** It's the most powerful model I tried, and it lost. It took 40 minutes on two GPUs, then smudged the face near the fists and turned the head whip into mush. The gate scored it worse than the simple experts on every frame, so it never reached the output. That is the design working as intended, but it also showed that a 1.3B video model at 480p isn't reliable for a face this small. It stays available as an option.
- **APISR, a sharper upscaler.** It looked better on single frames, but it processes each frame on its own, so it added **59% flicker**. A model trained on video (Real-ESRGAN animevideov3) fixed that.
- **E6 identity transfer** (warp the perfect face onto every frame). It works mechanically, but once the eyes are fixed, the rest of Kiro's face is already on-model. Its improvement (+0.01) never passed the bar (+0.02), so it never changed the output. It would matter for a clip where the whole face drifts.
- **An even stronger stabiliser.** One more step of strength took clip 1's flicker down another 10% (to 12.04), the best number I got. But a faint ghost of the laughing mouth appeared under the "o" mouth on frames 41–45. A number that improves by drawing a ghost is not a fix, so I kept the weaker setting.
- **Plate lock (`--plate-lock`, off by default).** I tried blending the on-model reference face into *every* frontal frame, not only the broken ones, so all frames share one face design. The eyes became more consistent, but the nose and mouth doubled on frame 53, flicker did not improve, and the held-out identity judge scored it slightly worse (CCIP 0.150 → 0.154). So it stays in the code as an option, off by default.
- **Picking the "most anime" redraw.** When the rescue picked the redraw CLIP liked best, it chose a glittery, smeared face that scored well and looked worse. Pushing hard against a judge model finds its blind spots. Choosing the redraw that changes the frame least fixed it.
- **Hands.** Detection and tracking work, but the hand morph is gradual, and my detector only catches sudden drops.
- **Feet.** Not attempted: no foot detector for anime, boots leave the frame, and most running frames are motion blur.

**Mistakes that taught me something**

- **An unfair metric.** My first before/after numbers averaged over different frames, because landmarks were found on different frames. Now every metric uses only the frames measured on both sides.
- **A bad eye-colour metric.** It compared purple pixels with blue ones, but the blue irises were small and greyish, so a blue-eye frame scored as purple. It now measures how much of the whole eye area is purple.
- **Opening a laughing squint.** The eye warp pasted wide-open eyes onto a laugh, which changes the acting. A check on how much eye-white is visible now prevents it.
- **The wrong reference image.** The sheet's close-up has Kiro's eyes closed, so it had no iris colour. Using it made some frames grey-eyed and others purple. I switched to the front-view panel.
- **Black frames.** Stable Diffusion's decoder overflowed in half precision and silently returned black faces. Full precision fixed it.
- **Ghosting.** Interpolating across a fast head whip produced a double image. The system now checks whether the two neighbouring frames agree before trusting the blend.
- **Speckled skin.** Snapping every pixel to the nearest palette colour made neighbouring pixels disagree. A smoothing filter and a gentler 35% pull fixed it.

---

## 6. With two more weeks

- **Fix hands properly:** train a small classifier on hand crops (fist / open / claw) to detect gradual hand morphs, and train a hand LoRA for the redraw expert.
- **Feet:** label a few hundred boot boxes and fine-tune the anime detector with a foot class; then the same track → tube → gate design applies, with motion-blur frames left alone like the face's smear frames.
- **Learn the gate:** label about 200 frames as good or bad and learn the gate's weights, instead of setting them by hand.
- **Redraw keyframes only:** run Stable Diffusion on a few keyframes and spread the result with optical flow. This removes flicker at the source and lets the redraw handle more of the face.
- **Side-view support:** the sheet has no profile view, which is why frame 94 is hard. Generate a profile with the LoRA and use it as a reference.
- **Make the video model work:** train the Kiro LoRA on Wan2.1 itself, so the video model can't drift.
- **Production:** replace the non-commercial pieces (CoTracker3, APISR) and wrap the pipeline in a tool that checks every new clip automatically after generation.

---

## 7. Install and run

```bash
pip install -r requirements.txt            # Linux with a CUDA GPU

# 1. fix clip 1 (faces)
python fix.py morph_test_1.mp4 clip1_fixed.mp4 --sheet kiro_character_sheet.png

# 2. bonus: clip 2 (faces + hands)
python fix.py morph_test_2.mp4 clip2_fixed.mp4 --sheet kiro_character_sheet.png --hands --work work2

# control: the same 2x upscaler with no repair (the "upscale only" column in section 4)
python fix.py morph_test_1.mp4 clip1_upscale_only.mp4 --sheet kiro_character_sheet.png --baseline

# 3. see what changed in every frame
python visualize_changes.py morph_test_1.mp4 clip1_fixed.mp4 --log work/gate_log.json --tracks work/tracks.json --out viz/clip1
```

**Optional: the Kiro LoRA.** `fix.py` uses `weights/kiro_lora.safetensors` if it exists. To create it (about 10 minutes on a T4), first run `fix.py` once so that `work/tracks.json` exists, then run:

```bash
python train_lora.py morph_test_1.mp4 --sheet kiro_character_sheet.png --tracks work/tracks.json
```

Without the LoRA, the redraw expert still runs; it just has less help with Kiro's identity.

**Each run produces:**
- the fixed video (2×)
- a side-by-side video
- `*_metrics.json` (before/after numbers)
- `work/gate_log.json` (every decision the system made, per frame)

**Hardware**

| Hardware | Time per 4-second clip |
|---|---|
| **Kaggle, 2× Tesla T4 (free)**, used for all the results above | **18 min** (clip 2 with hands: 22 min) |
| Google Colab T4 (free) | About the same |
| CPU only | About 1 hour, and the Stable Diffusion experts are skipped |

The anime detection library doesn't install on Windows with Python 3.13, so use Linux (Kaggle, Colab or WSL). `kaggle/run_on_kaggle.py` sets everything up and runs both clips on a free Kaggle GPU.

---

## 8. Models and libraries

| Component | What I used it for | Licence |
|---|---|---|
| [imgutils](https://github.com/deepghs/imgutils) | Anime face, head and hand detection; the CCIP identity metric | MIT |
| [anime-face-detector](https://github.com/hysts/anime-face-detector) | 28 face landmarks | MIT |
| [CoTracker3](https://github.com/facebookresearch/co-tracker) | Tracking landmarks and their visibility | CC-BY-NC 4.0 (non-commercial) |
| [DINOv2-small](https://huggingface.co/facebook/dinov2-small) | Identity-dip detector and acceptance tests | Apache-2.0 |
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | Realism detector | MIT |
| [Anything v5](https://huggingface.co/stablediffusionapi/anything-v5) (Stable Diffusion 1.5) | Anime redraw (E2) | CreativeML OpenRAIL-M |
| [ControlNet v1.1 canny](https://huggingface.co/lllyasviel/control_v11p_sd15_canny) | Keeps the original lines during redraw | OpenRAIL |
| [IP-Adapter](https://huggingface.co/h94/IP-Adapter) | Shows the redraw the character sheet | Apache-2.0 |
| [PEFT](https://github.com/huggingface/peft) | Training the Kiro LoRA (`train_lora.py`) | Apache-2.0 |
| [Wan2.1-VACE-1.3B](https://github.com/ali-vilab/VACE) | Optional video expert (E1) | Apache-2.0 |
| RAFT (torchvision) | Optical flow: interpolation, stabilisers, flicker metric | BSD-3-Clause |
| [Real-ESRGAN animevideov3](https://github.com/xinntao/Real-ESRGAN) | 2× upscaling | BSD-3-Clause |
| [APISR](https://github.com/Kiteretsu77/APISR) | Fallback upscaler | Research use |
| [spandrel](https://github.com/chaiNNer-org/spandrel) | Loading the upscaler weights | MIT |
| 🤗 diffusers, transformers, accelerate | Running the diffusion and transformer models | Apache-2.0 |
| PyTorch, OpenCV, NumPy, Pillow, Matplotlib | Everything else | BSD / Apache-2.0 / BSD / HPND / PSF |

---

## 9. What's in this repository

| Path | What it is |
|---|---|
| `fix.py` | The one command that runs the whole pipeline |
| `morph/frontend.py`, `smoothing.py` | ① Face detection, smoothing, landmarks, tracking, frame labels |
| `morph/tube.py` | ② The 512×512 face tube and face-region masks |
| `morph/metrics.py`, `identity.py` | ③ Morph detectors and the before/after metrics |
| `morph/experts.py`, `vace.py` | ④ The repair experts |
| `morph/gate.py` | ⑤ The gate |
| `morph/temporal.py` | ⑥ ⑦ RAFT interpolation and the stabilisers |
| `morph/compose.py`, `upscale.py`, `video.py` | ⑦ Style lock, paste-back, 2× upscale, video reading and writing |
| `morph/hands.py` | Bonus: hand detection, tracking and repair |
| `train_lora.py` | Trains the Kiro identity LoRA |
| `visualize_changes.py` | Change heatmaps, face-zoom videos and charts |
| `kaggle/run_on_kaggle.py` | Runs both clips on a free Kaggle GPU |
