"""Stop the Morph: fix face morphing in a low-res 2D cel-shaded AI video.

    python fix.py input.mp4 output.mp4 [--sheet kiro_character_sheet.png] [--experts original,eye_warp,vace]

Pipeline (hybrid, gated): front-end -> face tube -> experts in parallel ->
per-region gate + Viterbi -> style lock -> 2x anime upscale -> paste face -> metrics.
"""
import argparse
import json, pickle
import os
import time

import cv2
import numpy as np
from PIL import Image

from morph.video import read_frames, write_frames, side_by_side
from morph.frontend import run_frontend
from morph.tube import tube_transforms, to_tube, pts_to_tube, region_masks
from morph.experts import expert_original, expert_eye_warp, expert_iris_recolour, expert_sd, expert_vace, expert_identity_transfer
from morph.temporal import stabilise, interpolate_run
from morph.identity import embed, reference, find_dips, clip_realism
from morph.gate import costs_for, gate, palette_from_sheet, remove_eye_pops
from morph.compose import fuse_tube, style_lock, paste_back
from morph.upscale import upscale_frames
from morph.metrics import summarise, rigid_jitter, flow_flicker, paired_mean

REPAIR = ("frontal", "profile", "partial", "tiny")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--sheet", default="kiro_character_sheet.png")
    ap.add_argument("--experts", default="original,eye_warp,iris,sd,identity")
    ap.add_argument("--work", default="work")
    ap.add_argument("--vace-steps", type=int, default=20)
    ap.add_argument("--hands", action="store_true", help="bonus: also detect, track and repair hands")
    ap.add_argument("--stab-alpha", type=float, default=0.9, help="tube stabiliser: max blend of the previous output")
    ap.add_argument("--stab-sigma", type=float, default=20.0, help="tube stabiliser: how still the original must be")
    ap.add_argument("--e7-alpha", type=float, default=0.85, help="output stabiliser (E7): max blend")
    ap.add_argument("--e7-sigma", type=float, default=20.0, help="output stabiliser (E7): stillness tolerance")
    ap.add_argument("--e7-passes", type=int, default=1)
    ap.add_argument("--paste", choices=("before", "after"), default="before",
                    help="paste the repaired face before the 2x upscale (sharp) or after it (old behaviour)")
    ap.add_argument("--plate-lock", type=float, default=0.0,
                    help="0..1: blend the on-model reference face (E6 warp) into every eligible frame")
    ap.add_argument("--baseline", action="store_true", help="control run: 2x upscale only, no repair")
    ap.add_argument("--reuse", action="store_true", help="reuse the cached repair (work/pre_stab.pkl), redo only the temporal stages")
    ap.add_argument("--lora", default="weights/kiro_lora.safetensors", help="Kiro identity LoRA for E2 (train_lora.py)")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    frames, fps = read_frames(a.input)
    sheet = Image.open(a.sheet).convert("RGB")
    print(f"{len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]} @ {fps} fps, device {dev}")

    # 1. front-end (cached: it is the slowest CPU part)
    fe_path = os.path.join(a.work, "tracks.json")
    if os.path.exists(fe_path):
        fe = json.load(open(fe_path))
    else:
        fe = run_frontend(frames, sheet, device=dev)
        json.dump(fe, open(fe_path, "w"))
    R = fe["frames"]

    # 2. face tube
    Ms = tube_transforms(R)
    tubes = [to_tube(f, M) for f, M in zip(frames, Ms)]
    lm_t = [pts_to_tube(r["landmarks"], M) if r["landmarks"] else None for r, M in zip(R, Ms)]
    regions = [region_masks(l) if (l is not None and r["label"] in REPAIR) else None for l, r in zip(lm_t, R)]

    # cache of everything before the temporal stage, so post-processing settings can be swept cheaply
    st_path = os.path.join(a.work, "pre_stab.pkl")
    if a.baseline:                    # control: the same 2x upscaler and nothing else
        regions = [None] * len(frames)
        st = dict(fixed_tubes=list(tubes), names=[], weights={}, soft={}, id_log=[], e5_log=[], rescue_log=[], pops=[])
    elif a.reuse and os.path.exists(st_path):
        st = pickle.load(open(st_path, "rb")); print("reusing", st_path)
    else:
        st = None
    if st is None:
        # 3. experts in parallel (each may fail -> None, the gate then ignores it)
        want = a.experts.split(",")
        cands = {"original": expert_original(tubes)}
        ref = None
        if "eye_warp" in want or "iris" in want:
            try:
                cands["eye_warp"], ref = expert_eye_warp(tubes, R, Ms); print("E3 reference frame:", ref)
                if "eye_warp" not in want:
                    del cands["eye_warp"]
            except Exception as e:
                print("E3 failed:", repr(e)[:200])
        if "iris" in want and ref is not None:
            try:
                cands["iris"] = expert_iris_recolour(tubes, R, Ms, ref, sheet)
            except Exception as e:
                print("E4 failed:", repr(e)[:200])
        sd_variants = {}
        if "sd" in want:
            try:
                real0 = clip_realism(tubes, device=dev)          # style-morph detector, also picks E8 frames
                big0 = [(r["box"][3] - r["box"][1]) >= 50 for r in R]
                e8_frames = [t for t in range(len(frames)) if regions[t] is not None and big0[t] and real0[t] >= 0.1]
                print("E8 best-of-N frames:", e8_frames)
                cands["sd"], sd_variants = expert_sd(tubes, R, regions, sheet, a.work, lora=a.lora, variants_for=e8_frames)
            except Exception as e:
                print("E2 failed:", repr(e)[:200])
        if "vace" in want:
            try:
                cands["vace"] = expert_vace(tubes, R, Ms, sheet, a.work, steps=a.vace_steps)
            except Exception as e:
                print("E1 failed:", repr(e)[:200])

        # 4. gate
        palette = palette_from_sheet(sheet)
        costs, names = costs_for(cands, tubes, regions, lm_t, palette)
        weights, soft = gate(costs, names)
        pops = remove_eye_pops(weights["eyes"], names, cands, lm_t)
        print("eye colour pops reverted:", pops)

        # 5. fuse + style lock in the tube
        fixed_tubes = []
        for t in range(len(frames)):
            ft = fuse_tube(t, cands, names, weights, regions[t], tubes[t])
            if regions[t] is not None:
                ft = style_lock(ft, regions[t]["face"], palette)
            fixed_tubes.append(ft)
        # 5b. E5 temporal repair: a transformer (DINOv2) finds identity dips (melted faces);
        #     they are rebuilt from their good neighbours by RAFT flow interpolation,
        #     and a rebuild is kept only if DINOv2 agrees it is more on-model.
        ok = np.array([regions[t] is not None for t in range(len(frames))])
        try:
            good = [r["i"] for r in R if r["label"] == "frontal" and r.get("lm_source") == "det"
                    and (r.get("eye_purple") or 0) >= 0.4] or [ref]
            emb = embed(tubes, device=dev); id_ref = reference(emb, good); sim = emb @ id_ref
        except Exception as e:
            print("DINOv2 failed:", repr(e)[:200]); sim = None

        # 5a. E6 identity branch (specialist: "keep the character the same"). Acts only where DINOv2
        #     says the identity drifted (< 0.85), kept only if DINOv2 says the result is more on-model.
        id_log = []
        if "identity" in want and ref is not None and sim is not None:
            try:
                e6 = expert_identity_transfer(tubes, R, Ms, ref)
                idx = [t for t in range(len(frames)) if e6[t] is not None and ok[t] and sim[t] < 0.85]
                if idx:
                    d_cur = embed([fixed_tubes[t] for t in idx], device=dev) @ id_ref
                    d_new = embed([e6[t] for t in idx], device=dev) @ id_ref
                    for k, t in enumerate(idx):
                        keep = bool(d_new[k] > d_cur[k] + 0.02)
                        if keep:
                            fixed_tubes[t] = e6[t]
                        ent = {"frame": t, "dino_orig": round(float(sim[t]), 3), "dino_fixed": round(float(d_cur[k]), 3),
                               "dino_e6": round(float(d_new[k]), 3), "kept": keep}
                        id_log.append(ent); print("E6", ent)
                # plate lock: on EVERY eligible frame (not only identity dips) blend in the on-model
                # reference face warped to this frame's landmarks, so all frames share one face design.
                # E6 already keeps the original mouth (acting) and skips squints, fists and bad landmarks.
                # Guard: a frame is locked only if DINOv2 says it does not become less Kiro.
                if a.plate_lock > 0:
                    lock = [t for t in range(len(frames)) if e6[t] is not None and ok[t] and t != ref]
                    if lock:
                        blend = [np.clip(fixed_tubes[t] * (1 - a.plate_lock) + e6[t] * a.plate_lock, 0, 255).astype(np.uint8)
                                 for t in lock]
                        d_cur = embed([fixed_tubes[t] for t in lock], device=dev) @ id_ref
                        d_new = embed(blend, device=dev) @ id_ref
                        for k, t in enumerate(lock):
                            keep = bool(d_new[k] >= d_cur[k] - 0.01)
                            if keep:
                                fixed_tubes[t] = blend[k]
                            id_log.append({"frame": t, "plate_lock": a.plate_lock, "dino_fixed": round(float(d_cur[k]), 3),
                                           "dino_locked": round(float(d_new[k]), 3), "kept": keep})
                        print("plate lock kept:", [e["frame"] for e in id_log if e.get("plate_lock") and e["kept"]])
            except Exception as e:
                print("E6 failed:", repr(e)[:200])

        e5_log = []
        try:
            for a_, b_ in find_dips(sim, ok):
                if a_ - 1 < 0 or b_ + 1 >= len(frames) or not ok[a_ - 1] or not ok[b_ + 1]:
                    continue
                rep, dis = interpolate_run(fixed_tubes, tubes, a_, b_, device=dev)
                print(f"E5 run {a_}-{b_}: warped-neighbour disagreement {dis:.1f}" + ("" if rep else " -> skipped (would ghost)"))
                if not rep:
                    continue
                e_old = embed([fixed_tubes[t] for t in rep], device=dev) @ id_ref
                e_new = embed(list(rep.values()), device=dev) @ id_ref
                for k, t in enumerate(rep):
                    keep = bool(e_new[k] > e_old[k] + 0.05)
                    if keep:
                        fixed_tubes[t] = rep[t]
                    e_log_entry = {"frame": t, "dino_before": round(float(sim[t]), 3),
                                   "dino_fixed": round(float(e_old[k]), 3), "dino_interp": round(float(e_new[k]), 3), "kept": keep}
                    e5_log.append(e_log_entry); print("E5", e_log_entry)
        except Exception as e:
            print("E5 failed:", repr(e)[:200])
        # 5c. Style rescue: CLIP flags faces that drifted to realism; the E2 (SD + Kiro LoRA) redraw
        #     replaces the face only if CLIP says it is less realistic AND DINOv2 says it is more Kiro.
        rescue_log = []
        try:
            if "sd" in cands and "id_ref" in locals():
                real = clip_realism(tubes, device=dev)
                kept_set = set()
                order = list(range(len(frames)))
                order += [t for t in range(len(frames))]          # second pass: neighbours of rescued frames
                for n_, t in enumerate(order):
                    second = n_ >= len(frames)
                    big = (R[t]["box"][3] - R[t]["box"][1]) >= 50
                    if regions[t] is None or cands["sd"][t] is None or not big or t in kept_set:
                        continue
                    if not second and real[t] < 0.2:
                        continue
                    if second and not ({t - 1, t + 1} & kept_set):
                        continue
                    cur = fixed_tubes[t]
                    m_ = regions[t]["face"][..., None]
                    pool = [cands["sd"][t]] + sd_variants.get(t, [])          # E2 sample + E8 best-of-N samples
                    pool = [np.clip(cur * (1 - m_) + c * m_, 0, 255).astype(np.uint8) for c in pool]
                    rs = clip_realism(pool, device=dev); ds = embed([cur] + pool, device=dev) @ id_ref
                    d_cur = float(ds[0])

                    def ok_(r_, d_):
                        return (r_ < real[t] - 0.05 and d_ > d_cur + 0.02) if not second else \
                               (r_ < real[t] and d_ >= d_cur - 0.01)        # temporal continuity with a rescued neighbour
                    passing = [j for j in range(len(pool)) if ok_(rs[j], ds[j + 1])]
                    # least change: among samples that pass, the one closest to the current frame. Picking the
                    # most extreme sample (lowest realism) chose a glittery, smeared redraw on frame 95 in v10.
                    diff = [float(np.abs(pool[j].astype(np.float32) - cur.astype(np.float32)).mean()) for j in range(len(pool))]
                    j = min(passing, key=lambda j: diff[j]) if passing else int(np.argmin(rs - ds[1:]))
                    new, r_new, d_new = pool[j], float(rs[j]), float(ds[j + 1])
                    keep = bool(passing)
                    if keep:
                        fixed_tubes[t] = new; kept_set.add(t)
                    ent = {"frame": t, "realism": round(float(real[t]), 3), "realism_sd": round(r_new, 3),
                           "dino_cur": round(d_cur, 3), "dino_sd": round(d_new, 3), "kept": keep, "neighbour_pass": second,
                           "samples": len(pool), "chosen_sample": j}
                    rescue_log.append(ent); print("RESCUE", ent)
        except Exception as e:
            print("style rescue failed:", repr(e)[:200])
        st = dict(fixed_tubes=fixed_tubes, names=names, weights=weights, soft=soft, id_log=id_log,
                  e5_log=e5_log, rescue_log=rescue_log, pops=pops)
        pickle.dump(st, open(st_path, "wb"))
    fixed_tubes, names, weights, soft = st["fixed_tubes"], st["names"], st["weights"], st["soft"]
    id_log, e5_log, rescue_log, pops = st["id_log"], st["e5_log"], st["rescue_log"], st["pops"]
    try:
        fixed_tubes = stabilise(fixed_tubes, tubes, regions, device=dev, alpha=a.stab_alpha, sigma=a.stab_sigma)
    except Exception as e:
        print("temporal stabiliser failed:", repr(e)[:200])

    # 6. 2x upscale the whole frame, then paste the high-res fixed face
    base = frames
    hands_log = []
    if a.hands:                                   # bonus: same design applied to hands, before upscaling
        try:
            from morph.hands import detect_hands_clip, track_hands, repair_hands
            htr = track_hands(detect_hands_clip(frames))
            print("hand tracks:", [(t["t0"], len(t["frames"]), int(sum(t["detected"]))) for t in htr])
            base = repair_hands(frames, htr, device=dev, log=hands_log)
        except Exception as e:
            print("hands failed:", repr(e)[:200])
    if a.paste == "before":
        # paste the repaired face at input size, then let the anime upscaler redraw the WHOLE frame,
        # face included: lines stay as crisp as the rest of the picture (pasting the 512 tube after
        # upscaling left the face visibly softer than its surroundings)
        base = [paste_back(base[t], fixed_tubes[t], regions[t]["face"], Ms[t], scale=1) if regions[t] is not None
                else base[t] for t in range(len(frames))]
        out, up_name = upscale_frames(base, a.work, device=dev)
    else:
        up_path = os.path.join(a.work, "upscaled.npy")
        if not a.hands and os.path.exists(up_path):
            up, up_name = list(np.load(up_path)), open(up_path + ".name").read()
        else:
            up, up_name = upscale_frames(base, a.work, device=dev)
            if not a.hands:
                np.save(up_path, np.stack(up)); open(up_path + ".name", "w").write(up_name)
        out = []
        for t in range(len(frames)):
            if regions[t] is None:
                out.append(up[t]); continue
            out.append(paste_back(up[t], fixed_tubes[t], regions[t]["face"], Ms[t], scale=2))
    # 6b. E7 temporal branch on the final frames (upscaler / paste noise inside the face box)
    try:
        from morph.temporal import stabilise_output
        for _ in range(0 if a.baseline else a.e7_passes):
            out = stabilise_output(out, base, [r["box"] for r in R], [r["label"] for r in R], device=dev,
                                   alpha=a.e7_alpha, sigma=a.e7_sigma)
    except Exception as e:
        print("E7 failed:", repr(e)[:200])
    write_frames(a.output, out, fps)
    sbs = os.path.splitext(a.output)[0] + "_side_by_side.mp4"
    write_frames(sbs, side_by_side(frames, out), fps)

    # 7. gate log + metrics (output measured at input resolution, same as before)
    log = {"experts": names, "upscaler": up_name, "e6_identity": id_log, "e5_temporal_repair": e5_log, "style_rescue": rescue_log, "eye_pops_reverted": pops, "hands": hands_log,
           "chosen": {r: [names[int(np.argmax(w))] if w.sum() > 0 else None for w in W] for r, W in weights.items()},
           "softmax": {r: np.round(S, 3).tolist() for r, S in soft.items()}}
    json.dump(log, open(os.path.join(a.work, "gate_log.json"), "w"))
    small = [cv2.resize(f, (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_AREA) for f in out]
    after = run_frontend(small, sheet, device=dev, use_tracker=False)["frames"]
    before = [dict(r) for r in R]
    from morph.metrics import eye_purple_score, ccip_head
    for b_, a_, f in zip(before, after, small):  # same labels + same eye positions on both sides
        a_["label"] = b_["label"]
        a_["eye_purple"] = eye_purple_score(f, np.array(b_["landmarks"])) if b_.get("eye_purple") is not None else None
        a_["ccip_head"] = ccip_head(f, b_["box"], sheet) if b_.get("ccip_head") is not None else None   # same head box
    m = {"before": summarise(before), "after": summarise(after)}
    jb, ja, n = paired_mean(rigid_jitter(before), rigid_jitter(after))
    m["rigid_jitter"] = {"before": jb, "after": ja, "pairs": n}
    fb, fa, n = paired_mean(flow_flicker(frames, before, device=dev), flow_flicker(small, before, device=dev))
    m["flow_flicker"] = {"before": fb, "after": fa, "pairs": n}
    sh_b, sh_a = [], []
    for r, f0, f1 in zip(R, frames, small):     # Laplacian variance of the face box, same box both sides
        if r["label"] in ("back", "occluded", "smear") or r.get("box") is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]
        if (x1 - x0) < 24:
            continue
        g0 = cv2.cvtColor(f0[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY); g1 = cv2.cvtColor(f1[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        sh_b.append(cv2.Laplacian(g0, cv2.CV_64F).var()); sh_a.append(cv2.Laplacian(g1, cv2.CV_64F).var())
    sh2 = []
    for r, f in zip(R, out):                     # the same at output size: is the 2x face as crisp as the upscaler makes it?
        if r["label"] in ("back", "occluded", "smear") or r.get("box") is None:
            continue
        x0, y0, x1, y1 = [int(round(v * 2)) for v in r["box"]]
        if (x1 - x0) < 48:
            continue
        sh2.append(cv2.Laplacian(cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    m["face_sharpness_2x"] = float(np.mean(sh2))
    m["face_sharpness"] = {"before": float(np.mean(sh_b)), "after": float(np.mean(sh_a)), "frames": len(sh_b)}
    m["settings"] = {k: getattr(a, k) for k in ("stab_alpha", "stab_sigma", "e7_alpha", "e7_sigma", "e7_passes", "baseline", "paste", "plate_lock")}
    m["per_frame"] = [{"i": b_["i"], "label": b_["label"],
                       "eye_before": b_.get("eye_purple"), "eye_after": a_.get("eye_purple"),
                       "ccip_before": b_.get("ccip_head"), "ccip_after": a_.get("ccip_head")}
                      for b_, a_ in zip(before, after)]
    m["runtime_s"] = round(time.time() - t0, 1)
    json.dump(m, open(os.path.splitext(a.output)[0] + "_metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
