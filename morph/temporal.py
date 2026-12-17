"""Flow-guided temporal stabiliser (blind video temporal consistency, after Lai et al. 2018,
simplified to need no training).

Repairing frames one by one adds a little per-frame noise (the warp, the palette pull, the
diffusion expert), which shows up as flicker. RAFT (a CNN optical-flow network) is run on
the ORIGINAL tubes, so we know where every face pixel of frame t was in frame t-1.
The previous OUTPUT frame is warped along that flow and blended into the current output,
but only where:
  - the flow is reliable (forward-backward check: not occluded),
  - the original itself did not really change there (the warped original matches),
    so real acting - a mouth opening, a blink - is never smeared,
  - it is inside the face mask.
"""
import cv2
import numpy as np


def _raft(device):
    import torch
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    w = Raft_Small_Weights.DEFAULT
    return raft_small(weights=w).to(device).eval(), w.transforms()


def _flow(model, tf, a, b, device):
    """Flow from image a to image b (BGR uint8, same size, multiple of 8)."""
    import torch
    A = torch.from_numpy(a[..., ::-1].copy()).permute(2, 0, 1)[None]
    B = torch.from_numpy(b[..., ::-1].copy()).permute(2, 0, 1)[None]
    with torch.no_grad():
        x, y = tf(A, B)
        return model(x.to(device), y.to(device))[-1][0].cpu().numpy()


def stabilise(fixed, orig, regions, device="cpu", alpha=0.6, sigma=10.0):
    model, tf = _raft(device)
    H, W = orig[0].shape[:2]
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = [fixed[0]]
    for t in range(1, len(fixed)):
        if regions[t] is None or regions[t - 1] is None:
            out.append(fixed[t]); continue
        fw = _flow(model, tf, orig[t], orig[t - 1], device)        # t -> t-1
        bw = _flow(model, tf, orig[t - 1], orig[t], device)        # t-1 -> t
        mx, my = gx + fw[0], gy + fw[1]
        bx = cv2.remap(bw[0], mx, my, cv2.INTER_LINEAR); by = cv2.remap(bw[1], mx, my, cv2.INTER_LINEAR)
        ok = (np.hypot(fw[0] + bx, fw[1] + by) < 1.5).astype(np.float32)
        prev_out = cv2.remap(out[t - 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        prev_org = cv2.remap(orig[t - 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        still = np.exp(-np.abs(prev_org - orig[t].astype(np.float32)).mean(-1) / sigma)
        w = (alpha * ok * still * regions[t]["face"])[..., None]
        out.append(np.clip(fixed[t] * (1 - w) + prev_out * w, 0, 255).astype(np.uint8))
    return out


def interpolate_run(tubes_fixed, tubes_orig, a, b, device="cpu", max_disagree=32.0):
    """Rebuild frames a..b from the good neighbours L=a-1 and R=b+1 (Super SloMo-style
    intermediate flows from RAFT's L->R and R->L flow, assuming linear motion).
    Flows are measured on the ORIGINAL tubes; the pixels come from the FIXED ones."""
    model, tf = _raft(device)
    L, R = a - 1, b + 1
    fLR = _flow(model, tf, tubes_orig[L], tubes_orig[R], device)
    fRL = _flow(model, tf, tubes_orig[R], tubes_orig[L], device)
    H, W = tubes_orig[L].shape[:2]
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    out, worst = {}, 0.0
    for t in range(a, b + 1):
        al = (t - L) / (R - L)
        ftL = -(1 - al) * al * fLR + al * al * fRL
        ftR = (1 - al) ** 2 * fLR - al * (1 - al) * fRL
        wL = cv2.remap(tubes_fixed[L], gx + ftL[0], gy + ftL[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        wR = cv2.remap(tubes_fixed[R], gx + ftR[0], gy + ftR[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # if the two warped neighbours disagree, blending them gives a double image (ghost):
        # measured 25 on clip 1's good repair (33-34), 37-41 on clip 2's whip frames that ghosted
        worst = max(worst, float(np.abs(wL.astype(np.float32) - wR.astype(np.float32)).mean()))
        out[t] = np.clip((1 - al) * wL.astype(np.float32) + al * wR.astype(np.float32), 0, 255).astype(np.uint8)
    if worst > max_disagree:
        return {}, worst
    return out, worst


def stabilise_output(out_frames, orig_frames, boxes, labels, device="cpu", alpha=0.5, sigma=10.0, scale=2):
    """E7 temporal branch, on the FINAL 2x frames (after upscaling and paste-back), inside the face box.
    The upscaler and the paste add per-frame noise that the tube stabiliser never sees. RAFT runs on
    the ORIGINAL 480p frames; the flow is scaled to the output size; the previous output is warped
    and blended only where the flow is reliable and the original itself is still (acting is kept)."""
    model, tf = _raft(device)
    H, W = orig_frames[0].shape[:2]
    H8, W8 = H // 8 * 8, W // 8 * 8
    Ho, Wo = out_frames[0].shape[:2]
    gy, gx = np.mgrid[0:Ho, 0:Wo].astype(np.float32)
    res = [out_frames[0]]
    skip = ("back", "occluded", "smear")

    def up(f):  # 480p flow -> output-size flow
        f = np.stack([cv2.resize(f[0], (Wo, Ho)) * (Wo / W8), cv2.resize(f[1], (Wo, Ho)) * (Ho / H8)])
        return f
    for t in range(1, len(out_frames)):
        if labels[t] in skip or labels[t - 1] in skip or boxes[t] is None:
            res.append(out_frames[t]); continue
        a = cv2.resize(orig_frames[t], (W8, H8)); b = cv2.resize(orig_frames[t - 1], (W8, H8))
        fw, bw = up(_flow(model, tf, a, b, device)), up(_flow(model, tf, b, a, device))
        mx, my = gx + fw[0], gy + fw[1]
        bx = cv2.remap(bw[0], mx, my, cv2.INTER_LINEAR); by = cv2.remap(bw[1], mx, my, cv2.INTER_LINEAR)
        ok = (np.hypot(fw[0] + bx, fw[1] + by) < 1.5 * scale).astype(np.float32)
        prev = cv2.remap(res[t - 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        o_t = cv2.resize(orig_frames[t], (Wo, Ho)).astype(np.float32)
        o_p = cv2.remap(cv2.resize(orig_frames[t - 1], (Wo, Ho)), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        still = np.exp(-np.abs(o_p - o_t).mean(-1) / sigma)
        x0, y0, x1, y1 = boxes[t]; cx, cy = (x0 + x1) / 2 * scale, (y0 + y1) / 2 * scale
        hw, hh = (x1 - x0) * 0.8 * scale, (y1 - y0) * 0.9 * scale
        m = np.zeros((Ho, Wo), np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (int(hw), int(hh)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, hw / 6))
        w = (alpha * ok * still * m)[..., None]
        res.append(np.clip(out_frames[t] * (1 - w) + prev * w, 0, 255).astype(np.uint8))
    return res
