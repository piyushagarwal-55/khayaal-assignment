"""Offline Kalman filter + Rauch-Tung-Striebel smoother for one scalar track.

The video is fully known in advance, so we smooth forward AND backward:
each frame's estimate uses past and future detections. Missing detections
(None) are filled by the motion model.
"""
import numpy as np


def rts_smooth(z, q, r):
    F = np.array([[1.0, 1.0], [0.0, 1.0]])           # state = [position, velocity]
    Hm = np.array([[1.0, 0.0]])                       # we only observe position
    Q = q * np.array([[1 / 3, 1 / 2], [1 / 2, 1.0]])  # constant-velocity process noise
    R = np.array([[r]])
    first = next(k for k, v in enumerate(z) if v is not None)
    x, P = np.array([z[first], 0.0]), np.eye(2) * 100.0
    xs, Ps, xp, Pp = [], [], [], []
    for v in z:                                       # forward Kalman pass
        x_, P_ = F @ x, F @ P @ F.T + Q
        xp.append(x_); Pp.append(P_)
        if v is not None:
            K = P_ @ Hm.T @ np.linalg.inv(Hm @ P_ @ Hm.T + R)
            x, P = x_ + (K @ (np.array([v]) - Hm @ x_)).ravel(), (np.eye(2) - K @ Hm) @ P_
        else:
            x, P = x_, P_
        xs.append(x); Ps.append(P)
    for k in range(len(xs) - 2, -1, -1):              # backward smoothing pass
        C = Ps[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Ps[k] + C @ (Pp[k + 1] - Ps[k + 1]) @ C.T
    return np.array([s[0] for s in xs])


def smooth_boxes(obs, q, r):
    """obs: list of [x0,y0,x1,y1] or None -> list of smoothed boxes (no gaps)."""
    cw = [None if o is None else [(o[0] + o[2]) / 2, (o[1] + o[3]) / 2, o[2] - o[0], o[3] - o[1]] for o in obs]
    cols = [rts_smooth([None if c is None else c[k] for c in cw], q, r) for k in range(4)]
    return [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in zip(*cols)]
