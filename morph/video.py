"""Reading and writing video frames (BGR uint8, as OpenCV gives them)."""
import cv2
import numpy as np


def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def write_frames(path, frames, fps):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def side_by_side(left, right):
    """Original on the left, fixed on the right (left is resized to the right's height)."""
    h = right[0].shape[0]
    out = []
    for a, b in zip(left, right):
        a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_CUBIC)
        out.append(np.hstack([a, b]))
    return out
