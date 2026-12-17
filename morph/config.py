"""All tunable settings in one place, so a change is a one-line edit."""

CFG = dict(
    # --- front-end ---
    tiny_face_px=40,        # face boxes shorter than this are "tiny" (far away)
    zoom=4,                 # upscale factor before landmark detection on tiny faces
    lm_conf=0.35,           # min mean landmark confidence from the 28-point model
    rigid_resid=0.25,       # max Procrustes residual of rigid points vs the median face shape
    smear_ratio=0.15,       # sharpness below this fraction of the clip median = motion smear
    min_visible=0.40,       # below this visible fraction the face is "occluded"
    kalman_q=4.0,           # Kalman process noise (how fast the box may move)
    kalman_r=9.0,           # Kalman measurement noise (how much to trust detections)
    track_tau=10.0,         # frames: how fast a tracked anchor's weight decays with distance
    profile_eye_ratio=0.25, # inter-eye distance / face width below this = profile
)

# 28-point anime landmark layout (hysts/anime-face-detector), checked on frame 42:
LM = dict(
    contour=[0, 1, 2, 3, 4],        # 0 left temple .. 2 chin .. 4 right temple
    brow_l=[5, 6, 7], brow_r=[8, 9, 10],
    eye_l=[11, 12, 13, 14, 15, 16], eye_r=[17, 18, 19, 20, 21, 22],
    nose=[23], mouth=[24, 25, 26, 27],
)
# Points that should NOT move when Kiro changes expression (used for jitter + shape checks).
RIGID = LM["contour"][:2] + LM["contour"][3:] + LM["brow_l"] + LM["brow_r"] + LM["eye_l"] + LM["eye_r"] + LM["nose"]

# OpenCV hue (0-180): Kiro's sheet eyes are purple; the morph turns them blue.
HUE_PURPLE = (125, 165)
HUE_BLUE = (95, 124)
