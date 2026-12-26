import numpy as np

PARTS = [
    ("engine", "chassis", "#6b6f76", 0.12,
     [(0.66, 0.24), (0.98, 0.26), (1.04, 0.40), (0.98, 0.56), (0.80, 0.60), (0.66, 0.52)]),
    ("radiator", "chassis", "#3d4148", 0.16,
     [(0.98, 0.40), (1.04, 0.40), (1.07, 0.62), (1.01, 0.64)]),
    ("fuel tank", "chassis", "#d8d8d2", 0.15,
     [(0.66, 0.80), (0.74, 0.92), (0.92, 0.98), (1.08, 0.92), (1.10, 0.84), (0.95, 0.80)]),
    ("seat", "chassis", "#2b2b2b", 0.13,
     [(0.20, 0.86), (0.66, 0.82), (0.70, 0.88), (0.45, 0.93), (0.12, 0.93)]),
    ("tail", "chassis", "#d8d8d2", 0.08,
     [(-0.16, 0.85), (0.20, 0.84), (0.12, 0.93), (-0.12, 0.92)]),
    ("exhaust", "chassis", "#9a9a9a", 0.05,
     [(0.92, 0.27), (0.92, 0.22), (0.45, 0.20), (0.28, 0.24), (0.30, 0.31), (0.50, 0.27)]),
    ("headlight", "head", "#f2e8a0", 0.09,
     [(0.06, 0.02), (0.12, 0.06), (0.14, 0.12), (0.12, 0.18), (0.06, 0.20), (0.03, 0.12)]),
    ("handlebar", "head", "#1f1f1f", 0.38,
     [(-0.08, 0.20), (-0.02, 0.20), (-0.02, 0.24), (-0.08, 0.24)]),
    ("front mudguard", "fork", "#d8d8d2", 0.07,
     [(-0.22, 0.31), (0.0, 0.36), (0.22, 0.31), (0.20, 0.34), (0.0, 0.39), (-0.20, 0.34)]),
]

def side_polys(tf_chassis, head_pt, fork_pt, fork_angle=0.0):
    out = []
    for name, att, col, hw, prof in PARTS:
        P = np.array(prof, float)
        if att == "chassis":
            W = np.array([tf_chassis(p) for p in P])
        elif att == "head":
            W = head_pt + P
        else:
            c, s = np.cos(fork_angle), np.sin(fork_angle)
            W = fork_pt + P @ np.array([[c, s], [-s, c]])
        out.append((name, col, hw, W))
    return out
