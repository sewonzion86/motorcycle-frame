import numpy as np

WHEELBASE = 1.357
RAKE_DEG = 24.0
TRAIL = 0.095
BIKE_MASS_WET = 159.0
FORK_TRAVEL = 0.150
REAR_TRAVEL = 0.150
BRAKE_DISC_D = 0.320

R_WHEEL = 0.300
SWINGARM_LEN = 0.563
HEAD_LOW_S = 0.72
HEAD_LEN = 0.15

MAT = dict(name="High-tensile structural steel (S355-class stand-in)",
           E=210e9, nu=0.30, rho=7850.0, Sy=355e6, Su=510e6)

SECTIONS = {
    "head":    (0.056, 0.004),
    "rail":    (0.028, 0.0015),
    "brace":   (0.022, 0.0015),
    "plate":   (0.035, 0.003),
    "cross":   (0.025, 0.002),
    "spindle": (0.030, 0.004),
    "bracket": (0.030, 0.003),
    "sub":     (0.022, 0.0015),
    "peg":     (0.025, 0.004),
}

_r = np.radians(RAKE_DEG)
STEER_DIR = np.array([-np.sin(_r), 0.0, np.cos(_r)])
STEER_GROUND = np.array([WHEELBASE + TRAIL, 0.0, 0.0])
H_BOT = STEER_GROUND + HEAD_LOW_S * STEER_DIR
H_TOP = STEER_GROUND + (HEAD_LOW_S + HEAD_LEN) * STEER_DIR
FRONT_AXLE = np.array([WHEELBASE, 0.0, R_WHEEL])
REAR_AXLE = np.array([0.0, 0.0, R_WHEEL])
FORK_OFFSET = R_WHEEL * np.sin(_r) - TRAIL * np.cos(_r)

SIDE = {
    "U1": (0.86, 0.105, 0.80),
    "U2": (0.62, 0.120, 0.76),
    "D1": (0.93, 0.100, 0.52),
    "D2": (0.72, 0.115, 0.45),
    "PT": (0.58, 0.120, 0.56),
    "P":  (0.56, 0.115, 0.36),
    "R1": (0.30, 0.090, 0.80),
    "R2": (0.00, 0.085, 0.86),
    "R3": (-0.12, 0.070, 0.86),
    "FP": (0.50, 0.170, 0.33),
    "PP": (0.30, 0.160, 0.42),
}
CENTRE = {
    "HT": tuple(H_TOP),
    "HB": tuple(H_BOT),
    "S":  (0.38, 0.0, 0.64),
}
SHOCK_LOWER = np.array([0.30, 0.0, 0.33])
PIVOT = np.array([0.56, 0.0, 0.36])

def nodes():
    out = {}
    for k, (x, hw, z) in SIDE.items():
        out[k + "_L"] = np.array([x, +hw, z])
        out[k + "_R"] = np.array([x, -hw, z])
    for k, v in CENTRE.items():
        out[k] = np.array(v, float)
    return out

def members():
    m = [("HB", "HT", "head", "head")]
    side = [
        ("HT", "U1", "rail", "main"), ("HB", "D1", "rail", "main"),
        ("HB", "U1", "brace", "main"), ("U1", "D1", "brace", "main"),
        ("U1", "U2", "rail", "main"), ("D1", "D2", "rail", "main"),
        ("U1", "D2", "brace", "main"), ("U2", "D2", "brace", "main"),
        ("U2", "PT", "rail", "main"), ("D2", "PT", "brace", "main"),
        ("D2", "P", "plate", "main"), ("PT", "P", "plate", "main"),
        ("U2", "S", "bracket", "main"), ("PT", "S", "bracket", "main"),
        ("U2", "R1", "sub", "subframe"), ("R1", "R2", "sub", "subframe"),
        ("R2", "R3", "sub", "subframe"), ("PT", "R2", "sub", "subframe"),
        ("PT", "R1", "sub", "subframe"),
        ("P", "FP", "peg", "bracket"), ("PT", "FP", "peg", "bracket"),
        ("P", "PP", "peg", "bracket"), ("PT", "PP", "peg", "bracket"),
    ]
    for a, b, s, g in side:
        for sd in "LR":
            na = a if a in CENTRE else f"{a}_{sd}"
            nb = b if b in CENTRE else f"{b}_{sd}"
            m.append((na, nb, s, g))
    for k, s, g in [("U1", "cross", "main"), ("U2", "cross", "main"),
                    ("PT", "cross", "main"), ("P", "spindle", "main"),
                    ("R1", "sub", "subframe"), ("R2", "sub", "subframe"),
                    ("R3", "sub", "subframe")]:
        m.append((f"{k}_L", f"{k}_R", s, g))
    return m

def L(n):
    return [f"{n}_L", f"{n}_R"]

def bike_masses(frame_mass):
    fixed = [
        ("engine", 45.0, (0.84, 0, 0.40), "frame", L("D1") + L("D2") + L("P")),
        ("fuel+tank", 12.6, (0.90, 0, 0.86), "frame", ["HT"] + L("U1") + L("U2")),
        ("radiator+fluids", 7.0, (1.02, 0, 0.50), "frame", L("D1") + ["HB"]),
        ("exhaust", 7.0, (0.55, 0, 0.25), "frame", L("P") + L("D2")),
        ("seat+tail", 5.0, (0.25, 0, 0.88), "frame", L("R1") + L("R2")),
        ("front wheel+brake", 11.0, tuple(FRONT_AXLE), "fork", []),
        ("fork+clamps+bars", 11.0, (1.17, 0, 0.72), "fork", []),
        ("rear wheel+brake", 13.0, tuple(REAR_AXLE), "swingarm", []),
        ("swingarm+chain", 6.0, (0.28, 0, 0.33), "swingarm", []),
    ]
    misc = BIKE_MASS_WET - frame_mass - sum(f[1] for f in fixed)
    fixed.append(("airbox/electrics/battery/body", misc, (0.64, 0, 0.64), "frame",
                  L("U2") + L("PT") + ["S"]))
    return fixed

RIDER = ("rider", 80.0, (0.48, 0, 1.05), "frame", L("U2") + L("R1") + L("FP") + ["HT"])
PILLION = ("pillion", 75.0, (0.15, 0, 1.15), "frame", L("R1") + L("R2") + L("PP"))
LUGGAGE = ("luggage", 20.0, (-0.05, 0, 0.95), "frame", L("R2") + L("R3"))
