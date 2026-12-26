import math

import numpy as np

from frame import Frame


def head_load(frame, direction, force=1000.0):
    loads = np.zeros(frame.stiffness.shape[0])
    for node in ("HT", "HB"):
        loads[frame.dof(node, direction)] = force / 2
    held = [frame.dof(n, d) for n in ("P_L", "P_R") for d in range(6)]
    u, _ = frame.solve(loads, np.array(held))
    return force / np.mean([u[frame.dof(n, direction)] for n in ("HT", "HB")])


def stiffness(frame=None):
    frame = frame or Frame()
    return {
        "torsion_kNm_per_degree": head_load(frame, 3) / 1000 * math.pi / 180,
        "sideways_N_per_mm": head_load(frame, 1) / 1000,
        "lengthways_N_per_mm": head_load(frame, 0) / 1000,
    }


if __name__ == "__main__":
    for name, value in stiffness().items():
        print(f"{name.replace('_', ' '):28s}{value:9.2f}")
