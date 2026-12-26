import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from frame import braking, deck

HERE = Path(__file__).resolve().parent


def calculix():
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(HERE / "calculix" / "brake_two_up.inp", folder)
        subprocess.run(["ccx", "brake_two_up"], cwd=folder, check=True, capture_output=True)
        text = (Path(folder) / "brake_two_up.dat").read_text()
    moved, reading = {}, False
    for line in text.splitlines():
        if "displacements" in line:
            reading = True
        elif "stresses" in line:
            break
        elif reading and re.match(r"\s*\d+\s+[-+0-9.E]+\s+[-+0-9.E]+\s+[-+0-9.E]+\s*$", line):
            n, *u = line.split()
            moved[int(n)] = np.array([float(x) for x in u])
    return moved


def compare():
    frame, loads, held = braking()
    own = frame.solve(loads, held)[0].reshape(-1, 6)[:, :3]
    points, _, _ = deck()
    other = calculix()
    pairs = []
    for n, p in points.items():
        gap = np.linalg.norm(frame.points - p, axis=1)
        if gap.min() < 1e-4 and n in other:
            pairs.append((own[gap.argmin()], other[n]))
    a, b = (np.array(x) for x in zip(*pairs))
    return 1000 * a, 1000 * b


if __name__ == "__main__":
    a, b = compare()
    top_a, top_b = np.linalg.norm(a, axis=1).max(), np.linalg.norm(b, axis=1).max()
    print(f"{len(a)} points compared")
    print(f"largest displacement   own solver {top_a:.4f} mm   CalculiX {top_b:.4f} mm   difference {100 * (top_b / top_a - 1):+.2f}%")
    print(f"largest gap at any point {np.abs(a - b).max():.4f} mm")
