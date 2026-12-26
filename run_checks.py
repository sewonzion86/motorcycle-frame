import numpy as np

from frame import YIELD, Frame, braking
from stiffness import stiffness

frame, loads, held = braking()
moved, reaction = frame.solve(loads, held)
stress = frame.stress(moved)
worst = frame.members[frame.elements[int(np.argmax(stress.max(axis=1)))][2]]
travel = np.linalg.norm(moved.reshape(-1, 6)[:, :3], axis=1).max()
k = stiffness(Frame())
print(f"frame: {len(frame.members)} tubes, {frame.mass():.1f} kg")
print("hard braking with two people and luggage, 1.01 g")
print(f"  highest stress       {stress.max() / 1e6:7.1f} MPa in tube {worst['a']} to {worst['b']}")
print(f"  safety factor        {YIELD / stress.max():7.2f}")
print(f"  largest displacement {1000 * travel:7.3f} mm")
print(f"  force left on the supports {abs(reaction[held]).max():.2f} N")
print(f"stiffness: {k['torsion_kNm_per_degree']:.2f} kN m per degree in torsion, {k['sideways_N_per_mm']:.0f} N/mm sideways")
