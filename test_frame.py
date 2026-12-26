import csv
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

import compare_calculix
import hand_checks
from frame import E, G, YIELD, Frame, braking, section, tubes
from stiffness import stiffness

HERE = Path(__file__).resolve().parent
CASES = {r["case"]: r for r in csv.DictReader(open(HERE / "results" / "load_cases.csv"))}


def bar(length=1.0, od=0.028, wall=0.0015, direction=(0.6, 0.0, 0.8)):
    d = np.array(direction) / np.linalg.norm(direction)
    return Frame([{"a": "root", "b": "tip", "group": "test", "section": "test", "od": od, "wall": wall, "pa": np.zeros(3), "pb": d * length}], pieces=3), d


def solve_bar(load, moment=False):
    f, d = bar()
    side = np.cross(d, [0, 1.0, 0])
    vector = np.zeros(f.stiffness.shape[0])
    axis = d if load == "along" else side
    vector[6 * f.index["tip"] + 3 * moment:6 * f.index["tip"] + 3 * moment + 3] = 100 * axis
    u, _ = f.solve(vector, np.arange(6))
    tip = u[6 * f.index["tip"]:][:6]
    return f, u, float(tip[3 * moment:3 * moment + 3] @ axis)


def test_bending_agrees_with_the_exact_cantilever():
    f, u, move = solve_bar("side")
    _, inertia, _, radius = section(0.028, 0.0015)
    assert move == pytest.approx(100 / (3 * E * inertia), rel=1e-9)
    assert f.stress(u).max() == pytest.approx(100 * radius / inertia, rel=1e-6)


def test_tension_and_torsion_agree_with_the_exact_bar():
    area, _, polar, radius = section(0.028, 0.0015)
    assert solve_bar("along")[2] == pytest.approx(100 / (E * area), rel=1e-9)
    f, u, turn = solve_bar("along", moment=True)
    assert turn == pytest.approx(100 / (G * polar), rel=1e-9)
    assert f.stress(u).max() == pytest.approx(math.sqrt(3) * 100 * radius / polar, rel=1e-6)


def test_mass_and_size_agree_with_the_original_model():
    f = Frame()
    assert (len(f.members), len(f.points), len(f.elements)) == (54, 187, 216)
    assert f.mass() == pytest.approx(17.69, abs=0.02)


def test_braking_case_agrees_with_the_original_run_and_with_calculix():
    f, loads, held = braking()
    u, reaction = f.solve(loads, held)
    travel = 1000 * np.linalg.norm(u.reshape(-1, 6)[:, :3], axis=1).max()
    old = CASES["hard braking, two people and luggage"]
    assert f.stress(u).max() / 1e6 == pytest.approx(float(old["highest_stress_MPa"]), rel=0.002)
    assert YIELD / f.stress(u).max() == pytest.approx(3.50, abs=0.01)
    assert travel == pytest.approx(float(old["largest_displacement_mm"]), abs=0.001)
    assert travel == pytest.approx(0.3201, rel=0.005)
    assert abs(reaction[held]).max() < 1.0


def test_stress_does_not_depend_on_the_mesh():
    values = []
    for pieces in (4, 8):
        f, loads, held = braking(pieces)
        values.append(f.stress(f.solve(loads, held)[0]).max())
    assert values[1] == pytest.approx(values[0], rel=0.005)


def test_stiffness_agrees_with_the_report():
    k = stiffness()
    assert k["torsion_kNm_per_degree"] == pytest.approx(2.46, abs=0.01)
    assert k["sideways_N_per_mm"] == pytest.approx(2088, rel=0.002)
    assert k["lengthways_N_per_mm"] == pytest.approx(4535, rel=0.002)


@pytest.mark.parametrize("case,rider,g", [("hard braking, one person", "one person", 1.0), ("hard braking, two people and luggage", "two people and luggage", 1.01)])
def test_hand_calculation_agrees_with_the_frame_model(case, rider, g):
    bike, old = hand_checks.RIDERS[rider], CASES[case]
    fork, top, bottom = hand_checks.fork_and_bearings(bike, g)
    assert hand_checks.front_wheel(bike, g) == pytest.approx(float(old["front_wheel_N"]), rel=0.002)
    assert fork == pytest.approx(float(old["fork_N"]), rel=0.01)
    assert top == pytest.approx(float(old["upper_bearing_N"]), rel=0.03)
    assert bottom == pytest.approx(float(old["lower_bearing_N"]), rel=0.03)


def test_every_tube_has_a_sensible_size():
    for t in tubes():
        assert 0 < 2 * t["wall"] < t["od"] < 0.06


@pytest.mark.skipif(not shutil.which("ccx"), reason="CalculiX is not installed")
def test_calculix_moves_every_point_the_same_way():
    own, other = compare_calculix.compare()
    assert len(own) > 180
    assert np.abs(own - other).max() < 0.004
    assert np.corrcoef(own.ravel(), other.ravel())[0, 1] > 0.9999
