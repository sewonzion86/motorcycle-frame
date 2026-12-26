import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "model"), str(ROOT / "checks")]

import bike
import frame_model as fm
import second_solver

STORED = json.loads((ROOT / "results" / "results.json").read_text())
SOLO, FULL = [fm.RIDER], [fm.RIDER, fm.PILLION, fm.LUGGAGE]
CASES = [("static_solo", SOLO), ("static_2up", FULL), ("brake_solo", SOLO), ("brake_2up", FULL)]


def program(path, *arguments):
    r = subprocess.run([sys.executable, str(ROOT / path), *arguments], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout


def solve(name, load, pieces=4):
    frame = bike.build(pieces)
    ext, _ = bike.braking_ext(frame, load, STORED["cases"][name]["decel_g"])
    return frame, bike.run(frame, load, ext)


def test_solver_agrees_with_exact_solutions():
    assert "ALL PASS" in program("model/verify_solver.py")


@pytest.mark.parametrize("name,load", CASES)
def test_riding_cases_agree_with_the_report(name, load):
    frame, o = solve(name, load)
    old = STORED["cases"][name]
    assert o["vm"].max() / 1e6 == pytest.approx(old["max_vm_MPa"], rel=1e-6)
    assert 1000 * np.linalg.norm(o["U"].reshape(-1, 6)[:, :3], axis=1).max() == pytest.approx(old["max_disp_mm"], rel=1e-6)
    assert o["reaction_max"] < 1e-6


def test_finer_mesh_gives_the_same_stress():
    assert solve("brake_2up", FULL, 8)[1]["vm"].max() == pytest.approx(solve("brake_2up", FULL, 4)[1]["vm"].max(), rel=0.001)


def test_second_solver_agrees():
    frame, o = solve("brake_2up", FULL)
    other, loads, held = second_solver.braking()
    moved, _ = other.solve(loads, held)
    assert other.mass() == pytest.approx(frame.frame_mass, rel=0.001)
    assert other.stress(moved).max() == pytest.approx(o["vm"].max(), rel=0.002)
    a, b = (np.linalg.norm(u.reshape(-1, 6)[:, :3], axis=1).max() for u in (moved, o["U"]))
    assert a == pytest.approx(b, rel=0.001)


def test_rear_wheel_lifts_where_the_hand_calculation_says():
    frame = bike.build(4)
    for load, limit in ((SOLO, 1.02), (FULL, 1.06)):
        _, info = bike.braking_ext(frame, load, 0.0)
        assert (fm.WHEELBASE - info["cg"][0]) / info["cg"][2] == pytest.approx(limit, abs=0.015)


@pytest.mark.skipif(not shutil.which("ccx"), reason="CalculiX is not installed")
def test_calculix_agrees():
    program("model/ccx_crosscheck.py", "16")
    r = json.loads((ROOT / "results" / "ccx_crosscheck_n16.json").read_text())
    assert r["max_disp_ccx_mm"] == pytest.approx(r["max_disp_py_mm"], rel=0.005)
    assert r["disp_correlation"] > 0.9999
