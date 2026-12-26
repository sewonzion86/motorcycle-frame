# Trellis frame for a 400-class motorcycle

[![tests](https://github.com/sewonzion86/motorcycle-frame/actions/workflows/tests.yml/badge.svg)](https://github.com/sewonzion86/motorcycle-frame/actions/workflows/tests.yml)

A trellis frame is a small bridge that has to survive braking, potholes and, at worst, a crash. I built one for a motorcycle of the class of the Husqvarna Svartpilen 401, wrote a finite-element program for it and asked what gives way first. The layout is my own, drawn from published dimensions. It is not the original part.

![Stress in the frame in hard braking with two people and luggage](images/stress_braking.png)

*Hard braking at 1.01 g with two people and luggage. The bending is drawn 60 times larger than it is.*

## What came out

| Question | Answer |
|---|---|
| Highest stress in hard braking, two people and luggage | 101.5 MPa, safety factor 3.5 |
| Largest displacement in that case | 0.32 mm |
| What limits the load | the welds, at about 197 kg. The tubes alone would carry 3,550 kg |
| Rated load | 175 kg, which is 96% of what the welds allow |
| Stiffness of the frame in torsion | 2.46 kN m per degree |
| Rear suspension with two people and luggage | sinks by 67% of its travel, so the spring needs about 22 mm more preload |
| Frontal crash at 30 km/h | the fork bends by 28°, the frame survives |
| Frontal crash at 50 km/h | the steering head is pushed back by 97 mm |
| Car into the side at 25 to 40 km/h | the engine case carries most of the load |

The complete study with all stress fields is in [reports/motorcycle-frame-report.pdf](reports/motorcycle-frame-report.pdf).

![Highest stress against braking and load](images/stress_map.png)

![Frontal crash at 50 km/h](images/frontal_crash_50.png)

## How it was checked

| Check | Result |
|---|---|
| Exact formulas for a cantilever and a twisted bar | equal |
| The same frame in the open program CalculiX | largest displacement 0.3201 mm against 0.3206 mm |
| Hand calculation of the fork and the steering bearings | within 2% in braking |
| Twice as many elements | highest stress changes by less than 0.5% |

GitHub runs CalculiX and all tests on every change.

## Run it

```
pip install -r requirements.txt
python run_checks.py
python hand_checks.py
python stiffness.py
python -m pytest
```

`compare_calculix.py` needs CalculiX (`sudo apt install calculix-ccx`). `draw_stress.py` needs `pip install pyvista`.

## Files

| File | What it does |
|---|---|
| `frame.py` | The finite-element program: tubes that stretch, bend and twist |
| `run_checks.py` | Hard braking case and stiffness of the frame |
| `hand_checks.py` | Wheel loads, fork force and bearing forces by hand |
| `stiffness.py` | Stiffness of the frame at the steering head |
| `compare_calculix.py` | Runs CalculiX and compares every point |
| `test_frame.py` | 10 tests |
| `cad/` | Table of all 54 tubes, STEP and STL model, and a SolidWorks macro that draws the sketch |
| `calculix/`, `ansys/` | The hard braking case as input files for CalculiX and ANSYS |
| `viewer/` | The frame in 3D, and the frontal crash as an animation. Download a file and open it in a browser |
| `results/` | The four riding cases and the frontal crash from the original run, with the crash settings |

## What is rebuilt here

The original program is not part of this repository. `frame.py` was written again from the table of tubes and the input file. It gives the same mass, stiffness and stress as the original run. The crash and suspension calculations are described in the report. Their settings and results are in `results/`, but their code is not included yet. The ANSYS file is there for a further check. I have no result from it to show.

## Limits

- Tube sizes, springs and the split of the masses are assumptions.
- The joints are rigid, and the local stress at a weld is not resolved. That needs a finer model.
- The engine does not help to carry the load. In a real motorcycle it does.
- The crash models are simple. They show what gives way first, not how a rider is hurt.

Sewon Zion S, B.E. Aeronautical Engineering. More projects: [github.com/sewonzion86](https://github.com/sewonzion86)
