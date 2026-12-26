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

![Frontal crash at 50 km/h, slowed down](images/frontal_crash_50.gif)

*Frontal crash at 50 km/h, slowed down about 20 times. The fork folds first, then the steering head is pushed back onto the engine.*

## How it was checked

| Check | Result |
|---|---|
| Exact formulas for a cantilever, a twisted bar and a buckling column | equal within 0.001% |
| The same frame in the open program CalculiX | largest displacement 0.3201 mm against 0.3206 mm |
| Hand calculation of the fork and the steering bearings | within about 10% |
| A second solver, written from the table of tubes alone | same stress, 101.6 against 101.5 MPa |
| Energy balance of the frontal crash | closes within 0.4% |

GitHub runs CalculiX and all tests on every change.

## Run it

```
pip install -r requirements.txt
python handcalc/handcalcs.py
python model/run_cases.py
python model/suspension.py
python model/crash_dynamics.py
python model/side_impact.py
python -m pytest
```

Run the hand calculation first, because the other programs read its results. The pictures appear in `figures/`. `model/ccx_crosscheck.py` needs CalculiX (`sudo apt install calculix-ccx`).

## Files

| File | What it does |
|---|---|
| `handcalc/handcalcs.py` | Wheel loads, fork force, bearing forces and crash pulses by hand |
| `model/beamfe.py` | The finite-element solver: tubes that stretch, bend, twist and buckle |
| `model/frame_model.py`, `bike.py` | The frame with its 54 tubes, the masses of the motorcycle and the loads |
| `model/run_cases.py` | Riding cases, largest load, fatigue, buckling and the first tube to fail in a crash |
| `model/suspension.py` | Sag, travel and stiffness |
| `model/crash_dynamics.py`, `side_impact.py` | The two crash models over time |
| `model/ccx_crosscheck.py`, `verify_solver.py` | Checks against CalculiX and exact solutions |
| `model/contour_atlas.py`, `field_contours.py`, `crash_animate.py`, `side_animate.py`, `viewer3d.py` | Pictures, animations and 3D views |
| `model/export_cad.py` | Writes the table of tubes, the STL model, the SolidWorks sketch and the ANSYS file |
| `checks/second_solver.py` | The braking case solved again from the table of tubes |
| `test_frame.py` | 9 tests |
| `cad/`, `calculix/`, `ansys/` | STEP and STL model, SolidWorks sketch, and the hard braking case as input files |
| `3d/` | The frame in 3D, and the frontal crash as a 3D animation. Download a file and open it in a browser |
| `results/` | All results as JSON |

The ANSYS file is there for a further check. I have no result from it to show. The second solver was added for this repository.

## Limits

- Tube sizes, springs and the split of the masses are assumptions.
- The joints are rigid, and the local stress at a weld is not resolved. That needs a finer model.
- The engine does not help to carry the load. In a real motorcycle it does.
- The crash models are simple. They show what gives way first, not how a rider is hurt.

Sewon Zion S, B.E. Aeronautical Engineering. More projects: [github.com/sewonzion86](https://github.com/sewonzion86)
