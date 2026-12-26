from pathlib import Path

import numpy as np
import pyvista as pv

from second_solver import YIELD, braking

IMAGES = Path(__file__).resolve().parents[1] / "images"


def picture(name="stress_braking.png", scale=60):
    pv.OFF_SCREEN = True
    frame, loads, held = braking()
    moved, _ = frame.solve(loads, held)
    stress = frame.stress(moved) / 1e6
    shift = moved.reshape(-1, 6)[:, :3] * scale
    plot = pv.Plotter(window_size=(2200, 1250), off_screen=True)
    plot.set_background("white")
    limits = (0, 100)
    for (i, j, k), s in zip(frame.elements, stress):
        line = pv.Line(frame.points[i] + shift[i], frame.points[j] + shift[j])
        line["von Mises stress (MPa)"] = s
        tube = line.tube(radius=frame.members[k]["od"] / 2, n_sides=28)
        plot.add_mesh(tube, scalars="von Mises stress (MPa)", cmap="turbo", clim=limits, smooth_shading=True, show_scalar_bar=False, ambient=0.25)
        plot.add_mesh(pv.Sphere(radius=frame.members[k]["od"] / 2, center=frame.points[j] + shift[j]), color=None, scalars=np.full(842, s[1]), cmap="turbo", clim=limits, show_scalar_bar=False, smooth_shading=True, ambient=0.25)
    plot.add_scalar_bar(title="von Mises stress (MPa)", n_labels=6, vertical=False, width=0.32, height=0.05, position_x=0.34, position_y=0.04, color="#1B2530", title_font_size=30, label_font_size=28, font_family="arial", fmt="%.0f")
    plot.camera_position = [(1.9, -2.2, 1.45), (0.52, 0.0, 0.60), (0, 0, 1)]
    plot.camera.zoom(1.42)
    plot.enable_anti_aliasing("ssaa")
    plot.screenshot(IMAGES / name)
    print(f"highest stress {stress.max():.1f} MPa, safety factor against yield {YIELD / 1e6 / stress.max():.2f}")


if __name__ == "__main__":
    picture()
