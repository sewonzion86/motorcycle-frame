import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import bike, frame_model as fm
import body_geometry as bg

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "figures")
hc = json.load(open(os.path.join(ROOT, "handcalc", "handcalc_results.json")))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
SY = fm.MAT["Sy"] / 1e6
SOLO = [fm.RIDER]; FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]
fr = bike.build(4)
scale = lambda pl, k: [(n, m * k, p, c, a) for (n, m, p, c, a) in pl]
gs, gf = hc["braking_cases_g"]["solo"], hc["braking_cases_g"]["2up+luggage"]
ky = R["max_load"]["k_yield_static"]; gp = min(p["a_peak_g"] for p in R["crash"]["pulses"])
CASES = [
    ("static_solo", "Static 1 g, solo rider", SOLO, lambda: bike.braking_ext(fr, SOLO, 0)[0], True, 1.0),
    ("static_2up", "Static 1 g, rider + pillion + luggage", FULL, lambda: bike.braking_ext(fr, FULL, 0)[0], True, 1.0),
    ("brake_solo", f"Hard braking solo, {gs:.2f} g", SOLO, lambda: bike.braking_ext(fr, SOLO, gs)[0], True, 1.0),
    ("brake_2up", f"Hard braking 2-up, {gf:.2f} g", FULL, lambda: bike.braking_ext(fr, FULL, gf)[0], True, 1.0),
    ("maxload", f"Static at first-yield payload ({ky*175:.0f} kg)", scale(FULL, ky),
     lambda: bike.braking_ext(fr, scale(FULL, ky), 0)[0], True, 1.0),
    ("crash_qs", f"Quasi-static frontal crash, {gp:.0f} g (linear)", SOLO,
     lambda: bike.crash_ext(fr, SOLO, 1.0)[0], False, gp),
]
VIEWS = [("side (x-z)", (0, 2)), ("top (x-y)", (0, 1)), ("3D", None)]

def panel(ax, X, val, norm, cmap, view, lw=3.0, title=""):
    segs = [(X[i], X[j]) for i, j, _ in fr.el]
    c = cmap(norm(val))
    if view is None:
        ax.add_collection(Line3DCollection(segs, colors=c, lw=lw))
        ax.set_xlim(-0.2, 1.25); ax.set_ylim(-0.35, 0.35); ax.set_zlim(0.15, 1.0)
        ax.set_box_aspect((1.45, 0.7, 0.85)); ax.view_init(22, -58)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    else:
        a, b = view
        ax.add_collection(LineCollection([(s[0][[a, b]], s[1][[a, b]]) for s in segs], colors=c, lw=lw,
                                         capstyle="round"))
        ax.set_xlim(-0.2, 1.25); ax.set_ylim((0.15, 1.0) if b == 2 else (-0.3, 0.3))
        ax.set_aspect("equal"); ax.grid(alpha=.25); ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)

summary = {}
for key, title, pl, extf, grav, fac in CASES:
    o = bike.run(fr, pl, extf(), gravity=grav)
    U = o["U"].reshape(-1, 6)[:, :3] * fac
    vm = o["vm"] / 1e6 * fac
    umag = np.linalg.norm(U, axis=1)
    uel = np.array([0.5 * (umag[i] + umag[j]) for i, j, _ in fr.el]) * 1e3
    fos = SY / np.maximum(vm, 1e-6)
    dsc = 0.05 / max(np.abs(U).max(), 1e-12)
    Xd = fr.X + dsc * U
    fig = plt.figure(figsize=(15, 11))
    G = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.04], wspace=0.15, hspace=0.3)
    rows = [("von Mises [MPa]", vm, colors.Normalize(0, min(vm.max(), SY) if key == "crash_qs" else vm.max()), cm.turbo, Xd),
            ("displacement magnitude [mm]", uel, colors.Normalize(0, uel.max()), cm.viridis, Xd),
            ("FoS vs yield (log, red < 2)", fos, colors.LogNorm(1, 50), cm.RdYlGn, fr.X)]
    for r, (lab, val, norm, cmap, XX) in enumerate(rows):
        for c_, (vname, view) in enumerate(VIEWS):
            ax = fig.add_subplot(G[r, c_], projection="3d" if view is None else None)
            panel(ax, XX, np.clip(val, norm.vmin if not isinstance(norm, colors.LogNorm) else 1, None), norm, cmap, view,
                  title=f"{lab} - {vname}")
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, cax=fig.add_subplot(G[r, 3]), label=lab)
    fig.suptitle(f"Contour atlas - {title}\nmax σvm {vm.max():.1f} MPa · min FoS {fos.min():.2f} · max |u| {umag.max()*1e3:.3f} mm · "
                 f"deformed shape x{dsc:.0f} (rows 1-2)" + ("\nlinear elastic: colours capped at yield, values above 355 MPa mean that tube has yielded" if key == "crash_qs" else ""), fontsize=12)
    fig.savefig(os.path.join(FIG, f"atlas_{key}.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    summary[key] = dict(title=title, max_vm=float(vm.max()), min_fos=float(fos.min()), max_u_mm=float(umag.max() * 1e3))
    print(key, summary[key])
json.dump(summary, open(os.path.join(ROOT, "results", "atlas_summary.json"), "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax = axs[0]
ident = lambda p: np.asarray(p, float)
polys = bg.side_polys(ident, fm.H_BOT[[0, 2]], fm.FRONT_AXLE[[0, 2]])
for c, lab in ((fm.FRONT_AXLE, "f"), (fm.REAR_AXLE, "r")):
    ax.add_patch(plt.Circle((c[0], c[2]), fm.R_WHEEL, color="0.15", zorder=1))
    ax.add_patch(plt.Circle((c[0], c[2]), 0.6 * fm.R_WHEEL, fill=False, color="0.6", lw=1.5, zorder=2))
for name, col, hw, W in polys:
    if name in ("engine", "radiator", "exhaust"):
        ax.fill(W[:, 0], W[:, 1], color=col, zorder=2, ec="k", lw=.5)
nd = fm.nodes()
for a, b, s, g in fm.members():
    if a.endswith("_R") or b.endswith("_R"): continue
    pa, pb = nd[a], nd[b]
    ax.plot([pa[0], pb[0]], [pa[2], pb[2]], color="#c0392b", lw=1.5 + 50 * fm.SECTIONS[s][0], zorder=3, solid_capstyle="round")
for name, col, hw, W in polys:
    if name not in ("engine", "radiator", "exhaust"):
        ax.fill(W[:, 0], W[:, 1], color=col, zorder=4, ec="k", lw=.5, alpha=.95)
        ax.text(W[:, 0].mean(), W[:, 1].max() + 0.015, name, fontsize=7, ha="center", zorder=6)
for name in ("engine", "radiator", "exhaust"):
    W = [p for p in polys if p[0] == name][0][3]; ax.text(W[:, 0].mean(), W[:, 1].mean(), name, fontsize=7, ha="center", color="w", zorder=6)
ax.plot([fm.H_BOT[0], fm.FRONT_AXLE[0]], [fm.H_BOT[2], fm.FRONT_AXLE[2]], color="0.75", lw=6, zorder=5)
ax.plot([fm.PIVOT[0], fm.REAR_AXLE[0]], [fm.PIVOT[2], fm.REAR_AXLE[2]], color="0.5", lw=6, zorder=2)
ax.plot([fm.SHOCK_LOWER[0], fm.CENTRE["S"][0]], [fm.SHOCK_LOWER[2], fm.CENTRE["S"][2]], color="m", lw=5, zorder=2)
ax.plot([-0.5, 1.9], [0, 0], "k", lw=1.5)
ax.set_aspect("equal"); ax.set_xlim(-0.45, 1.8); ax.set_ylim(-0.03, 1.1); ax.grid(alpha=.2)
ax.set_title(f"Full-bike representative geometry (own shapes): wheelbase {fm.WHEELBASE*1e3:.0f} mm, rake {fm.RAKE_DEG:.0f}°, "
             f"trail {fm.TRAIL*1e3:.0f} mm, wet mass {fm.BIKE_MASS_WET:.0f} kg", fontsize=9)
ax3 = fig.add_subplot(1, 2, 2, projection="3d"); axs[1].remove()
for name, col, hw, W in polys:
    P3a = [(x, hw, z) for x, z in W]; P3b = [(x, -hw, z) for x, z in W]
    faces = [P3a, P3b] + [[P3a[k], P3a[(k + 1) % len(W)], P3b[(k + 1) % len(W)], P3b[k]] for k in range(len(W))]
    ax3.add_collection3d(Poly3DCollection(faces, facecolor=col, edgecolor="k", lw=.2, alpha=.55))
ax3.add_collection(Line3DCollection([(fr.X[i], fr.X[j]) for i, j, _ in fr.el], colors="#c0392b", lw=2))
th = np.linspace(0, 2 * np.pi, 60)
for c in (fm.FRONT_AXLE, fm.REAR_AXLE):
    ax3.plot(c[0] + fm.R_WHEEL * np.cos(th), 0 * th, c[2] + fm.R_WHEEL * np.sin(th), color="0.2", lw=3)
ax3.set_xlim(-0.4, 1.7); ax3.set_ylim(-0.5, 0.5); ax3.set_zlim(0, 1.1); ax3.set_box_aspect((2.1, 1.0, 1.1))
ax3.view_init(20, -55); ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([]); ax3.set_title("3D view", fontsize=9)
fig.savefig(os.path.join(FIG, "full_bike_geometry.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("full bike geometry figure done")
