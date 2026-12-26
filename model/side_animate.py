import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import frame_model as fm, bike
import body_geometry as bg

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "figures")
D = json.load(open(os.path.join(ROOT, "results", "side_impact.json")))
P = D["params"]; SY = fm.MAT["Sy"] / 1e6
vmN = np.array(D["fe"]["vm_per_N"]) / 1e6
fr = bike.build(4)
zc = P["zc"]
LOADX = np.array([fr.X[fr.idx[n]] for n in D["load_nodes"]])
wN = np.array([max(0.0, 1 - np.min(np.linalg.norm(LOADX[:, [0, 2]] - X[[0, 2]], axis=1)) / 0.25) if X[1] > 0.02 else 0.0
               for X in fr.X])
PARTS = [(n, c, hw, np.array(prof)) for n, att, c, hw, prof in bg.PARTS]
ABS = []
for n, c, hw, Pp in PARTS:
    att = [p[1] for p in bg.PARTS if p[0] == n][0]
    if att == "head": Pp = Pp + fm.H_BOT[[0, 2]]
    if att == "fork": Pp = Pp + fm.FRONT_AXLE[[0, 2]]
    ABS.append((n, c, hw, Pp))

def tf_pts(h, X):
    c, s = np.cos(h["phi"]), np.sin(h["phi"])
    yl, zl = X[:, 1], X[:, 2] - zc
    return np.c_[X[:, 0], h["y"] + c * yl - s * zl, h["z"] + s * yl + c * zl]

def frame_world(h):
    X = fr.X.copy(); X[:, 1] -= wN * max(h["crush"], 0)
    return tf_pts(h, X)

def boxes(h):
    out = []
    for n, c, hw, Pp in ABS:
        x0, x1 = Pp[:, 0].min(), Pp[:, 0].max(); z0, z1 = Pp[:, 1].min(), Pp[:, 1].max()
        corners = np.array([[x, y, z] for x in (x0, x1) for y in (-hw, hw) for z in (z0, z1)])
        if n in ("engine", "exhaust", "radiator"):
            corners[corners[:, 1] > 0, 1] -= 0.5 * max(h["crush"] - 0.04, 0)
        out.append((n, c, tf_pts(h, corners)))
    return out

def wheels(h):
    th = np.linspace(0, 2 * np.pi, 40); W = []
    for cx, wd in ((fm.FRONT_AXLE[0], 0.11), (fm.REAR_AXLE[0], 0.15)):
        X = np.c_[cx + fm.R_WHEEL * np.cos(th), np.zeros_like(th), fm.R_WHEEL + fm.R_WHEEL * np.sin(th)]
        W.append((tf_pts(h, X), wd))
    return W

cmap = cm.turbo; norm = colors.Normalize(0, SY)
FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]

def draw_front(ax, h, Fmax, full=True):
    ax.clear(); ax.set_aspect("equal"); ax.axis("off")
    yb = h["y"]; ax.set_xlim(yb - 1.15, yb + 1.25); ax.set_ylim(-0.05, 1.5)
    ax.plot([yb - 1.3, yb + 1.4], [0, 0], "k", lw=1.5)
    yc = h["yc"]
    ax.fill([yc, yc + 1.6, yc + 1.6, yc], [0.18, 0.18, 0.75, 0.75], color="#5b7fa6", zorder=1)
    ax.fill([yc - 0.0, yc + 0.12, yc + 0.12, yc], [0.30, 0.30, 0.60, 0.60], color="#2f4a66", zorder=2)
    ax.text(yc + 0.8, 0.45, "car\n1400 kg", color="w", ha="center", fontsize=8, zorder=3)
    for Wp, wd in wheels(h):
        yy, zz = Wp[:, 1], Wp[:, 2]
        ax.fill(np.r_[yy - wd / 2, (yy + wd / 2)[::-1]], np.r_[zz, zz[::-1]], color="0.15", zorder=1.5)
    for n, c, C in boxes(h):
        hull = C[:, 1:]; ang = np.arctan2(hull[:, 1] - hull[:, 1].mean(), hull[:, 0] - hull[:, 0].mean())
        o = np.argsort(ang); ax.fill(hull[o, 0], hull[o, 1], color=c, ec="k", lw=.4, alpha=.55, zorder=2.5)
    Xw = frame_world(h); s_now = vmN * h["Ff"]; yld = vmN * Fmax > SY
    for e, (i, j, k) in enumerate(fr.el):
        ax.plot(Xw[[i, j], 1], Xw[[i, j], 2], color=cmap(norm(min(s_now[e], SY))), lw=2.2, zorder=3, solid_capstyle="round")
        if yld[e]: ax.plot(Xw[[i, j], 1], Xw[[i, j], 2], color="k", lw=.6, ls=":", zorder=4)
    al = 1.0 if h["attached"] else 0.6
    ax.add_patch(plt.Circle((h["yr"], h["zr"] + 0.35), 0.11, color="#f4a261", zorder=6, alpha=al))
    ax.plot([h["yr"], h["yr"]], [h["zr"] - 0.15, h["zr"] + 0.24], color="#e76f51", lw=10, zorder=6, solid_capstyle="round", alpha=al)
    ax.text(yb - 1.1, 1.44, "front view (looking rearward) · car strikes the bike's left side", fontsize=8, color="0.35")

def draw_3d(ax, h, Fmax):
    ax.clear(); ax.set_axis_off()
    ax.set_xlim(-0.5, 1.8); ax.set_ylim(-1.2, 1.4); ax.set_zlim(0, 1.5); ax.set_box_aspect((2.3, 2.6, 1.5)); ax.view_init(18, -35)
    yc = h["yc"]
    car = np.array([[x, y, z] for x in (-0.2, 1.6) for y in (yc, yc + 1.6) for z in (0.18, 0.75)])
    ax.add_collection3d(Poly3DCollection([car[f] for f in FACES], facecolor="#5b7fa6", edgecolor="k", lw=.2, alpha=.35))
    for Wp, wd in wheels(h): ax.plot(Wp[:, 0], Wp[:, 1], Wp[:, 2], color="0.15", lw=3)
    for n, c, C in boxes(h):
        ax.add_collection3d(Poly3DCollection([C[f] for f in FACES], facecolor=c, edgecolor="k", lw=.15, alpha=.45))
    Xw = frame_world(h); s_now = vmN * h["Ff"]
    ax.add_collection(Line3DCollection([(Xw[i], Xw[j]) for i, j, _ in fr.el], colors=cmap(norm(np.minimum(s_now, SY))), lw=1.8))
    ax.plot([0.48, 0.48], [h["yr"], h["yr"]], [h["zr"] - 0.15, h["zr"] + 0.24], color="#e76f51", lw=7)
    ax.scatter([0.48], [h["yr"]], [h["zr"] + 0.35], s=120, color="#f4a261")

def series(H):
    t = np.array([h["t"] for h in H]) * 1e3
    return t, np.array([h["a_f_g"] for h in H]), np.array([h["Fb"] for h in H]) / 1e3, np.array([h["Ff"] for h in H]) / 1e3, \
        np.array([h["Fe"] for h in H]) / 1e3, np.degrees([h["phi"] for h in H]), np.array([h["crush"] for h in H]) * 1e3

ENAMES = [("frame", "frame side crush"), ("engine_contact", "engine-case contact"), ("bumper", "car bumper crush"),
          ("friction", "tyre-ground friction"), ("rider_link", "rider bracing"), ("ground_hits", "bike hits ground"),
          ("rider_ground", "rider hits ground")]
summ = {}
for v in ("25", "40"):
    run = D["runs"][v]; H = run["hist"]; s = run["summary"]
    t, a, Fb, Ff, Fe, ph, cr = series(H)
    Fcum = np.maximum.accumulate(np.array([h["Ff"] for h in H]))
    fig = plt.figure(figsize=(13, 6.4))
    axF = fig.add_axes([0.0, 0.08, 0.42, 0.84]); ax3 = fig.add_axes([0.40, 0.08, 0.34, 0.84], projection="3d")
    a1 = fig.add_axes([0.78, 0.58, 0.2, 0.34]); a2 = fig.add_axes([0.78, 0.10, 0.2, 0.34])
    a1.plot(t, Fb, label="bumper"); a1.plot(t, Ff, label="frame"); a1.plot(t, Fe, label="engine case", lw=.8)
    a1.set_ylabel("force [kN]"); a1.legend(fontsize=6); a1.grid(alpha=.3); c1 = a1.axvline(0, color="r")
    a2.plot(t, -ph, "k"); a2.set_ylabel("roll [deg]"); a2.set_xlabel("time [ms]"); a2.grid(alpha=.3); c2 = a2.axvline(0, color="r")
    idx = list(range(0, len(H), 1))
    def draw(k):
        h = H[idx[k]]; Fm = Fcum[idx[k]]
        draw_front(axF, h, Fm); draw_3d(ax3, h, Fm)
        fig.suptitle(f"Side impact · car at {v} km/h · t = {h['t']*1e3:5.1f} ms · frame force {h['Ff']/1e3:4.1f} kN · "
                     f"crush {h['crush']*1e3:4.0f} mm · roll {abs(np.degrees(h['phi'])):3.0f}° · rider {'on bike' if h['attached'] else 'SEPARATED'}",
                     fontsize=10)
        c1.set_xdata([t[idx[k]]] * 2); c2.set_xdata([t[idx[k]]] * 2)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axF, orientation="horizontal", fraction=0.04, pad=0.0, shrink=0.7)
    cb.set_label("frame von Mises [MPa] (linear, capped at yield; dotted = yielded)", fontsize=8)
    FuncAnimation(fig, draw, frames=len(idx), interval=60).save(os.path.join(FIG, f"side_anim_{v}kmh.gif"), writer=PillowWriter(fps=15), dpi=75)
    plt.close(fig)
    times = [0, 10, 20, 35, 50, 80, 120, 200]
    fs = plt.figure(figsize=(16, 8.6))
    for k, tm in enumerate(times):
        i = int(np.argmin(abs(t - tm))); h = H[i]
        axf = fs.add_subplot(2, 4, k + 1); draw_front(axf, h, Fcum[i]); axf.texts[-1].set_visible(False)
        axf.set_title(f"t = {t[i]:.0f} ms · frame {Ff[i]:.0f} kN · crush {cr[i]:.0f} mm · roll {abs(ph[i]):.0f}°", fontsize=9)
    fs.suptitle(f"Side impact, car at {v} km/h into the bike's left side: front view sequence (frame colours = von Mises capped at yield; dotted = yielded)", fontsize=12)
    fs.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=fs.axes, orientation="horizontal", fraction=0.03, pad=0.02, shrink=0.4, label="frame von Mises [MPa]")
    fs.savefig(os.path.join(FIG, f"side_strip_{v}kmh.png"), dpi=95, bbox_inches="tight"); plt.close(fs)
    f3 = plt.figure(figsize=(14, 5))
    for k, tm in enumerate((0, 35, 120)):
        i = int(np.argmin(abs(t - tm))); a3 = f3.add_subplot(1, 3, k + 1, projection="3d"); draw_3d(a3, H[i], Fcum[i])
        a3.set_title(f"t = {t[i]:.0f} ms", fontsize=10)
    f3.suptitle(f"Side impact, car at {v} km/h: 3D view", fontsize=12)
    f3.savefig(os.path.join(FIG, f"side_3d_{v}kmh.png"), dpi=100, bbox_inches="tight"); plt.close(f3)
    summ[v] = dict(t=t, a=a, Fb=Fb, Ff=Ff, Fe=Fe, ph=ph, cr=cr, H=H)
    print("side visuals", v)

fig, axs = plt.subplots(2, 2, figsize=(14, 8.5))
for v, ls in (("25", "-"), ("40", "--")):
    S_ = summ[v]
    axs[0, 0].plot(S_["t"], S_["Fb"], "C0" + ls, label=f"{v}: bumper"); axs[0, 0].plot(S_["t"], S_["Ff"], "C3" + ls, label=f"{v}: frame side")
    axs[0, 1].plot(S_["t"], np.abs(S_["a"]), "k" + ls, label=f"{v} km/h")
    axs[1, 0].plot(S_["t"], S_["cr"], "C2" + ls, label=f"{v}: side crush [mm]"); axs[1, 0].plot(S_["t"], np.abs(S_["ph"]), "C1" + ls, label=f"{v}: roll [deg]")
axs[0, 0].axhline(D["fe"]["F_yield"] / 1e3, color="0.4", lw=.8, ls=":"); axs[0, 0].text(250, D["fe"]["F_yield"] / 1e3 + 1, "first yield", fontsize=8)
axs[0, 0].axhline(D["fe"]["F_hinge"] / 1e3, color="0.4", lw=.8, ls="-."); axs[0, 0].text(250, D["fe"]["F_hinge"] / 1e3 + 1, "first hinge", fontsize=8)
axs[0, 0].set_ylim(0, 100)
for a_, tt, yl in ((axs[0, 0], "Bumper and frame forces", "force [kN]"), (axs[0, 1], "Bike lateral acceleration (100 Hz)", "|a_y| [g]"),
                   (axs[1, 0], "Side crush and roll-over", "mm / deg")):
    a_.set_title(tt); a_.set_ylabel(yl); a_.set_xlabel("time [ms]"); a_.legend(fontsize=8); a_.grid(alpha=.3)
H = summ["40"]["H"]; t = summ["40"]["t"]
E = {k: np.array([h["W"][k] for h in H]) / 1e3 for k, _ in ENAMES}
KEb = np.array([h["KE_bike"] for h in H]) / 1e3; PEb = np.array([h["PE"] for h in H]) / 1e3
axs[1, 1].stackplot(t, [np.maximum(E[k], 0) for k, _ in ENAMES] + [KEb, np.maximum(PEb, 0)],
                    labels=[n for _, n in ENAMES] + ["bike + rider kinetic", "potential (lifted)"], alpha=.9,
                    colors=[plt.cm.tab20(i) for i in (6, 2, 0, 14, 8, 10, 12, 4, 16)])
axs[1, 1].set_title("40 km/h: energy taken out of the car (kJ)"); axs[1, 1].set_xlabel("time [ms]"); axs[1, 1].legend(fontsize=7, loc="upper left")
axs[1, 1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "side_timehist.png"), dpi=110); plt.close(fig)
print("side time histories done")
