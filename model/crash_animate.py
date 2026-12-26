import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import cm, colors
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures"); V3 = os.path.join(ROOT, "3d")
CR = json.load(open(os.path.join(RES, "crash_dynamics.json")))
RJ = json.load(open(os.path.join(RES, "results.json")))
SY = fm.MAT["Sy"] / 1e6
fr = bike.build(4)
ext, h = bike.crash_ext(fr, [fm.RIDER], 1.0)
ou = bike.run(fr, [fm.RIDER], ext, gravity=False)
vm_per_N = ou["vm"] / 1e6 / h["Fbar"]
import crash_dynamics as cd

CL12 = [plt.cm.tab20(i) for i in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 7)]
ENAMES = [("tyre", "tyre"), ("rim", "rim / wheel crush"), ("fork_bend", "fork bending (plastic)"),
          ("frame", "frame head crush"), ("fork_susp", "fork spring+damper"), ("shock", "rear shock"),
          ("rider_link", "rider bracing"), ("wall_fric", "tyre-wall friction"),
          ("wheel_engine", "wheel crushed on engine"), ("head_wall", "head/headlight on wall")]

def series(r):
    H = r["hist"]
    t = np.array([x["t"] for x in H]) * 1e3
    a = np.array([x["a_f_g"] for x in H])
    Fw = np.array([x["Fn"] + x["Fh"] for x in H]) / 1e3
    Ffr = np.array([x["Fr"] for x in H])
    E = {k: np.array([x["W"][k] for x in H]) / 1e3 for k, _ in ENAMES}
    KEb = np.array([x["KE_bike"] for x in H]) / 1e3; KEr = np.array([x["KE_rider"] for x in H]) / 1e3
    return H, t, a, Fw, Ffr, E, KEb, KEr

fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
sumrows = {}
for v, col in (("30", "C0"), ("50", "C3")):
    r = CR[v]; H, t, a, Fw, Ffr, E, KEb, KEr = series(r)
    axs[0, 0].plot(t, -a, col, label=f"{v} km/h")
    axs[0, 1].plot(t, Fw, col, label=f"{v} km/h wall force")
    axs[0, 1].plot(t, np.abs(Ffr) / 1e3, col, ls="--", lw=1, label=f"{v} km/h frame head force")
    axs[1, 0].plot(t, np.degrees([x["q"][4] for x in H]), col, label=f"{v}: fork bend [deg]")
    axs[1, 0].plot(t, np.array([x["q"][3] for x in H]) * 1e3, col, ls="--", label=f"{v}: frame crush [mm]")
    axs[1, 1].plot(t, np.array([x["q"][5] for x in H]) * 1e3, col, label=f"{v}: fork travel [mm]")
    axs[1, 1].plot(t, np.array([cd.shock_comp(x["q"][6]) for x in H]) * 1e3 * cd.SHOCK["lever"], col, ls=":",
                   label=f"{v}: rear wheel travel [mm]")
    smax = np.abs(Ffr).max() * vm_per_N.max()
    sumrows[v] = dict(peak_decel_g=float(-a.min()), peak_decel_raw_g=float(-min(x["a_ch_g"] for x in H)), peak_wall_kN=float(Fw.max()),
                      peak_frame_kN=float(np.abs(Ffr).max() / 1e3), frame_sigma_linear_MPa=float(smax),
                      t_detach_ms=next((x["t"] * 1e3 for x in H if not x["attached"]), None),
                      perm=r["perm"], E0_kJ=r["E0"] / 1e3, W_kJ={k: r["W"][k] / 1e3 for k, _ in ENAMES},
                      Wp_kJ={k: w / 1e3 for k, w in r["Wp"].items()},
                      KE_bike_end_kJ=float(KEb[-1]), KE_rider_end_kJ=float(KEr[-1]),
                      balance_err_pct=float((r["E0"] - r["Ef"] - sum(r["W"].values())) / (r["E0"] - r["Ef"]) * 100))
axs[0, 0].set_ylabel("chassis deceleration [g], 100 Hz filtered"); axs[0, 1].set_ylabel("force [kN]")
axs[1, 0].set_ylabel("deg / mm"); axs[1, 1].set_ylabel("travel [mm]")
axs[1, 1].axhline(150, color="0.5", lw=.8); axs[1, 1].text(2, 153, "full travel 150 mm", fontsize=8)
for ax in axs.ravel():
    ax.set_xlabel("time [ms]"); ax.grid(alpha=.3); ax.legend(fontsize=7)
axs[0, 0].set_title("Computed crash pulse (not assumed)"); axs[0, 1].set_title("Wall and frame forces")
axs[1, 0].set_title("Permanent damage build-up"); axs[1, 1].set_title("Suspension during the crash")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "crash_dyn_timehist.png"), dpi=140); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, v in zip(axs, ("30", "50")):
    H, t, a, Fw, Ffr, E, KEb, KEr = series(CR[v])
    ax.stackplot(t, [E[k] for k, _ in ENAMES] + [KEb, KEr],
                 labels=[n for _, n in ENAMES] + ["bike kinetic", "rider kinetic"], alpha=.9, colors=CL12)
    ax.set_title(f"{v} km/h: where the energy goes"); ax.set_xlabel("time [ms]"); ax.set_ylabel("energy [kJ]")
    ax.grid(alpha=.3)
axs[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "crash_dyn_energy.png"), dpi=140, bbox_inches="tight"); plt.close(fig)
json.dump(sumrows, open(os.path.join(RES, "crash_dynamics_summary.json"), "w"), indent=1, default=float)
for v, s in sumrows.items():
    print(v, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in s.items() if k not in ("W_kJ",)})
    print("   absorbed:", {k: round(x, 2) for k, x in s["W_kJ"].items()})

nd = fm.nodes(); mem = fm.members()
head_names = {"HT", "HB"}
def local_xz(n):
    return nd[n][[0, 2]]
def head_weight(n):
    if n in head_names: return 1.0
    d = min(np.linalg.norm(local_xz(n) - local_xz(h_)) for h_ in head_names)
    return max(0.0, 1 - d / 0.35)
W_N = {n: head_weight(n) for n in nd}

def chassis_tf(q):
    th = q[2]; c, s = np.cos(th), np.sin(th)
    Rm = np.array([[c, -s], [s, c]])
    return lambda p: cd.p0 + np.array(q[:2]) + Rm @ (p - cd.p0)

def frame_xz(q):
    tf = chassis_tf(q); u = q[3]
    return {n: tf(local_xz(n) + np.array([-u * W_N[n], 0])) for n in nd}

import body_geometry as bg
HEAD_XZ = np.array([local_xz(h_) for h_ in head_names])
FORK0 = np.arctan2(*(cd.points(np.r_[np.zeros(7), cd.RIDER0])[4] - cd.points(np.r_[np.zeros(7), cd.RIDER0])[6])[::-1])
def body_world(q, pts, xw):
    tf = chassis_tf(q); u = q[3]
    def tfc(p):
        d = np.min(np.linalg.norm(HEAD_XZ - p, axis=1)); w = max(0.0, 1 - d / 0.35)
        return tf(p + np.array([-u * w, 0]))
    fa, hd = pts[6], pts[4]
    ang = np.arctan2(hd[1] - fa[1], hd[0] - fa[0]) - FORK0
    out = []
    for name, col, hw, W in bg.side_polys(tfc, hd, fa, fork_angle=ang):
        if name in ("headlight", "handlebar"):
            c, s_ = np.cos(q[2]), np.sin(q[2]); W = hd + (W - hd) @ np.array([[c, s_], [-s_, c]])
        W = W.copy(); W[:, 0] = np.minimum(W[:, 0], xw); W[:, 1] = np.maximum(W[:, 1], 0)
        out.append((name, col, hw, W))
    return out
BACK = ("engine", "radiator", "exhaust")

mem_vm_unit = np.zeros(len(mem))
for e, o in enumerate(fr.owner):
    mem_vm_unit[o] = max(mem_vm_unit[o], vm_per_N[e])

cmap = cm.turbo; norm = colors.Normalize(0, SY)
for v in ("30", "50"):
    r = CR[v]; H, t, a, Fw, Ffr, E, KEb, KEr = series(r)
    xw = r["x_wall"]
    idx = list(range(0, len(H), 2))
    fig = plt.figure(figsize=(12, 6.2))
    ax = fig.add_axes([0.03, 0.08, 0.6, 0.84]); a1 = fig.add_axes([0.69, 0.56, 0.29, 0.36]); a2 = fig.add_axes([0.69, 0.08, 0.29, 0.36])
    a1.plot(t, -a, "k", lw=1); a1.set_ylabel("chassis decel [g] (100 Hz)"); a1.grid(alpha=.3); cur1 = a1.axvline(0, color="r")
    a2.stackplot(t, [E[k] for k, _ in ENAMES] + [KEb, KEr], labels=[n for _, n in ENAMES] + ["bike KE", "rider KE"], alpha=.9, colors=CL12)
    a2.set_xlabel("time [ms]"); a2.set_ylabel("energy [kJ]"); a2.legend(fontsize=5.5, loc="upper right", ncol=2); cur2 = a2.axvline(0, color="r")
    yielded = np.zeros(len(mem), bool)
    def scene(ax, i, title=True, lim=(1.9, 0.35)):
        x = H[i]; q = x["q"]; pts = np.array(x["pts"])
        ax.clear(); ax.set_xlim(xw - lim[0], xw + lim[1]); ax.set_ylim(-0.05, 1.45); ax.set_aspect("equal"); ax.axis("off")
        ax.fill_between([xw, xw + 0.4], -0.05, 1.45, color="0.35"); ax.text(xw + 0.05, 1.3, "rigid\nwall", color="w", fontsize=9)
        ax.plot([xw - 2, xw], [0, 0], "k", lw=2)
        BW = body_world(q, pts, xw)
        for name, col, hw, W in BW:
            if name in BACK: ax.fill(W[:, 0], W[:, 1], color=col, ec="k", lw=.5, zorder=2.5)
        F = frame_xz(q); s_now = mem_vm_unit * abs(x["Fr"])
        fmax = max(abs(H[j]["Fr"]) for j in range(i + 1)); yielded[:] = mem_vm_unit * fmax > SY
        for m_, (na, nb, sec, g) in enumerate(mem):
            if na.endswith("_R") or nb.endswith("_R"): continue
            pa, pb = F[na], F[nb]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=cmap(norm(min(s_now[m_], SY))),
                    lw=2 + 60 * fm.SECTIONS[sec][0], solid_capstyle="round", zorder=3)
            if yielded[m_]:
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="k", lw=0.8, ls=":", zorder=4)
        fa, ra, hd = pts[6], pts[8], pts[4]
        for c_, lab in ((fa, "f"), (ra, "r")):
            th_ = np.linspace(0, 2 * np.pi, 80); rr = np.full_like(th_, cd.Rw)
            X = c_[0] + rr * np.cos(th_); Z = c_[1] + rr * np.sin(th_)
            X = np.minimum(X, xw); Z = np.maximum(Z, 0)
            ax.fill(X, Z, color="0.15", zorder=1); ax.plot(c_[0] + 0.6 * cd.Rw * np.cos(th_), c_[1] + 0.6 * cd.Rw * np.sin(th_), color="0.6", lw=1.5, zorder=2)
        ax.plot([hd[0], fa[0]], [hd[1], fa[1]], color="0.75", lw=6, zorder=5, solid_capstyle="round")
        piv = chassis_tf(q)(cd.PIV); ax.plot([piv[0], ra[0]], [piv[1], ra[1]], color="0.55", lw=6, zorder=2)
        sA = piv + np.array([[np.cos(q[2] + q[6]), -np.sin(q[2] + q[6])], [np.sin(q[2] + q[6]), np.cos(q[2] + q[6])]]) @ cd.SA0
        sS = chassis_tf(q)(cd.SS); ax.plot([sA[0], sS[0]], [sA[1], sS[1]], color="m", lw=5, zorder=2)
        for name, col, hw, W in BW:
            if name not in BACK: ax.fill(W[:, 0], W[:, 1], color=col, ec="k", lw=.5, zorder=5.5 if name in ("headlight", "front mudguard", "handlebar") else 4.5, alpha=.97 if name in ("headlight", "front mudguard", "handlebar") else .72)
        rp = pts[9]; al_ = 0.25 if rp[0] > xw - 0.05 else 1.0
        ax.add_patch(plt.Circle((rp[0], rp[1] + 0.25), 0.11, color="#f4a261", zorder=6, alpha=al_))
        if al_ < 1: ax.text(xw - 1.8, 1.35, "rider-wall impact not modelled", fontsize=8, color="0.4")
        ax.plot([rp[0], rp[0]], [rp[1] - 0.2, rp[1] + 0.15], color="#e76f51", lw=10, zorder=6, solid_capstyle="round", alpha=al_)
        if title: ax.set_title(f"{v} km/h into a rigid wall · t = {x['t']*1e3:5.1f} ms · decel {-x['a_f_g']:5.1f} g · "
                     f"frame {abs(x['Fr'])/1e3:4.1f} kN · rider {'on bike' if x['attached'] else 'SEPARATED'}", fontsize=10)
        return x
    def draw(k):
        x = scene(ax, idx[k])
        cur1.set_xdata([x["t"] * 1e3] * 2); cur2.set_xdata([x["t"] * 1e3] * 2)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.0, shrink=0.6)
    cb.set_label("frame von Mises [MPa] (linear, capped at yield 355; dotted = has yielded)", fontsize=8)
    an = FuncAnimation(fig, draw, frames=len(idx), interval=60)
    an.save(os.path.join(FIG, f"crash_anim_{v}kmh.gif"), writer=PillowWriter(fps=16), dpi=80)
    draw(len(idx) - 1); fig.savefig(os.path.join(FIG, f"crash_final_{v}kmh.png"), dpi=110)
    draw(int(len(idx) * 0.25)); fig.savefig(os.path.join(FIG, f"crash_mid_{v}kmh.png"), dpi=110)
    plt.close(fig)
    times = [0, 15, 30, 45, 60, 80, 110, 200] if v == "50" else [0, 15, 30, 45, 60, 85, 110, 200]
    fs, axs_ = plt.subplots(2, 4, figsize=(16, 7.2))
    tt_ = np.array([h["t"] for h in H]) * 1e3
    for a_, tm in zip(axs_.flat, times):
        i = int(np.argmin(abs(tt_ - tm))); xx = H[i]; scene(a_, i, title=False, lim=(1.75, 0.25))
        a_.set_title(f"t = {tt_[i]:.0f} ms · {-xx['a_f_g']:.0f} g · crush {xx['q'][3]*1e3:.0f} mm · fork {np.degrees(xx['q'][4]):.0f}°", fontsize=9)
    fs.suptitle(f"{v} km/h frontal impact, full-bike sequence (frame colours = von Mises, capped at yield; dotted = yielded)", fontsize=12)
    fs.colorbar(sm, ax=axs_, orientation="horizontal", fraction=0.03, pad=0.02, shrink=0.4, label="frame von Mises [MPa]")
    fs.savefig(os.path.join(FIG, f"crash_strip_{v}kmh.png"), dpi=100, bbox_inches="tight"); plt.close(fs)
    print("gif", v)

anim = {}
for v in ("30", "50"):
    r = CR[v]; H = r["hist"]
    fr_list = []
    for x in H[::2]:
        q = x["q"]; pts = np.array(x["pts"])
        piv = chassis_tf(q)(cd.PIV)
        sA = piv + np.array([[np.cos(q[2] + q[6]), -np.sin(q[2] + q[6])], [np.sin(q[2] + q[6]), np.cos(q[2] + q[6])]]) @ cd.SA0
        fr_list.append(dict(t=round(x["t"] * 1e3, 2), q=[round(c, 6) for c in q[:4]], F=round(abs(x["Fr"]), 1),
                            fa=pts[6].round(5).tolist(), ra=pts[8].round(5).tolist(), hd=pts[4].round(5).tolist(),
                            pv=piv.round(5).tolist(), sA=sA.round(5).tolist(), sS=chassis_tf(q)(cd.SS).round(5).tolist(),
                            rd=pts[9].round(5).tolist(), a=round(-x["a_f_g"], 2), on=x["attached"],
                            body=[W.round(4).tolist() for _, _, _, W in body_world(q, pts, r["x_wall"])]))
    anim[v] = dict(xw=r["x_wall"], frames=fr_list)
nodes_local = fr.X.copy()
names_by_index = {}
for n, i in fr.idx.items():
    names_by_index[i] = n
wts = []
for i in range(fr.n):
    p = fr.X[i][[0, 2]]
    d = min(np.linalg.norm(p - local_xz(h_)) for h_ in head_names)
    wts.append(1.0 if d < 1e-9 else max(0.0, 1 - d / 0.35))
data = dict(X=fr.X.round(5).tolist(), w=np.round(wts, 3).tolist(), el=[[i, j] for i, j, _ in fr.el],
            r=[fm.SECTIONS[k][0] / 2 for (_, _, k) in fr.el], vmN=vm_per_N.round(8).tolist(),
            p0=cd.p0.tolist(), Rw=cd.Rw, Sy=SY, anim=anim,
            parts=[dict(n=n, c=c, hw=hw) for n, _, c, hw, _ in bg.PARTS])
html = open(os.path.join(HERE, "crash_3d_template.html"), encoding="utf-8").read().replace("__DATA__", json.dumps(data))
open(os.path.join(V3, "crash_3d_animation.html"), "w", encoding="utf-8").write(html)
print("3d animation written")
