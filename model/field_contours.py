import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import cm, colors
import bike, frame_model as fm
import side_impact as si

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "figures")
hc = json.load(open(os.path.join(ROOT, "handcalc", "handcalc_results.json")))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
SY = fm.MAT["Sy"]
fr = si.fr
SOLO = [fm.RIDER]; FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]
scale = lambda pl, k: [(n, m * k, p, c, a) for (n, m, p, c, a) in pl]
NS, NE = 7, 7

def field_data(U):
    out = []
    Un = U.reshape(-1, 6)[:, :3]
    for (i, j, key), (T, Lm, kl, dofs) in zip(fr.el, fr.cache):
        f = kl @ (T @ U[dofs]); p = fr.props[key]; lam = T[:3, :3]
        e1 = lam[0]
        Mi = lam.T @ (-f[3:6]); Mj = lam.T @ f[9:12]
        N = f[6]; tau = abs(f[9]) * (p["D"] / 2) / p["J"]
        s = np.linspace(0, 1, NS)
        Mg = (1 - s)[:, None] * Mi + s[:, None] * Mj
        Xs = (1 - s)[:, None] * fr.X[i] + s[:, None] * fr.X[j]
        um = np.linalg.norm((1 - s)[:, None] * Un[i] + s[:, None] * Un[j], axis=1)
        out.append(dict(Xs=Xs, Mg=Mg, N=N, tau=tau, A=p["A"], I=p["I"], R=p["D"] / 2, e1=e1, um=um,
                        y=0.5 * (fr.X[i][1] + fr.X[j][1])))
    return out

VIEWS = {"left side (struck/near side y>0)": (np.array([0, 1.0, 0]), 0, 2, lambda y: y >= -1e-9),
         "right side (y<0)": (np.array([0, -1.0, 0]), 0, 2, lambda y: y <= 1e-9),
         "top (x-y)": (np.array([0, 0, 1.0]), 0, 1, lambda y: True)}

def grids(fd, view):
    nv, a, b, keep = VIEWS[view]
    G = []
    for d in fd:
        if not keep(d["y"]): continue
        e1 = d["e1"]; e1p = e1 - (e1 @ nv) * nv
        if np.linalg.norm(e1p) < 0.2 * np.linalg.norm(e1):
            e1p = np.array([1.0, 0, 0]) - nv * nv[0]
        e1p /= np.linalg.norm(e1p)
        dd = np.cross(nv, e1p); dd /= np.linalg.norm(dd)
        dd = dd - (dd @ e1) * e1; dd /= max(np.linalg.norm(dd), 1e-9)
        mm = nv - (nv @ e1) * e1
        mm = mm / np.linalg.norm(mm) if np.linalg.norm(mm) > 1e-6 else np.cross(e1, dd)
        th = np.linspace(np.pi, 0, NE)
        r_th = np.cos(th)[:, None] * dd[None, :] + np.sin(th)[:, None] * mm[None, :]
        eta = np.cos(th) * d["R"]
        Xg = d["Xs"][:, None, :] + eta[None, :, None] * (dd - (dd @ nv) * nv)[None, None, :] / max(np.linalg.norm(dd - (dd @ nv) * nv), 1e-9)
        bend = np.einsum("sk,ek->se", d["Mg"], np.cross(r_th, e1)) * d["R"] / d["I"]
        sig = d["N"] / d["A"] + bend
        vm = np.sqrt(sig ** 2 + 3 * d["tau"] ** 2) / 1e6
        depth = d["Xs"].mean(0) @ nv
        G.append(dict(A=Xg[..., a], B=Xg[..., b], vm=vm, um=np.repeat(d["um"][:, None] * 1e3, NE, 1), z=depth))
    G.sort(key=lambda g: g["z"])
    return G

def plot_case(key, title, U, fac=1.0, note=""):
    fd = field_data(U * fac)
    vmax = max(np.max(g["vm"]) for v in VIEWS for g in grids(fd, v))
    umax = max(np.max(g["um"]) for g in grids(fd, "top (x-y)"))
    top_v = min(vmax, SY / 1e6)
    rows = [("von Mises stress [MPa]", "vm", np.linspace(0, top_v, 13), cm.turbo, lambda x: np.minimum(x, top_v)),
            ("displacement magnitude [mm]", "um", np.linspace(0, umax * 1.0001, 13), cm.viridis, lambda x: x),
            ("factor of safety vs yield", "fos", np.array([1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 25, 50]), cm.RdYlGn,
             None)]
    fig = plt.figure(figsize=(16, 11.5))
    Gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 0.62, 0.035], wspace=0.08, hspace=0.22)
    for r, (lab, fld, lev, cmap, tr) in enumerate(rows):
        norm = colors.BoundaryNorm(lev, cmap.N) if fld == "fos" else colors.Normalize(lev[0], lev[-1])
        for c_, view in enumerate(VIEWS):
            ax = fig.add_subplot(Gs[r, c_])
            GG = grids(fd, view); xs, ys_, vs, tris = [], [], [], []; off = 0
            for g in GG:
                if fld == "fos":
                    V = np.clip(SY / 1e6 / np.maximum(g["vm"], 1e-6), lev[0], lev[-1] * 0.999)
                else:
                    V = np.clip(tr(g[fld]), lev[0], lev[-1] * 0.9999)
                ns, ne = V.shape
                xs.append(g["A"].ravel()); ys_.append(g["B"].ravel()); vs.append(V.ravel())
                for a_ in range(ns - 1):
                    for b_ in range(ne - 1):
                        k0 = off + a_ * ne + b_
                        tris += [[k0, k0 + ne, k0 + 1], [k0 + 1, k0 + ne, k0 + ne + 1]]
                off += ns * ne
            T = mtri.Triangulation(np.concatenate(xs), np.concatenate(ys_), np.array(tris))
            Vall = np.concatenate(vs)
            ax.tricontourf(T, Vall, levels=lev, cmap=cmap, norm=norm)
            ax.tricontour(T, Vall, levels=lev, colors="k", linewidths=0.3)
            ax.set_aspect("equal"); ax.set_axis_off()
            ax.set_xlim(-0.2, 1.22); ax.set_ylim((0.28, 0.92) if VIEWS[view][2] == 2 else (-0.21, 0.21))
            if r == 0: ax.set_title(view, fontsize=10)
        cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(Gs[r, 3]), ticks=lev[::2] if fld != "fos" else lev)
        cb.set_label(lab, fontsize=9); cb.ax.tick_params(labelsize=8)
    fos_min = SY / 1e6 / vmax
    fig.suptitle(f"{title}\nsurface von Mises max {vmax:.1f} MPa · min FoS {fos_min:.2f} · max |u| {umax:.3f} mm"
                 + (f"\n{note}" if note else ""), fontsize=12)
    fig.savefig(os.path.join(FIG, f"field_{key}.png"), dpi=105, bbox_inches="tight"); plt.close(fig)
    print(key, round(vmax, 1), round(fos_min, 2), round(umax, 3))
    return dict(title=title, max_vm=float(vmax), min_fos=float(fos_min), max_u_mm=float(umax), note=note)

if __name__ == "__main__":
    gs, gf = hc["braking_cases_g"]["solo"], hc["braking_cases_g"]["2up+luggage"]
    ky = R["max_load"]["k_yield_static"]
    S = {}
    def U_of(pl, ext, grav=True): return bike.run(fr, pl, ext, gravity=grav)["U"]
    S["static_solo"] = plot_case("static_solo", "Static 1 g, solo rider", U_of(SOLO, bike.braking_ext(fr, SOLO, 0)[0]))
    S["static_2up"] = plot_case("static_2up", "Static 1 g, rider + pillion + luggage", U_of(FULL, bike.braking_ext(fr, FULL, 0)[0]))
    S["brake_solo"] = plot_case("brake_solo", f"Hard braking, solo, {gs:.2f} g", U_of(SOLO, bike.braking_ext(fr, SOLO, gs)[0]))
    S["brake_2up"] = plot_case("brake_2up", f"Hard braking, 2-up + luggage, {gf:.2f} g", U_of(FULL, bike.braking_ext(fr, FULL, gf)[0]))
    S["maxload"] = plot_case("maxload", f"Static at the first-yield payload ({ky*175:.0f} kg)",
                             U_of(scale(FULL, ky), bike.braking_ext(fr, scale(FULL, ky), 0)[0]))
    Uf = U_of(SOLO, bike.crash_ext(fr, SOLO, 1.0)[0], grav=False)
    vm1 = max(np.max(g["vm"]) for v in VIEWS for g in grids(field_data(Uf), v))
    gy = SY / 1e6 / vm1
    S["crash_front"] = plot_case("crash_front", f"Frontal crash load at first yield ({gy:.2f} g barrier deceleration)", Uf, gy,
                                 "linear elastic, scaled so the hottest surface point just reaches yield; above this the head region crushes")
    Us = si.unit["U"]
    vm1s = max(np.max(g["vm"]) for v in VIEWS for g in grids(field_data(Us), v))
    Fys = SY / 1e6 / vm1s
    S["crash_side"] = plot_case("crash_side", f"Side impact load at first yield ({Fys/1e3:.1f} kN on the left lower frame / peg hanger)",
                                Us, Fys, "struck nodes FP_L, D2_L, D1_L, P_L, PT_L; full 3D inertia relief; linear elastic")
    S["frontal_first_yield_g"] = float(gy); S["side_first_yield_kN"] = float(Fys / 1e3)
    json.dump(S, open(os.path.join(ROOT, "results", "field_summary.json"), "w"), indent=1)
