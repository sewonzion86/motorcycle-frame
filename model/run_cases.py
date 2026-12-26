import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib import cm, colors
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
SY = fm.MAT["Sy"]
SOLO = [fm.RIDER]; FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]
hc = json.load(open(os.path.join(HERE, "..", "handcalc", "handcalc_results.json")))

fr = bike.build(4)
groups = np.array([fr.members[o][3] for o in fr.owner])
R = {"frame_mass_kg": fr.frame_mass, "n_nodes": fr.n, "n_elems": len(fr.el)}

def scale(pl, k):
    return [(n, m * k, p, c, a) for (n, m, p, c, a) in pl]

def summary(o):
    U = o["U"].reshape(-1, 6)
    ht, hb = fr.idx["HT"], fr.idx["HB"]
    ax = fr.X[ht] - fr.X[hb]; d = (U[ht, :3] - U[hb, :3])
    dr = np.degrees(np.cross(ax, d)[1] / (ax @ ax))
    s = dict(max_vm_MPa=o["vm"].max() / 1e6,
             FoS_min=SY / o["vm"].max(),
             max_disp_mm=np.linalg.norm(U[:, :3], axis=1).max() * 1e3,
             head_top_dx_mm=U[ht, 0] * 1e3,
             head_angle_change_deg=dr,
             shock_N=o["shock_force"], fork_axial_N=-o["fork_axial"],
             bearing_top_N=np.linalg.norm(o["bearing_top"]),
             bearing_bot_N=np.linalg.norm(o["bearing_bot"]),
             pivot_N=np.linalg.norm(o["pivot_on_swingarm"]),
             resid_force_N=o["resid_force"], resid_moment_Nm=o["resid_moment"],
             support_reaction_N=o["reaction_max"])
    for gname in ("main", "subframe", "bracket", "head"):
        mvm = o["vm"][groups == gname].max()
        s[f"vm_{gname}_MPa"] = mvm / 1e6; s[f"FoS_{gname}"] = SY / mvm
    e = int(np.argmax(o["vm"])); a, b, sec, gname = fr.members[fr.owner[e]]
    s["critical_member"] = f"{a}-{b} ({sec}, {gname})"
    return s

def plot_frame(o, title, fname, vmax=None, defscale=None):
    U = o["U"].reshape(-1, 6)[:, :3]
    if defscale is None:
        defscale = 0.05 / max(np.abs(U).max(), 1e-12)
    Xd = fr.X + defscale * U
    vm = o["vm"] / 1e6
    vmax = vmax or vm.max()
    norm = colors.Normalize(0, vmax); cmap = cm.turbo
    fig = plt.figure(figsize=(12, 5))
    for k, (el, az) in enumerate([(0, -90), (25, -60)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        segs0 = [(fr.X[i], fr.X[j]) for i, j, _ in fr.el]
        segs = [(Xd[i], Xd[j]) for i, j, _ in fr.el]
        ax.add_collection(Line3DCollection(segs0, colors="0.8", lw=0.8))
        ax.add_collection(Line3DCollection(segs, colors=cmap(norm(vm)), lw=2.5))
        ax.set_xlim(-0.2, 1.3); ax.set_ylim(-0.4, 0.4); ax.set_zlim(0.1, 1.0)
        ax.set_box_aspect((1.5, 0.8, 0.9)); ax.view_init(el, az)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y"); ax.set_zlabel("z [m]")
        if el == 0:
            ax.set_yticks([])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=fig.axes, shrink=0.7, label="von Mises [MPa]")
    fig.suptitle(f"{title}\n(deformation x{defscale:.0f}, grey = undeformed; "
                 f"max {vm.max():.0f} MPa, FoS {SY/1e6/vm.max():.2f} vs yield {SY/1e6:.0f} MPa)")
    fig.savefig(os.path.join(FIG, fname), dpi=140, bbox_inches="tight"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (i1, i2, lab) in zip(axs, [(0, 2, "side view (x-z)"), (0, 1, "top view (x-y)")]):
    for (a, b, s, g) in fr.members:
        pa, pb = fr.X[fr.idx[a]], fr.X[fr.idx[b]]
        ax.plot([pa[i1], pb[i1]], [pa[i2], pb[i2]],
                color={"main": "C0", "subframe": "C2", "bracket": "C1", "head": "k"}[g],
                lw=1.5 + 10 * fm.SECTIONS[s][0])
    for n in fr.names:
        if n.endswith("_R"):
            continue
        p = fr.X[fr.idx[n]]; ax.text(p[i1], p[i2], n.replace("_L", ""), fontsize=7)
    if i2 == 2:
        for c, lbl in [(fm.FRONT_AXLE, "front axle"), (fm.REAR_AXLE, "rear axle")]:
            ax.add_patch(plt.Circle((c[0], c[2]), fm.R_WHEEL, fill=False, color="0.6"))
        ax.plot(*np.c_[fm.STEER_GROUND, fm.H_TOP + 0.1 * fm.STEER_DIR][[0, 2]], "k:", lw=.8)
        ax.plot(*np.c_[fm.SHOCK_LOWER, fm.CENTRE["S"]][[0, 2]], "m-", lw=4, label="shock")
        ax.plot(*np.c_[fm.PIVOT, fm.REAR_AXLE][[0, 2]], color="0.5", lw=3, label="swingarm")
        ax.plot(*np.c_[fm.FRONT_AXLE, fm.H_BOT][[0, 2]], color="0.3", lw=3, label="fork")
        ax.legend(fontsize=7, loc="lower right")
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.set_title(lab)
fig.suptitle(f"Representative trellis frame (own layout from public specs): wheelbase "
             f"{fm.WHEELBASE*1e3:.0f} mm, rake {fm.RAKE_DEG:.0f}°, trail {fm.TRAIL*1e3:.0f} mm; "
             f"blue main frame, green bolted subframe, orange peg hangers")
fig.savefig(os.path.join(FIG, "geometry.png"), dpi=140, bbox_inches="tight"); plt.close(fig)

cases = {}
g_solo = hc["braking_cases_g"]["solo"]; g_full = hc["braking_cases_g"]["2up+luggage"]
for key, pl, d in [("static_solo", SOLO, 0.0), ("static_2up", FULL, 0.0),
                   ("brake_solo", SOLO, g_solo), ("brake_2up", FULL, g_full)]:
    ext, h = bike.braking_ext(fr, pl, d)
    o = bike.run(fr, pl, ext)
    s = summary(o); s.update(decel_g=d, Nf_N=h["Nf"], Nr_N=h["Nr"], brake_N=h["Fx"])
    cases[key] = s
    print(f"{key:12s} d={d:.2f}g maxvm={s['max_vm_MPa']:6.1f} MPa FoS={s['FoS_min']:5.2f} "
          f"disp={s['max_disp_mm']:.2f} mm dHead={s['head_angle_change_deg']:+.3f}° "
          f"shock={s['shock_N']:.0f} fork={s['fork_axial_N']:.0f} crit={s['critical_member']} "
          f"| resid {s['resid_force_N']:.1e} N reac {s['support_reaction_N']:.1e} N")
    if key.startswith("brake"):
        plot_frame(o, f"Hard braking, {key.split('_')[1]} at {d:.2f} g (front brake)",
                   f"fea_{key}.png")
R["cases"] = cases

cmp_rows = []
for key, tag in [("static_solo", "solo @ 0.00 g"), ("brake_solo", f"solo @ {g_solo:.2f} g"),
                 ("static_2up", "2up+luggage @ 0.00 g"),
                 ("brake_2up", f"2up+luggage @ {g_full:.2f} g")]:
    h = hc["fork_shock"][tag]; f = cases[key]
    cmp_rows.append(dict(case=key, Nf_hand=h["Nf"], Nf_fe=f["Nf_N"],
                         fork_axial_hand=h["fork_axial"], fork_axial_fe=f["fork_axial_N"],
                         shock_hand=h["shock"], shock_fe=f["shock_N"],
                         brg_bot_hand=abs(h["bearing_bot"]), brg_bot_fe=f["bearing_bot_N"],
                         brg_top_hand=abs(h["bearing_top"]), brg_top_fe=f["bearing_top_N"]))
R["hand_vs_fe"] = cmp_rows

conv = []
for ns in (1, 2, 4, 8):
    f2 = bike.build(ns)
    ext, _ = bike.braking_ext(f2, FULL, g_full)
    o = bike.run(f2, FULL, ext)
    conv.append(dict(nsub=ns, dof=f2.ndof, max_vm_MPa=o["vm"].max() / 1e6,
                     max_disp_mm=np.abs(o["U"].reshape(-1, 6)[:, :3]).max() * 1e3))
R["mesh_convergence"] = conv
print("convergence", [(c["nsub"], round(c["max_vm_MPa"], 2), round(c["max_disp_mm"], 4)) for c in conv])

def static_run(k, gfac=1.0, buckle=False):
    pl = scale(FULL, k)
    ext, _ = bike.braking_ext(fr, pl, 0.0)
    o = bike.run(fr, pl, ext, buckle=buckle)
    if gfac != 1.0:
        o["U"] = o["U"] * gfac; o["vm"] = o["vm"] * gfac
        if buckle:
            o["lam"] = o["lam"] / gfac
    return o

def bisect(fun, lo, hi, tol=1e-3):
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fun(mid) > 0: hi = mid
        else: lo = mid
        if hi - lo < tol: break
    return 0.5 * (lo + hi)

ks = np.linspace(0, 22, 45)
mx = [static_run(k)["vm"].max() / 1e6 for k in ks]
mx_main = [static_run(k)["vm"][groups == "main"].max() / 1e6 for k in ks]
mx_sub = [static_run(k)["vm"][groups == "subframe"].max() / 1e6 for k in ks]
PAY = sum(p[1] for p in FULL)
ky1 = bisect(lambda k: static_run(k)["vm"].max() - SY, 0.5, 40)
ky2 = bisect(lambda k: static_run(k, 2.0)["vm"].max() - SY, 0.01, 40)
o1 = static_run(1.0, buckle=True)
kb = bisect(lambda k: 1.0 - static_run(k, buckle=True)["lam"][0], 0.5, 200, tol=0.05)
oy = static_run(ky1)
FAT = 71e6
kf = bisect(lambda k: 2.0 * static_run(k)["vm"].max() - FAT, 0.0, 40)
mx_static_f = dict(FAT_MPa=FAT / 1e6, k_fatigue=kf, payload_fatigue_kg=kf * PAY,
                   fatigue_ratio_nominal=2.0 * o1["vm"].max() / FAT)
print(f"fatigue: 2x static range hits FAT71 at k={kf:.2f} ({kf*PAY:.0f} kg payload); "
      f"nominal range/FAT = {mx_static_f['fatigue_ratio_nominal']:.2f}")
mx_static = dict(**mx_static_f,payload_nominal_kg=PAY, k_yield_static=ky1, payload_yield_static_kg=ky1 * PAY,
                 k_yield_2g=ky2, payload_yield_2g_kg=ky2 * PAY,
                 buckling_factor_at_nominal=float(o1["lam"][0]),
                 k_buckle_static=kb, payload_buckle_static_kg=kb * PAY,
                 critical_at_yield=summary(oy)["critical_member"],
                 nominal=summary(o1), at_yield=summary(oy))
R["max_load"] = mx_static
print(f"max load: yield at k={ky1:.2f} ({ky1*PAY:.0f} kg payload) static, "
      f"{ky2*PAY:.0f} kg with 2 g bump; buckling factor at nominal {o1['lam'][0]:.1f}, "
      f"buckles at {kb*PAY:.0f} kg; crit {mx_static['critical_at_yield']}")
fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.plot(ks * PAY, mx, "k-", label="whole frame (max)")
ax.plot(ks * PAY, mx_main, "C0--", label="main frame")
ax.plot(ks * PAY, mx_sub, "C2--", label="bolted subframe")
ax.axhline(SY / 1e6, color="r", lw=1); ax.text(10, SY / 1e6 + 8, "yield 355 MPa", color="r")
ax.axvline(PAY, color="0.5", ls=":"); ax.text(PAY + 10, 20, "nominal\n175 kg", fontsize=8)
ax.axhline(FAT / 2e6, color="C1", lw=1)
ax.text(600, FAT / 2e6 + 8, "fatigue: 2 g cycles at weld FAT 71 -> 35.5 MPa static", color="C1", fontsize=8)
ax.axvline(kf * PAY, color="C1", ls=":")
ax.axvline(ky1 * PAY, color="r", ls=":"); ax.text(ky1 * PAY + 10, 60, f"first yield\n{ky1*PAY:.0f} kg", color="r", fontsize=8)
ax.set_xlabel("payload: rider + pillion + luggage, scaled together [kg]")
ax.set_ylabel("max von Mises [MPa], static 1 g")
ax.set_title("Max static load sweep"); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fea_maxload_sweep.png"), dpi=150); plt.close(fig)
plot_frame(o1, "Static 1 g, rider + pillion + luggage (175 kg payload)", "fea_static_2up.png")
plot_frame(oy, f"Static 1 g at first-yield payload ({ky1*PAY:.0f} kg)", "fea_maxload_yield.png")
phi = o1["modes"][0].reshape(-1, 6)[:, :3]; phi /= np.abs(phi).max()
fig = plt.figure(figsize=(7, 5)); ax = fig.add_subplot(projection="3d")
ax.add_collection(Line3DCollection([(fr.X[i], fr.X[j]) for i, j, _ in fr.el], colors="0.8"))
Xd = fr.X + 0.08 * phi
ax.add_collection(Line3DCollection([(Xd[i], Xd[j]) for i, j, _ in fr.el], colors="C3", lw=2))
ax.set_xlim(-0.2, 1.3); ax.set_ylim(-0.4, 0.4); ax.set_zlim(0.1, 1.0); ax.set_box_aspect((1.5, .8, .9))
ax.view_init(25, -60)
ax.set_title(f"1st buckling mode, static 2-up: load factor {o1['lam'][0]:.1f}")
fig.savefig(os.path.join(FIG, "fea_buckling_mode.png"), dpi=140, bbox_inches="tight"); plt.close(fig)

ext, h = bike.crash_ext(fr, SOLO, 1.0)
oc = bike.run(fr, SOLO, ext, gravity=False)
sc = summary(oc)
g_yield = SY / oc["vm"].max()
e = int(np.argmax(oc["vm"])); st = oc["stress"][e]; p = fr.props[fr.el[e][2]]
sig_b = st["M"] / p["S"]; sig_a = abs(st["N"]) / p["A"]
shape = p["Zp"] / p["S"]
f = lambda lam: lam * st["M"] / (p["Zp"] * SY) + (lam * abs(st["N"]) / (p["A"] * SY))**2 - 1
lo, hi = 0.0, 1e4
for _ in range(200):
    mid = 0.5 * (lo + hi); lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
g_hinge = mid
F_hinge = g_hinge * h["M"] * 9.81
pulses = hc["crash_pulses"]
crush_avail = 0.10
E_frame = F_hinge * crush_avail
crash = dict(M_kg=h["M"], unit_1g=sc, g_first_yield=g_yield, g_first_hinge=g_hinge,
             F_hinge_kN=F_hinge / 1e3, shape_factor=shape, bending_fraction=sig_b / (sig_a + sig_b),
             crush_avail_m=crush_avail, E_frame_kJ=E_frame / 1e3,
             pulses=[dict(**pp, FoS_quasistatic=g_yield / pp["a_peak_g"],
                          frame_share_of_KE=min(1.0, E_frame / 1e3 / pp["KE_kJ"])) for pp in pulses])
R["crash"] = crash
print(f"crash: first yield at {g_yield:.2f} g, first plastic hinge at {g_hinge:.2f} g "
      f"({F_hinge/1e3:.1f} kN), crit {sc['critical_member']}, frame energy over "
      f"{crush_avail*100:.0f} cm = {E_frame/1e3:.2f} kJ")
gp = min(pp["a_peak_g"] for pp in pulses)
oc_plot = dict(oc); oc_plot["vm"] = oc["vm"] * gp; oc_plot["U"] = oc["U"] * gp
plot_frame(oc_plot, f"Quasi-static frontal crash, {gp:.0f} g peak (30 km/h, 40 cm crush): "
           f"LINEAR result, colours above 355 MPa = yielded", "fea_crash.png", vmax=SY / 1e6)
fig, ax = plt.subplots(figsize=(7.2, 4))
lab = [f"{pp['v_kmh']} km/h\n{pp['s']*100:.0f} cm" for pp in pulses]
xx = np.arange(len(pulses))
ax.bar(xx - 0.2, [pp["KE_kJ"] for pp in pulses], 0.4, label="kinetic energy (bike+rider)")
ax.bar(xx + 0.2, [E_frame / 1e3] * len(pulses), 0.4, label=f"frame plastic capacity\n(F_hinge x {crush_avail*100:.0f} cm)")
ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylabel("energy [kJ]")
ax.set_title("Crash energy budget: the frame cannot absorb it alone")
ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "crash_energy.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4))
labels = ["static solo", "static 2-up", f"brake solo\n{g_solo:.2f} g", f"brake 2-up\n{g_full:.2f} g"]
keys = ["static_solo", "static_2up", "brake_solo", "brake_2up"]
w = 0.27
for k_, (gname, c) in enumerate([("main", "C0"), ("subframe", "C2"), ("bracket", "C1")]):
    ax.bar(np.arange(4) + (k_ - 1) * w, [cases[k][f"FoS_{gname}"] for k in keys], w, color=c, label=gname)
ax.axhline(1, color="r"); ax.axhline(2, color="r", ls=":", lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_ylabel("FoS vs yield (min in group)")
ax.set_yscale("log"); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
ax.set_title("Safety factor against yield")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fos_summary.png"), dpi=150); plt.close(fig)

json.dump(R, open(os.path.join(RES, "results.json"), "w"), indent=1, default=float)
print("done -> results/results.json, figures/")
