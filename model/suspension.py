import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
P_ATM = 101325.0

FORK = dict(k=16.0e3,
            preload=300.0,
            A_air=2 * np.pi / 4 * 0.036**2,
            L_air=0.20,
            travel=fm.FORK_TRAVEL)
SHOCK = dict(k=80.0e3,
             preload=900.0,
             lever=None,
             travel_wheel=fm.REAR_TRAVEL)
SOLO = [fm.RIDER]; FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]

fr = bike.build(1)
A_, S_ = fm.SHOCK_LOWER, np.array(fm.CENTRE["S"])
e = (S_ - A_) / np.linalg.norm(S_ - A_)
SHOCK["lever"] = (fm.PIVOT[0] - fm.REAR_AXLE[0]) / abs(np.cross(fm.PIVOT - A_, e)[1])
SHOCK["stroke"] = SHOCK["travel_wheel"] / SHOCK["lever"]

def fork_force(x, n=1.4):
    air = FORK["A_air"] * P_ATM * ((FORK["L_air"] / (FORK["L_air"] - x))**n - 1)
    return FORK["preload"] + FORK["k"] * x + air

def fork_travel(F, n=1.4):
    if F <= FORK["preload"]:
        return 0.0
    lo, hi = 0.0, FORK["travel"]
    if fork_force(hi, n) < F:
        return np.inf
    for _ in range(60):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if fork_force(mid, n) < F else (lo, mid)
    return 0.5 * (lo + hi)

def shock_force_at(x_shock):
    return SHOCK["preload"] + SHOCK["k"] * x_shock

def rear_travel(Fs, preload=None):
    p = SHOCK["preload"] if preload is None else preload
    if Fs <= p:
        return 0.0
    xs = (Fs - p) / SHOCK["k"]
    return xs * SHOCK["lever"] if xs <= SHOCK["stroke"] else np.inf

def forces(payload, decel=0.0, gfac=1.0):
    ext, h = bike.braking_ext(fr, payload, decel)
    o = bike.analyse(fr, payload, ext)
    return -o["fork_axial"] * gfac, o["shock_force"] * gfac, h

R = dict(fork=dict(FORK), shock=dict(SHOCK))
rows = []
for name, pl in [("bike only", []), ("solo rider", SOLO), ("rider+pillion", [fm.RIDER, fm.PILLION]),
                 ("2-up + luggage", FULL)]:
    Ff, Fs, h = forces(pl)
    xf = fork_travel(Ff, n=1.0); xr = rear_travel(Fs)
    rows.append(dict(config=name, fork_N=Ff, shock_N=Fs, front_sag_mm=xf * 1e3,
                     front_sag_pct=xf / FORK["travel"] * 100, rear_sag_mm=xr * 1e3,
                     rear_sag_pct=xr / SHOCK["travel_wheel"] * 100))
R["sag"] = rows
for r in rows:
    print(f"{r['config']:16s} fork {r['fork_N']:5.0f} N -> sag {r['front_sag_mm']:5.1f} mm "
          f"({r['front_sag_pct']:4.1f}%) | shock {r['shock_N']:5.0f} N -> sag {r['rear_sag_mm']:5.1f} mm "
          f"({r['rear_sag_pct']:4.1f}%)")
Fs2 = rows[-1]["shock_N"]
p_need = Fs2 - 0.33 * SHOCK["travel_wheel"] / SHOCK["lever"] * SHOCK["k"]
R["preload_for_2up_33pct"] = p_need
print(f"rear preload for 33% sag 2-up: {p_need:.0f} N (vs {SHOCK['preload']:.0f} N set) "
      f"= +{(p_need-SHOCK['preload'])/SHOCK['k']*1e3:.1f} mm spring preload")

F_fork_bot = fork_force(FORK["travel"]); F_sh_bot = shock_force_at(SHOCK["stroke"])
bo = dict(fork_force_at_full_travel_N=F_fork_bot, shock_force_at_full_stroke_N=F_sh_bot)
for name, pl in [("solo", SOLO), ("2up", FULL)]:
    Ff, Fs, h = forces(pl)
    bo[f"{name}_vertical_g_front"] = F_fork_bot / Ff
    bo[f"{name}_vertical_g_rear"] = F_sh_bot / Fs
    Ff1, _, _ = forces(pl, 1.0)
    d_bot = (F_fork_bot - Ff) / (Ff1 - Ff)
    ext, hh = bike.braking_ext(fr, pl, 0.0)
    stoppie = (fm.WHEELBASE - hh["cg"][0]) / hh["cg"][2]
    bo[f"{name}_decel_bottom_g"] = d_bot; bo[f"{name}_stoppie_g"] = stoppie
    print(f"{name}: fork bottoms at {d_bot:.2f} g braking (stoppie {stoppie:.2f} g); "
          f"bump to bottom: front {F_fork_bot/Ff:.2f} g, rear {F_sh_bot/Fs:.2f} g")
R["bottom_out"] = bo

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
x = np.linspace(0, FORK["travel"], 200)
axs[0].plot(x * 1e3, [fork_force(v) / 1e3 for v in x], "k", label="spring + air (n=1.4)")
axs[0].plot(x * 1e3, (FORK["preload"] + FORK["k"] * x) / 1e3, "k--", lw=.8, label="steel spring only")
for name, pl, d, c in [("static solo", SOLO, 0, "C0"), ("static 2-up", FULL, 0, "C2"),
                       ("brake solo 1.0 g", SOLO, 1.0, "C1"), ("brake 2-up 1.0 g", FULL, 1.0, "C3")]:
    Ff = forces(pl, d)[0]; xx = fork_travel(Ff, 1.0 if d == 0 else 1.4)
    axs[0].axhline(Ff / 1e3, color=c, lw=.8); axs[0].plot(min(xx, FORK['travel']) * 1e3, Ff / 1e3, "o", color=c, label=f"{name}: {Ff:.0f} N, {xx*1e3:.0f} mm")
axs[0].set_xlabel("fork travel [mm]"); axs[0].set_ylabel("fork force, both legs [kN]")
axs[0].set_title("Front fork: force vs travel"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)
xw = np.linspace(0, SHOCK["travel_wheel"], 100)
axs[1].plot(xw * 1e3, shock_force_at(xw / SHOCK["lever"]) / 1e3, "k", label=f"shock spring (lever {SHOCK['lever']:.2f})")
for name, pl, c in [("bike only", [], "0.5"), ("solo", SOLO, "C0"), ("2-up + luggage", FULL, "C2")]:
    Fs = forces(pl)[1]; xr = rear_travel(Fs)
    axs[1].plot(xr * 1e3, Fs / 1e3, "o", color=c, label=f"{name}: {Fs:.0f} N, sag {xr*1e3:.0f} mm")
axs[1].set_xlabel("rear wheel travel [mm]"); axs[1].set_ylabel("shock force [kN]")
axs[1].set_title("Rear shock: force vs wheel travel"); axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "susp_curves.png"), dpi=150); plt.close(fig)

PAY = sum(p[1] for p in FULL)
pay = np.linspace(0, 1.6, 33)
dec = np.linspace(0, 1.2, 25)
Ffg = np.zeros((len(pay), len(dec))); Fsg = np.zeros_like(Ffg); stop = np.zeros(len(pay))
for i, k in enumerate(pay):
    pl = [(n, m * k, p, c, a) for (n, m, p, c, a) in FULL]
    f0, s0, h0 = forces(pl, 0.0); f1, s1, _ = forces(pl, 1.0)
    Ffg[i] = f0 + dec * (f1 - f0); Fsg[i] = s0 + dec * (s1 - s0)
    stop[i] = (fm.WHEELBASE - h0["cg"][0]) / h0["cg"][2]
trav = np.vectorize(lambda F: fork_travel(F, 1.4))(Ffg)
used = np.where(np.isinf(trav), 101.0, trav / FORK["travel"] * 100)
fig, ax = plt.subplots(figsize=(7.5, 5))
cs = ax.contourf(dec, pay * PAY, used, levels=np.arange(0, 102, 5), cmap="viridis", extend="max")
ax.contour(dec, pay * PAY, used, levels=[100], colors="r", linewidths=2)
ax.plot(stop, pay * PAY, "w--", lw=2, label="rear-wheel lift (stoppie) limit")
ax.text(0.05, 20, "red line = fork bottoms out", color="r", fontsize=9)
fig.colorbar(cs, label="front fork travel used [%]")
ax.set_xlabel("braking deceleration [g]"); ax.set_ylabel("payload (rider+pillion+luggage) [kg]")
ax.set_xlim(0, 1.2); ax.legend(loc="upper left", fontsize=8)
ax.set_title("Front travel used under steady braking (quasi-static, no damping)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "contour_fork_travel.png"), dpi=150); plt.close(fig)

pre = np.linspace(0, 3000, 31)
Fs0 = np.array([forces([(n, m * k, p, c, a) for (n, m, p, c, a) in FULL])[1] for k in pay])
ru = np.zeros((len(pay), len(pre)))
for i, Fs in enumerate(Fs0):
    for j, p in enumerate(pre):
        t = rear_travel(Fs, p); ru[i, j] = 101 if np.isinf(t) else t / SHOCK["travel_wheel"] * 100
fig, ax = plt.subplots(figsize=(7.5, 5))
cs = ax.contourf(pre, pay * PAY, ru, levels=np.arange(0, 102, 5), cmap="viridis", extend="max")
cl = ax.contour(pre, pay * PAY, ru, levels=[25, 33, 100], colors=["w", "w", "r"], linewidths=[1, 2, 2])
ax.clabel(cl, fmt={25: "25 %", 33: "33 % sag", 100: "bottomed"}, fontsize=8)
ax.axvline(SHOCK["preload"], color="k", ls=":"); ax.text(SHOCK["preload"] + 30, 10, "assumed preload", fontsize=8)
fig.colorbar(cs, label="rear static sag [% of 150 mm]")
ax.set_xlabel("shock spring preload [N]"); ax.set_ylabel("payload [kg]")
ax.set_title("Rear static sag vs payload and preload")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "contour_rear_sag.png"), dpi=150); plt.close(fig)

fr4 = bike.build(4); SY = fm.MAT["Sy"]
pay_c = np.linspace(0, 1.6, 9); dec_c = np.linspace(0, 1.1, 12)
vm = np.zeros((len(pay_c), len(dec_c)))
for i, k in enumerate(pay_c):
    pl = [(n, m * k, p, c, a) for (n, m, p, c, a) in FULL]
    U = []
    for d in (0.0, 1.0):
        ext, _ = bike.braking_ext(fr4, pl, d); U.append(bike.run(fr4, pl, ext)["U"])
    for j, d in enumerate(dec_c):
        vm[i, j] = np.max([s["vm"] for s in fr4.stresses(U[0] + d * (U[1] - U[0]))]) / 1e6
fig, ax = plt.subplots(figsize=(7.5, 5))
cs = ax.contourf(dec_c, pay_c * PAY, vm, levels=20, cmap="turbo")
cl = ax.contour(dec_c, pay_c * PAY, SY / 1e6 / vm, levels=[3, 4, 5, 8], colors="k", linewidths=1)
ax.clabel(cl, fmt="FoS %.0f", fontsize=8)
ax.plot(stop, pay * PAY, "w--", lw=2, label="stoppie limit")
fig.colorbar(cs, label="max frame von Mises [MPa]")
ax.set_xlim(0, 1.1); ax.set_xlabel("braking deceleration [g]"); ax.set_ylabel("payload [kg]")
ax.set_title("Frame peak stress map (FEA) - braking x payload"); ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "contour_frame_stress.png"), dpi=150); plt.close(fig)
R["stress_map_max_MPa"] = float(vm.max())

fx = np.r_[[6 * fr4.idx["P_L"] + k for k in range(6)], [6 * fr4.idx["P_R"] + k for k in range(6)]]
ht, hb = fr4.idx["HT"], fr4.idx["HB"]
F = np.zeros(fr4.ndof); F[6 * ht + 3] = 500; F[6 * hb + 3] = 500
U, _ = fr4.solve(F, fx); th = np.degrees(0.5 * (U[6 * ht + 3] + U[6 * hb + 3]))
k_tors = 1.0 / th
F = np.zeros(fr4.ndof); F[6 * ht + 1] = 500; F[6 * hb + 1] = 500
U, _ = fr4.solve(F, fx); k_lat = 1000 / (0.5 * (U[6 * ht + 1] + U[6 * hb + 1])) / 1e3
F = np.zeros(fr4.ndof); F[6 * ht + 0] = -500; F[6 * hb + 0] = -500
U, _ = fr4.solve(F, fx); k_lon = 1000 / abs(0.5 * (U[6 * ht] + U[6 * hb])) / 1e3
R["stiffness"] = dict(torsional_kNm_per_deg=k_tors, lateral_N_per_mm=k_lat,
                      longitudinal_N_per_mm=k_lon)
print(f"stiffness (pivot clamped): torsion {k_tors:.2f} kNm/deg, lateral {k_lat:.0f} N/mm, "
      f"longitudinal {k_lon:.0f} N/mm")
json.dump(R, open(os.path.join(RES, "suspension.json"), "w"), indent=1, default=float)
print("done")
