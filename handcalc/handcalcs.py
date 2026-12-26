import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import frame_model as fm

g = 9.81
FIG = os.path.join(HERE, "..", "figures"); os.makedirs(FIG, exist_ok=True)
FRAME_MASS, FRAME_CG = 17.69, np.array([0.591, 0, 0.597])

out = {}

def mass_table(payload):
    rows = [(n, m, np.array(p, float)) for n, m, p, c, a in fm.bike_masses(FRAME_MASS)]
    rows.append(("frame (tubes)", FRAME_MASS, FRAME_CG))
    rows += [(n, m, np.array(p, float)) for n, m, p, c, a in payload]
    M = sum(r[1] for r in rows)
    c = sum(r[1] * r[2] for r in rows) / M
    return M, c

L = fm.WHEELBASE
configs = {"solo": [fm.RIDER], "2up+luggage": [fm.RIDER, fm.PILLION, fm.LUGGAGE]}

print("1) Mass, CG and static axle loads")
for k, pl in configs.items():
    M, c = mass_table(pl)
    Nf = M * g * c[0] / L
    out[k] = dict(M=M, x_cg=c[0], h_cg=c[2], front_static=Nf / (M * g))
    print(f"  {k:12s} M={M:6.1f} kg  x_cg={c[0]*1e3:5.0f} mm from rear axle  "
          f"h_cg={c[2]*1e3:4.0f} mm  front {Nf/(M*g)*100:4.1f}%")

print("\n2) Braking weight transfer  N_f = W (b + a h)/L,  stoppie when N_r = 0 -> a = (L-b)/h, b = CG to rear axle")
dec = np.linspace(0, 1.2, 121)
fig, ax = plt.subplots(figsize=(6.4, 4))
for k, pl in configs.items():
    M, c = mass_table(pl); W = M * g; b, h = c[0], c[2]
    a_lim = (L - b) / h
    Nf = W * (b + dec * h) / L
    Nf = np.minimum(Nf, W)
    ax.plot(dec, Nf / W * 100, label=f"{k} (stoppie at {a_lim:.2f} g)")
    out[k]["stoppie_g"] = (L - b) / h
    print(f"  {k:12s} stoppie (rear lift) limit = (L-b)/h = {(L-b)/h:.2f} g")
ax.axhline(100, color="0.6", lw=0.8, ls="--")
ax.set_xlabel("deceleration [g]"); ax.set_ylabel("front wheel load [% of total weight]")
ax.set_title("Braking weight transfer (front brake)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "hc_weight_transfer.png"), dpi=150); plt.close(fig)

cases = {"solo": 1.0}
cases["2up+luggage"] = round(0.95 * out["2up+luggage"]["stoppie_g"], 2)

print("\n3) Fork and shock loads (front unsprung 22 kg, rear unsprung 19 kg neglected in"
      " the lever ratio but subtracted from the wheel loads)")
r = np.radians(fm.RAKE_DEG)
A, S, P = fm.SHOCK_LOWER, np.array(fm.CENTRE["S"]), fm.PIVOT
e = (S - A) / np.linalg.norm(S - A)
d_perp = abs(np.cross(P - A, e)[1])
arm_wheel = P[0] - fm.REAR_AXLE[0]
lever = arm_wheel / d_perp
print(f"  shock arm about pivot {d_perp*1e3:.0f} mm, wheel arm {arm_wheel*1e3:.0f} mm "
      f"-> lever ratio {lever:.2f} (=> shock stroke ~ {fm.REAR_TRAVEL/lever*1e3:.0f} mm)")
out["lever_ratio"] = lever
for k, pl in configs.items():
    M, c = mass_table(pl); W = M * g; b, h = c[0], c[2]
    for a_ in (0.0, cases[k]):
        Nf = W * (b + a_ * h) / L; Nr = W - Nf; Fx = a_ * W
        Nf_s = Nf - 22 * g
        axial = Nf_s * np.cos(r) + Fx * np.sin(r)
        normal = Fx * np.cos(r) - Nf_s * np.sin(r)
        u = fm.STEER_DIR; n = np.array([u[2], 0, -u[0]])
        Fv = np.array([-Fx, 0, Nf_s]); rr = np.array([fm.WHEELBASE, 0, 0]) - fm.H_BOT
        T = -np.cross(rr, Fv)[1] / fm.HEAD_LEN
        B = -(Fv @ n) - T; A_ = -(Fv @ u)
        Ftop, Fbot = abs(T), np.hypot(B, A_)
        shock = max(Nr - 19 * g, 0) * lever
        tag = f"{k} @ {a_:.2f} g"
        out.setdefault("fork_shock", {})[tag] = dict(Nf=Nf, Nr=Nr, Fx=Fx, fork_axial=axial,
                                                     fork_normal=normal, bearing_top=Ftop,
                                                     bearing_bot=Fbot, shock=shock)
        print(f"  {tag:22s} Nf={Nf:5.0f} N Nr={Nr:5.0f} N brake={Fx:5.0f} N | fork axial "
              f"{axial:5.0f} N, normal {normal:5.0f} N -> bearings top {Ftop:5.0f} / bottom "
              f"{Fbot:5.0f} N | shock {shock:5.0f} N")

print("\n4) Frontal crash into a rigid wall: half-sine pulse, s = crush distance")
print("   avg decel = v^2/(2s);  half-sine peak = (pi/2) avg;  duration T = 2s/v")
M_solo = out["solo"]["M"]
crash = []
for v_kmh in (30, 50):
    v = v_kmh / 3.6
    for s in (0.25, 0.40):
        a_avg = v**2 / (2 * s); T = 2 * s / v
        crash.append(dict(v_kmh=v_kmh, s=s, a_avg_g=a_avg / g, a_peak_g=np.pi / 2 * a_avg / g,
                          T_ms=T * 1e3, KE_kJ=0.5 * M_solo * v**2 / 1e3))
        c_ = crash[-1]
        print(f"  {v_kmh} km/h, s={s:.2f} m: avg {c_['a_avg_g']:4.1f} g, peak {c_['a_peak_g']:4.1f} g,"
              f" T={c_['T_ms']:3.0f} ms, KE={c_['KE_kJ']:4.1f} kJ (bike+rider {M_solo:.0f} kg)")
out["crash_pulses"] = crash
fig, ax = plt.subplots(figsize=(6.4, 4))
for c_ in crash:
    t = np.linspace(0, c_["T_ms"], 200)
    ax.plot(t, c_["a_peak_g"] * np.sin(np.pi * t / c_["T_ms"]),
            label=f"{c_['v_kmh']} km/h, crush {c_['s']*100:.0f} cm")
ax.set_xlabel("time [ms]"); ax.set_ylabel("deceleration [g]")
ax.set_title("Assumed half-sine crash pulses (rigid wall)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "hc_crash_pulses.png"), dpi=150); plt.close(fig)

out["braking_cases_g"] = cases
json.dump(out, open(os.path.join(HERE, "handcalc_results.json"), "w"), indent=1, default=float)
print("\nwritten handcalc_results.json, figures/hc_*.png")

print("\n5) Which gives first in a frontal hit - fork or frame? (rough, assumed fork section)")
D, t, Sy_al = 0.052, 0.0025, 300e6
Zp = (D**3 - (D - 2 * t)**3) / 6
Mp = 2 * Zp * Sy_al
lever = fm.HEAD_LOW_S - 0.313
F_fork = Mp / lever
print(f"  fork legs: Mp = {Mp/1e3:.2f} kNm (2 legs), lever {lever:.2f} m -> collapse load "
      f"{F_fork/1e3:.1f} kN = {F_fork/(M_solo*g):.1f} g of bike+rider")
out["fork_collapse"] = dict(Mp_kNm=Mp / 1e3, lever_m=lever, F_kN=F_fork / 1e3,
                            g_equiv=F_fork / (M_solo * g))
json.dump(out, open(os.path.join(HERE, "handcalc_results.json"), "w"), indent=1, default=float)
