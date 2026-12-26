import os, json
import numpy as np
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
G = 9.81
SY = fm.MAT["Sy"]
fr = bike.build(4)
SOLO = [fm.RIDER]
LOAD_NODES = ["FP_L", "D2_L", "D1_L", "P_L", "PT_L"]
FAR_NODES = [n.replace("_L", "_R") for n in LOAD_NODES]

def lateral_case(Ftot=1.0):
    ms = bike.all_masses(fr, SOLO)
    M, c = bike.cg_of(ms)
    ids = [fr.idx[n] for n in LOAD_NODES]
    ext = [(fr.X[i], np.array([0, -Ftot / len(ids), 0])) for i in ids]
    Fs = sum(f for _, f in ext); Mc = sum(np.cross(p - c, f) for p, f in ext)
    I = np.zeros((3, 3))
    for m in ms:
        r = m["r"] - c; I += m["m"] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    a = Fs / M; al = np.linalg.solve(I, Mc)
    F = np.zeros(fr.ndof); worst = 0.0
    def add(i, f): F[6 * i:6 * i + 3] += f
    for p, f in ext:
        add(int(np.argmin(np.linalg.norm(fr.X - p, axis=1))), f)
    for m in ms:
        fb = -m["m"] * (a + np.cross(al, m["r"] - c))
        if m["car"] == "frame_node":
            add(m["node"], fb); continue
        att = m.get("att") or (["HT", "HB"] if m["car"] == "fork" else ["P_L", "P_R"])
        att_ids = [fr.idx[k] for k in att]
        f, err = bike.distribute(fb, m["r"], fr.X[att_ids]); worst = max(worst, err)
        for i, fi in zip(att_ids, f): add(i, fi)
    fx = bike.fixed_dofs(fr)
    U, R = fr.solve(F, fx)
    st = fr.stresses(U)
    return dict(U=U, st=st, vm=np.array([s["vm"] for s in st]), reaction=np.abs(R[fx]).max(),
                distrib_err=worst, M=M, cg=c, a=a, alpha=al)

unit = lateral_case(1.0)
vm_N = unit["vm"]
Uy = unit["U"].reshape(-1, 6)[:, 1]
crush_per_N = abs(np.mean([Uy[fr.idx[n]] for n in LOAD_NODES]) - np.mean([Uy[fr.idx[n]] for n in FAR_NODES]))
k_side = 1 / crush_per_N
F_yield = SY / vm_N.max()
lam = []
for (i, j, key), s in zip(fr.el, unit["st"]):
    p = fr.props[key]; Mp = p["Zp"] * SY; Np = p["A"] * SY
    A_ = (s["N"] / Np) ** 2; B_ = s["M"] / Mp
    lam.append((-B_ + np.sqrt(B_ ** 2 + 4 * A_)) / (2 * A_) if A_ > 1e-30 else 1 / B_)
lam = np.array(lam); F_hinge = lam.min()
crit = fr.owner[int(np.argmax(vm_N))]
mem = fm.members()
print(f"FE side load: k_side {k_side/1e6:.2f} MN/m, first yield {F_yield/1e3:.2f} kN, first hinge {F_hinge/1e3:.2f} kN, "
      f"critical member {mem[crit][0]}-{mem[crit][1]}, reactions {unit['reaction']:.1e} N/N, distrib err {unit['distrib_err']:.1e}")

class EPP:
    def __init__(s, k, Fy, h=0.03):
        s.k, s.Fy, s.h, s.gp = k, Fy, h, 0.0
    def force(s, d, commit=True):
        e = d - s.gp; F = s.k * e
        Fcap = s.Fy * (1 + s.h * max(s.gp, 0) / max(s.Fy / s.k, 1e-9) * 0.05)
        if F > Fcap:
            gp = d - Fcap / s.k
            if commit: s.gp = gp
            F = Fcap
        return max(F, 0.0)

ms_b = [m for m in bike.all_masses(fr, []) ]
Mb, cb = bike.cg_of(ms_b)
Ixx_pts = sum(m["m"] * ((m["r"][1] - cb[1]) ** 2 + (m["r"][2] - cb[2]) ** 2) for m in ms_b)
Ixx_b = Ixx_pts + 4.0
Mr = fm.RIDER[1]; zr0 = fm.RIDER[2][2]
P = dict(M_car=1400.0, z_bump=0.45, k_bump=1.2e6, F_bump=90e3, m_side=3.0, y_side=0.17, z_side=0.42,
         k_frame=float(k_side), F_frame=float(F_hinge), crush_stop=0.06, k_stop=2e7,
         k_tyre=4.0e5, r_crown=0.07, mu=0.9, k_rider=1e5, cap_rider_y=2.0e3, cap_rider_z=3.0e3, sep=0.30,
         Mb=float(Mb), zc=float(cb[2]), Ixx=float(Ixx_b), Mr=Mr, z_seat=0.93, z_rider=zr0)
SIDE_PT = np.array([P["y_side"], P["z_side"] - P["zc"]])
SEAT_PT = np.array([0.0, P["z_seat"] - P["zc"]])
CROWN = np.array([0.0, P["r_crown"] - P["zc"]])
GROUND_PTS = {}
for sd in (1, -1):
    for nm, (yy, zz) in {"peg": (0.17, 0.33), "bar": (0.38, 0.96), "tank": (0.16, 0.90), "seat": (0.13, 0.90),
                         "engine": (0.14, 0.30), "mirror": (0.30, 1.10)}.items():
        GROUND_PTS[f"{nm}_{sd}"] = np.array([sd * yy, zz - P["zc"]])

def rot(phi):
    c, s = np.cos(phi), np.sin(phi); return np.array([[c, -s], [s, c]])

def simulate(v_kmh, t_end=0.20, dt=1e-5, every=100):
    v0 = v_kmh / 3.6
    fr_spring = EPP(P["k_frame"], P["F_frame"]); bump = EPP(P["k_bump"], P["F_bump"])
    Wt = (P["Mb"] + P["Mr"]) * G
    y, z, ph = 0.0, P["zc"] - Wt / P["k_tyre"], 0.0
    vy = vz = om = 0.0
    ys = SIDE_PT[0]; vs = 0.0
    yr, zr = 0.0, P["z_rider"] - P["Mr"] * G / P["k_rider"] - Wt / P["k_tyre"]
    vyr = vzr = 0.0
    yc = ys + 1e-4; vc = -v0
    dcr_prev = 0.0; db_prev = 0.0
    attached = True
    W = {k: 0.0 for k in ("bumper", "frame", "engine_contact", "tyre", "friction", "rider_link", "ground_hits", "rider_ground")}
    hist = []
    E0 = 0.5 * P["M_car"] * v0 ** 2
    PE0 = (P["Mb"] * z + P["Mr"] * zr) * G
    for n in range(int(t_end / dt) + 1):
        Rm = rot(ph)
        def world(pb): return np.array([y, z]) + Rm @ pb
        def vel(pb): r = Rm @ pb; return np.array([vy - om * r[1], vz + om * r[0]])
        Fy = Fz = Tq = 0.0
        def apply(pb, f):
            nonlocal Fy, Fz, Tq
            r = Rm @ pb; Fy += f[0]; Fz += f[1]; Tq += r[0] * f[1] - r[1] * f[0]
        sp = world(SIDE_PT); cl = sp[0] - yc
        Fside = lambda d: fr_spring.force(d, False) + (P["k_stop"] * (d - P["crush_stop"]) if d > P["crush_stop"] else 0.0)
        lo, hi = fr_spring.gp, cl - bump.gp
        if hi > lo:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if bump.force(cl - mid, False) > Fside(mid): lo = mid
                else: hi = mid
            df = 0.5 * (lo + hi)
            Fb = bump.force(cl - df, True); Ff = fr_spring.force(df, True)
            Fe = P["k_stop"] * (df - P["crush_stop"]) if df > P["crush_stop"] else 0.0
        else:
            df = fr_spring.gp; Fb = Ff = Fe = 0.0
        dbn = cl - df if hi > lo else bump.gp
        W["bumper"] += Fb * (dbn - db_prev); W["frame"] += Ff * (df - dcr_prev)
        W["engine_contact"] += Fe * (df - dcr_prev)
        dcr = df; dcr_prev = df; db_prev = dbn; ys = sp[0] - df
        apply(SIDE_PT, np.array([-(Ff + Fe), 0.0]))
        cr = world(CROWN); cen_z = cr[1]; pen = P["r_crown"] - cen_z
        Ft = np.zeros(2)
        if pen > 0:
            N = P["k_tyre"] * pen; pbc = CROWN + Rm.T @ np.array([0.0, -P["r_crown"]])
            vc_ = vel(pbc); vt = vc_[0]
            Ft = np.array([-P["mu"] * N * np.tanh(vt / 0.02), N])
            apply(pbc, Ft)
            W["friction"] += -Ft[0] * vt * dt
            W["tyre"] += -N * vc_[1] * dt
        for k_, pb in GROUND_PTS.items():
            wp = world(pb)
            if wp[1] < 0:
                vv = vel(pb); Ng = max(2e6 * (-wp[1]) - 2.5e4 * vv[1], 0.0)
                fg = np.array([-0.6 * Ng * np.tanh(vv[0] / 0.02), Ng]); apply(pb, fg)
                W["ground_hits"] += -(fg @ vv) * dt
        st = world(SEAT_PT); vst = vel(SEAT_PT)
        dr = np.array([yr - st[0], zr - (st[1] + (P["z_rider"] - P["z_seat"]))])
        if attached and abs(dr[0]) > P["sep"]: attached = False
        Fr = np.zeros(2)
        if attached:
            Fr = -P["k_rider"] * dr - 800 * (np.array([vyr, vzr]) - vst)
            Fr[0] = np.clip(Fr[0], -P["cap_rider_y"], P["cap_rider_y"])
            Fr[1] = np.clip(Fr[1], -P["cap_rider_z"], P["cap_rider_z"])
            apply(SEAT_PT, -Fr)
            W["rider_link"] += -(Fr @ (np.array([vyr, vzr]) - vst)) * dt
        else:
            if zr < 0.25:
                Fr[1] = 1e5 * (0.25 - zr) - 2000 * min(vzr, 0); Fr[0] = -0.5 * Fr[1] * np.tanh(vyr / 0.02)
                W["rider_ground"] += -(Fr @ np.array([vyr, vzr])) * dt
        if n % every == 0:
            KE = 0.5 * P["Mb"] * (vy ** 2 + vz ** 2) + 0.5 * P["Ixx"] * om ** 2 \
                 + 0.5 * P["Mr"] * (vyr ** 2 + vzr ** 2)
            PE = (P["Mb"] * z + P["Mr"] * zr) * G - PE0
            hist.append(dict(t=n * dt, y=y, z=z, phi=ph, ys=ys, yr=yr, zr=zr, yc=yc, vc=vc,
                             Fb=Fb, Ff=Ff, Fe=Fe, Ft=Ft.tolist(), crush=dcr, crush_perm=fr_spring.gp, bump_perm=bump.gp,
                             a_g=(Fy - 0) / (P["Mb"] * G), attached=attached, W=dict(W),
                             KE_bike=KE, KE_car=0.5 * P["M_car"] * vc ** 2, PE=PE))
        vy += Fy / P["Mb"] * dt; vz += (Fz / P["Mb"] - G) * dt; om += Tq / P["Ixx"] * dt
        vc += Fb / P["M_car"] * dt
        vyr += Fr[0] / P["Mr"] * dt; vzr += (Fr[1] / P["Mr"] - G) * dt
        y += vy * dt; z += vz * dt; ph += om * dt; yc += vc * dt; yr += vyr * dt; zr += vzr * dt
    t = np.array([h["t"] for h in hist]); vyh = np.gradient(np.array([h["y"] for h in hist]), t)
    ay = np.gradient(vyh, t) / G; af = np.zeros_like(ay); tau = 1 / (2 * np.pi * 100)
    for k in range(1, len(ay)): af[k] = af[k - 1] + (ay[k] - af[k - 1]) * (t[k] - t[k - 1]) / tau
    for h, a_ in zip(hist, af): h["a_f_g"] = float(a_)
    Ef = hist[-1]
    absorbed = sum(Ef["W"].values())
    bal = E0 - Ef["KE_car"] - Ef["KE_bike"] - Ef["PE"] - absorbed
    return dict(v=v_kmh, hist=hist, E0=E0, balance=bal, bal_pct=100 * bal / E0)

if __name__ == "__main__":
    out = dict(params=P, fe=dict(k_side=float(k_side), F_yield=float(F_yield), F_hinge=float(F_hinge),
                                 crit_member=[mem[crit][0], mem[crit][1]], vm_per_N=vm_N.tolist(),
                                 reaction_per_N=float(unit["reaction"]), Ixx_pts=float(Ixx_pts)),
               load_nodes=LOAD_NODES, runs={})
    for v in (25, 40):
        r = simulate(v)
        H = r["hist"]
        pk = lambda k: max(abs(h[k]) for h in H)
        s = dict(peak_bumper_kN=pk("Fb") / 1e3, peak_frame_kN=pk("Ff") / 1e3, peak_engine_kN=pk("Fe") / 1e3,
                 peak_lat_g=max(abs(h["a_f_g"]) for h in H), max_roll_deg=float(np.degrees(max(abs(h["phi"]) for h in H))),
                 crush_perm_mm=H[-1]["crush_perm"] * 1e3, crush_max_mm=max(h["crush"] for h in H) * 1e3,
                 bike_speed_end=float((H[-1]["y"] - H[-2]["y"]) / (H[-1]["t"] - H[-2]["t"])),
                 t_detach_ms=next((h["t"] * 1e3 for h in H if not h["attached"]), None),
                 E0_kJ=r["E0"] / 1e3, W_kJ={k: v_ / 1e3 for k, v_ in H[-1]["W"].items()}, bal_pct=r["bal_pct"],
                 frame_yield=bool(pk("Ff") > F_yield), frame_hinge=bool(pk("Ff") >= 0.999 * F_hinge))
        print(f"{v} km/h car: bumper {s['peak_bumper_kN']:.1f} kN, frame {s['peak_frame_kN']:.1f} kN, engine case {s['peak_engine_kN']:.1f} kN "
              f"(yield {F_yield/1e3:.1f}, hinge {F_hinge/1e3:.1f}), lat {s['peak_lat_g']:.1f} g, roll {s['max_roll_deg']:.0f} deg, "
              f"crush max {s['crush_max_mm']:.1f} / perm {s['crush_perm_mm']:.1f} mm, rider off {s['t_detach_ms']} ms, "
              f"energy balance {r['bal_pct']:.2f} %")
        print("   absorbed kJ", {k: round(x, 2) for k, x in s["W_kJ"].items()}, "E0", round(s["E0_kJ"], 1))
        out["runs"][str(v)] = dict(summary=s, hist=H[::2])
    json.dump(out, open(os.path.join(ROOT, "results", "side_impact.json"), "w"))
