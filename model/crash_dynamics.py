import os, json
import numpy as np
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
R = json.load(open(os.path.join(RES, "results.json")))
G = 9.81
_S = json.load(open(os.path.join(RES, "suspension.json")))
FORK, SHOCK = _S["fork"], _S["shock"]

def fork_force(x, n=1.4):
    air = FORK["A_air"] * 101325.0 * ((FORK["L_air"] / (FORK["L_air"] - x))**n - 1)
    return FORK["preload"] + FORK["k"] * x + air

P = dict(
    k_tyre=200e3, c_tyre=300.0, tyre_squash=0.060,
    k_rim=2.0e6, F_rim=25e3, h_rim=0.0,
    E_al=70e9, D_fork=0.052, t_fork=0.0025, Sy_al=300e6,
    F_frame=R["crash"]["F_hinge_kN"] * 1e3, h_frame=0.02,
    u_max=0.10, k_stop=2e7,
    c_fork=1500.0, c_shock=3000.0, k_lock=5e6,
    m_head=5.0, m_forklow=6.0, m_fwheel=11.0, m_swing=6.0, m_rwheel=13.0,
    rider_k=1e5, rider_c=800.0, rider_cap=3000.0, rider_sep=0.30,
    mu_wall=0.5,
)
P["k_frame"] = json.load(open(os.path.join(RES, "suspension.json")))["stiffness"]["longitudinal_N_per_mm"] * 1e3
d_, t_ = P["D_fork"], P["t_fork"]
I_leg = np.pi / 64 * (d_**4 - (d_ - 2 * t_)**4)
L_fork = np.linalg.norm(fm.FRONT_AXLE - fm.H_BOT)
P["k_phi"] = 3 * P["E_al"] * 2 * I_leg / L_fork
P["M_phi"] = 2 * (d_**3 - (d_ - 2 * t_)**3) / 6 * P["Sy_al"]

fr = bike.build(1)
ms = [m for m in bike.all_masses(fr, []) if m["car"] in ("frame", "frame_node")]
Mc = sum(m["m"] for m in ms)
c0 = sum(m["m"] * m["r"] for m in ms) / Mc
Iyy = sum(m["m"] * ((m["r"][0] - c0[0])**2 + (m["r"][2] - c0[2])**2) for m in ms)
a_ = np.sqrt(Iyy / Mc)
p0 = np.array([c0[0], c0[2]])
CH = [p0 + a_ * np.array(v) for v in ([1, 0], [-1, 0], [0, 1], [0, -1])]
HB = fm.H_BOT[[0, 2]]; UD = fm.STEER_DIR[[0, 2]]
AX0 = fm.FRONT_AXLE[[0, 2]] - HB
PIV = fm.PIVOT[[0, 2]]; RA0 = fm.REAR_AXLE[[0, 2]] - PIV
SA0 = fm.SHOCK_LOWER[[0, 2]] - PIV; SS = np.array(fm.CENTRE["S"])[[0, 2]]
L0_sh = np.linalg.norm(SS - (PIV + SA0))
RIDER0 = np.array(fm.RIDER[2])[[0, 2]]
Rw = fm.R_WHEEL
masses = np.array([Mc / 4] * 4 + [P["m_head"], P["m_forklow"], P["m_fwheel"], P["m_swing"],
                                  P["m_rwheel"], fm.RIDER[1], 0.0, 0.0, 0.0])
RAD = np.array([0.98, 0.48])
NP = len(masses)

def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])

def points(q):
    xc, zc, th, u, phi, s, beta, xr, zr = q
    Rc = rot(th); off = np.array([xc, zc])
    tr = lambda p: p0 + off + Rc @ (p - p0)
    H = HB + np.array([-u, 0.0])
    Rf = rot(-phi)
    ax = H + Rf @ (AX0 + s * UD)
    fl = H + Rf @ (0.6 * AX0 + s * UD)
    ra = PIV + rot(beta) @ RA0
    sw = PIV + rot(beta) @ (0.5 * RA0)
    pts = [tr(p) for p in CH] + [tr(H), tr(fl), tr(ax), tr(sw), tr(ra), np.array([xr, zr]),
                                 tr(RIDER0), tr(H + np.array([0.08, 0.0])), tr(RAD)]
    return np.array(pts)

def shock_comp(beta):
    A = PIV + rot(beta) @ SA0
    return L0_sh - np.linalg.norm(SS - A)

def jac(q, h=1e-6):
    J = np.zeros((NP, 2, 9))
    for k in range(9):
        dq = np.zeros(9); dq[k] = h
        J[:, :, k] = (points(q + dq) - points(q - dq)) / (2 * h)
    return J

class EPP:
    def __init__(s, k, Fy, h=0.0):
        s.k, s.Fy, s.h, s.gp, s.al, s.Wp = k, Fy, h * k, 0.0, 0.0, 0.0

    def force(s, g, commit=True):
        F = s.k * (g - s.gp); f = abs(F) - (s.Fy + s.h * s.al)
        if f > 0:
            dg = f / (s.k + s.h) * np.sign(F)
            if commit:
                s.Wp += abs(dg) * (s.Fy + s.h * s.al); s.gp += dg; s.al += abs(dg)
                F = s.k * (g - s.gp)
            else:
                F = np.sign(F) * (s.Fy + s.h * (s.al + abs(dg)))
        return F

def simulate(v_kmh, t_end=0.25, dt=2e-5, settle=True, rider_coupled=False):
    fork_b = EPP(P["k_phi"], P["M_phi"], 0.02)
    frame = EPP(P["k_frame"], P["F_frame"], P["h_frame"])
    rim = EPP(P["k_rim"], P["F_rim"], P["h_rim"])
    q = np.zeros(9); q[7], q[8] = RIDER0
    qd = np.zeros(9)
    rider = dict(attached=True)
    x_wall = [1e9]
    W = dict(tyre=0.0, rim=0.0, fork_bend=0.0, frame=0.0, fork_susp=0.0, shock=0.0, rider_link=0.0, wall_fric=0.0,
             wheel_engine=0.0, head_wall=0.0)

    def forces(q, qd, commit, track):
        pts = points(q); J = jac(q); vel = J @ qd
        Q = np.zeros(9)
        for i in range(NP):
            Q += J[i].T @ np.array([0, -masses[i] * G])
        def elem(name, F, grad, gdot):
            nonlocal Q
            Q -= F * grad
            if track: W[name] += F * gdot * dt
        s, sd = q[5], qd[5]
        Ff = fork_force(min(max(s, 0), 0.19)) * (s > 0) + P["c_fork"] * sd
        if s < 0: Ff += P["k_lock"] * s
        if s > FORK["travel"]: Ff += P["k_lock"] * (s - FORK["travel"])
        e5 = np.eye(9)[5]; elem("fork_susp", Ff, e5, sd)
        c = shock_comp(q[6]); dc = (shock_comp(q[6] + 1e-6) - shock_comp(q[6] - 1e-6)) / 2e-6
        cd = dc * qd[6]
        Fs = (SHOCK["preload"] + SHOCK["k"] * c) * (c > 0) + P["c_shock"] * cd
        if c < 0: Fs += P["k_lock"] * c
        if c > SHOCK["stroke"]: Fs += P["k_lock"] * (c - SHOCK["stroke"])
        elem("shock", Fs, dc * np.eye(9)[6], cd)
        Mb = fork_b.force(q[4], commit) + 30.0 * qd[4]
        elem("fork_bend", Mb, np.eye(9)[4], qd[4])
        Fr = frame.force(q[3], commit) + 0.02 * 2 * np.sqrt(P["k_frame"] * P["m_head"]) * qd[3]
        if q[3] > P["u_max"]: Fr += P["k_stop"] * (q[3] - P["u_max"])
        elem("frame", Fr, np.eye(9)[3], qd[3])
        for i in (6, 8):
            pen = Rw - pts[i, 1]
            if pen > 0:
                Fz = P["k_tyre"] * pen - P["c_tyre"] * vel[i, 1]
                Q += J[i].T @ np.array([0, max(Fz, 0)])
                if track: W["tyre"] += max(Fz, 0) * (-vel[i, 1]) * dt
        pen = pts[6, 0] + Rw - x_wall[0]
        Fn = 0.0
        if pen > 0:
            Ft = P["k_tyre"] * min(pen, P["tyre_squash"]) + P["c_tyre"] * vel[6, 0]
            gr = pen - P["tyre_squash"]
            Frim = rim.force(gr, commit) if gr > rim.gp else 0.0
            Frim = max(Frim, 0.0)
            Fn = max(Ft, 0) + Frim
            Ffr = -P["mu_wall"] * Fn * np.tanh(vel[6, 1] / 0.05)
            Q += J[6].T @ np.array([-Fn, Ffr])
            if track:
                W["tyre"] += max(Ft, 0) * vel[6, 0] * dt; W["rim"] += Frim * vel[6, 0] * dt
                W["wall_fric"] += -Ffr * vel[6, 1] * dt
        pen2 = pts[11, 0] - x_wall[0]
        Fh = 0.0
        if pen2 > 0:
            Fh = 1e6 * pen2 + 500 * max(vel[11, 0], 0)
            Q += J[11].T @ np.array([-Fh, 0])
            if track: W["head_wall"] += Fh * vel[11, 0] * dt
        dvec = pts[6] - pts[12]; dist = np.linalg.norm(dvec); pen3 = Rw - dist
        if pen3 > 0:
            nrm = dvec / dist; vrel = (vel[6] - vel[12]) @ nrm
            Fc = max(0.0, P["k_tyre"] * min(pen3, P["tyre_squash"]) + P["k_rim"] * max(0.0, pen3 - P["tyre_squash"])
                     - P["c_tyre"] * vrel)
            Q += J[6].T @ (Fc * nrm) - J[12].T @ (Fc * nrm)
            if track: W["wheel_engine"] += Fc * (-vrel) * dt
        if rider["attached"] or rider_coupled:
            dr = pts[9] - pts[10] - (RIDER0 - RIDER0); dv = vel[9] - vel[10]
            Fl = -(P["rider_k"] * dr + P["rider_c"] * dv)
            if not rider_coupled and abs(Fl[0]) > P["rider_cap"]:
                Fl[0] = np.sign(Fl[0]) * P["rider_cap"]
            Q += J[9].T @ Fl - J[10].T @ Fl
            if commit and not rider_coupled and np.linalg.norm(dr) > P["rider_sep"]:
                rider["attached"] = False
            if track: W["rider_link"] += -(Fl @ dv) * dt
        return Q, J, pts, vel, dict(Fn=Fn, Fh=Fh, Fr=Fr, Mb=Mb, Ff=Ff, Fs=Fs)

    def step(q, qd, commit=True, track=True, damp=0.0):
        Q, J, pts, vel, out = forces(q, qd, commit, track)
        M = np.einsum("i,iak,ial->kl", masses, J, J) + 1e-9 * np.eye(9)
        Jn = jac(q + 1e-5 * qd); Jp = jac(q - 1e-5 * qd)
        Jd = (Jn - Jp) / 2e-5
        Q -= np.einsum("i,iak,ial,l->k", masses, J, Jd, qd)
        Q -= damp * (M @ qd)
        qdd = np.linalg.solve(M, Q)
        return qdd, pts, vel, out

    if settle:
        for _ in range(10000):
            qdd, *_ = step(q, qd, commit=True, track=False, damp=8.0)
            qd = qd + qdd * 1e-4; q = q + qd * 1e-4
        qd[:] = 0
    pts = points(q)
    x_wall[0] = pts[6, 0] + Rw + 0.01
    v = v_kmh / 3.6; qd[0] = v; qd[7] = v
    KE = lambda q, qd: 0.5 * sum(masses[i] * np.sum((jac(q)[i] @ qd)**2) for i in range(NP))
    PE = lambda q: sum(masses[i] * G * points(q)[i, 1] for i in range(NP))
    E0 = KE(q, qd) + PE(q)
    hist = []
    n = int(t_end / dt); every = max(1, int(0.001 / dt))
    a_f = 0.0; tau = 1.0 / (2 * np.pi * 100.0)
    for k in range(n):
        qdd, pts, vel, out = step(q, qd)
        a_f += (qdd[0] - a_f) * dt / tau
        qd = qd + qdd * dt; q = q + qd * dt
        if k % every == 0:
            ch_a = qdd[0]
            hist.append(dict(t=k * dt, q=q.tolist(), qd=qd.tolist(), pts=pts.tolist(),
                             a_ch_g=ch_a / G, a_f_g=a_f / G, Fn=out["Fn"], Fh=out["Fh"], Fr=out["Fr"], Mb=out["Mb"],
                             Ff=out["Ff"], Fs=out["Fs"], attached=rider["attached"],
                             W=dict(W), KE_bike=0.5 * sum(masses[i] * np.sum(vel[i]**2) for i in range(NP) if i != 9),
                             KE_rider=0.5 * masses[9] * np.sum(vel[9]**2)))
    Ef = KE(q, qd) + PE(q)
    return dict(v_kmh=v_kmh, x_wall=x_wall[0], hist=hist, E0=E0, Ef=Ef, W=W,
                Wp=dict(fork=fork_b.Wp, frame=frame.Wp, rim=rim.Wp),
                perm=dict(fork_bend_deg=np.degrees(fork_b.gp), frame_crush_mm=frame.gp * 1e3,
                          rim_crush_mm=rim.gp * 1e3))

if __name__ == "__main__":
    out = {}
    print(f"chassis {Mc:.1f} kg, Iyy {Iyy:.1f} kgm2; fork k_phi {P['k_phi']/1e3:.0f} kNm/rad, "
          f"Mp {P['M_phi']/1e3:.2f} kNm; frame k {P['k_frame']/1e6:.2f} MN/m, F_collapse {P['F_frame']/1e3:.1f} kN")
    for v in (30, 50):
        r = simulate(v)
        h = r["hist"]
        a = np.array([x["a_ch_g"] for x in h]); t = np.array([x["t"] for x in h])
        bal = r["E0"] - r["Ef"] - sum(r["W"].values())
        Wsum = sum(r["W"].values())
        print(f"\n{v} km/h: E0-Ef = {(r['E0']-r['Ef'])/1e3:.2f} kJ, element work {Wsum/1e3:.2f} kJ, "
              f"unaccounted {bal/1e3:.3f} kJ ({bal/(r['E0']-r['Ef'])*100:.1f}%)")
        print("  absorbed [kJ]: " + ", ".join(f"{k} {w/1e3:.2f}" for k, w in r["W"].items()))
        print(f"  plastic [kJ]: fork {r['Wp']['fork']/1e3:.2f}, frame {r['Wp']['frame']/1e3:.2f}, rim {r['Wp']['rim']/1e3:.2f}")
        print(f"  permanent: {r['perm']}")
        af = np.array([x["a_f_g"] for x in h])
        print(f"  peak chassis decel {abs(a.min()):.1f} g raw, {abs(af.min()):.1f} g filtered (100 Hz), peak wall force {max(x['Fn']+x['Fh'] for x in h)/1e3:.1f} kN, "
              f"peak frame force {max(abs(x['Fr']) for x in h)/1e3:.1f} kN, rider detached at "
              f"{next((x['t'] for x in h if not x['attached']), None)}")
        out[v] = r
    json.dump(out, open(os.path.join(RES, "crash_dynamics.json"), "w"), default=float)
    json.dump({k: v for k, v in P.items()}, open(os.path.join(RES, "crash_params.json"), "w"), indent=1, default=float)
