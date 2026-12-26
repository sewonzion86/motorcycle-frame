import numpy as np
import frame_model as fm
from beamfe import Frame, tube_props, subdivide

G = 9.81
EY = np.array([0, 1.0, 0])

def build(nsub=4):
    nd = fm.nodes()
    names = list(nd)
    idx = {n: i for i, n in enumerate(names)}
    mem = fm.members()
    props = {k: tube_props(*v) for k, v in fm.SECTIONS.items()}
    X, el, owner = subdivide([nd[n] for n in names],
                             [(idx[a], idx[b], s) for a, b, s, g in mem], nsub)
    fr = Frame(X, el, props, fm.MAT["E"], fm.MAT["nu"])
    fr.names, fr.idx, fr.members, fr.owner = names, idx, mem, owner
    nm = np.zeros(len(X))
    for (i, j, k) in el:
        m = props[k]["A"] * np.linalg.norm(X[j] - X[i]) * fm.MAT["rho"]
        nm[i] += m / 2; nm[j] += m / 2
    fr.node_mass = nm
    fr.frame_mass = nm.sum()
    return fr

def distribute(F, c, pts):
    pts = np.asarray(pts); n = len(pts); c0 = pts.mean(0)
    A = np.zeros((6, 3 * n))
    for i, p in enumerate(pts):
        r = p - c0
        A[0:3, 3*i:3*i+3] = np.eye(3)
        A[3:6, 3*i:3*i+3] = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    b = np.r_[F, np.cross(c - c0, F)]
    f = np.linalg.pinv(A) @ b
    return f.reshape(n, 3), np.abs(A @ f - b).max()

def all_masses(fr, payload):
    ms = []
    for (name, m, pos, car, att) in fm.bike_masses(fr.frame_mass):
        ms.append(dict(name=name, m=m, r=np.array(pos, float), car=car, att=att))
    for (name, m, pos, car, att) in payload:
        ms.append(dict(name=name, m=m, r=np.array(pos, float), car=car, att=att))
    for i, m in enumerate(fr.node_mass):
        ms.append(dict(name=f"_n{i}", m=m, r=fr.X[i].copy(), car="frame_node", node=i))
    return ms

def cg_of(ms):
    M = sum(m["m"] for m in ms)
    return M, sum(m["m"] * m["r"] for m in ms) / M

def rigid_body(ms, ext, gravity=True):
    M, c = cg_of(ms)
    g = np.array([0, 0, -G]) * gravity
    a = (sum(f for p, f, _ in ext) + M * g) / M
    Mc = sum(np.cross(p - c, f) for p, f, _ in ext)
    Iyy = sum(m["m"] * ((m["r"][0] - c[0])**2 + (m["r"][2] - c[2])**2) for m in ms)
    return a, Mc[1] / Iyy, c

def body_force(m, a, al, c, gravity):
    g = np.array([0, 0, -G]) * gravity
    rr = m["r"] - c
    aa = a + np.array([al * rr[2], 0, -al * rr[0]])
    return m["m"] * (g - aa)

def _solve_inplane(forces, unknowns):
    A = np.zeros((3, len(unknowns))); b = np.zeros(3)
    for k, (p, d) in enumerate(unknowns):
        A[:, k] = [d[0], d[2], np.cross(p, d)[1]]
    for p, f in forces:
        b -= [f[0], f[2], np.cross(p, f)[1]]
    return np.linalg.solve(A, b)

def analyse(fr, payload, ext, gravity=True):
    ms = all_masses(fr, payload)
    a, al, c = rigid_body(ms, ext, gravity)
    for m in ms:
        m["Fb"] = body_force(m, a, al, c, gravity)
    out = dict(a=a, alpha=al, cg=c, M=sum(m["m"] for m in ms))
    front_ext = [(p, f) for p, f, who in ext_tags(ext) if who == "front"]
    rear_ext = [(p, f) for p, f, who in ext_tags(ext) if who == "rear"]

    u = fm.STEER_DIR; n = np.cross(EY, u)
    kf = front_ext + [(m["r"], m["Fb"]) for m in ms if m["car"] == "fork"]
    ft, fb, fa = _solve_inplane(kf, [(fm.H_TOP, n), (fm.H_BOT, n), (fm.H_BOT, u)])
    out["bearing_top"] = ft * n
    out["bearing_bot"] = fb * n + fa * u
    out["fork_axial"] = fa

    A_ = fm.SHOCK_LOWER; S_ = fr.X[fr.idx["S"]]
    e = (A_ - S_) / np.linalg.norm(A_ - S_)
    kr = rear_ext + [(m["r"], m["Fb"]) for m in ms if m["car"] == "swingarm"]
    s, px, pz = _solve_inplane(kr, [(A_, e), (fm.PIVOT, np.array([1.0, 0, 0])),
                                    (fm.PIVOT, np.array([0, 0, 1.0]))])
    out["shock_force"] = s
    out["pivot_on_swingarm"] = np.array([px, 0, pz])

    F = np.zeros(fr.ndof)
    def add(node, f):
        F[6*node:6*node+3] += f
    add(fr.idx["HT"], -out["bearing_top"]); add(fr.idx["HB"], -out["bearing_bot"])
    add(fr.idx["S"], -s * e)
    for nn in ("P_L", "P_R"):
        add(fr.idx[nn], -out["pivot_on_swingarm"] / 2)
    worst = 0
    for m in ms:
        if m["car"] == "frame_node":
            add(m["node"], m["Fb"])
        elif m["car"] == "frame":
            ids = [fr.idx[k] for k in m["att"]]
            f, err = distribute(m["Fb"], m["r"], fr.X[ids]); worst = max(worst, err)
            for i, fi in zip(ids, f):
                add(i, fi)
    out["F"] = F
    Ft = F.reshape(-1, 6)[:, :3]
    out["resid_force"] = np.abs(Ft.sum(0)).max()
    out["resid_moment"] = np.abs(sum(np.cross(fr.X[i], Ft[i]) for i in range(fr.n))).max()
    out["applied_total"] = np.abs(Ft).sum()
    out["masses"] = ms
    return out

def ext_tags(ext):
    return ext

def fixed_dofs(fr):
    pl, pr, hb = fr.idx["P_L"], fr.idx["P_R"], fr.idx["HB"]
    return np.array([6*pl, 6*pl+1, 6*pl+2, 6*pr, 6*pr+2, 6*hb+2])

CF = np.array([fm.WHEELBASE, 0, 0.0])
CR = np.array([0.0, 0, 0.0])

def braking_ext(fr, payload, decel_g, rear_share=0.0):
    ms = all_masses(fr, payload)
    M, c = cg_of(ms)
    W = M * G; Fx = decel_g * W
    Nf = W * (c[0] / fm.WHEELBASE) + Fx * c[2] / fm.WHEELBASE
    Nr = W - Nf
    ext = [(CF, np.array([-(1 - rear_share) * Fx, 0, Nf]), "front"),
           (CR, np.array([-rear_share * Fx, 0, Nr]), "rear")]
    return ext, dict(M=M, cg=c, Nf=Nf, Nr=Nr, Fx=Fx, W=W)

def crash_ext(fr, payload, decel_g):
    ms = all_masses(fr, payload)
    M, c = cg_of(ms)
    Fb = decel_g * M * G
    pt = fm.FRONT_AXLE + np.array([fm.R_WHEEL, 0, 0])
    return [(pt, np.array([-Fb, 0, 0]), "front")], dict(M=M, cg=c, Fbar=Fb)

def run(fr, payload, ext, gravity=True, buckle=False):
    o = analyse(fr, payload, ext, gravity)
    fx = fixed_dofs(fr)
    U, R = fr.solve(o["F"], fx)
    o["U"] = U; o["reaction_max"] = np.abs(R[fx]).max()
    o["stress"] = fr.stresses(U)
    o["vm"] = np.array([s["vm"] for s in o["stress"]])
    if buckle:
        lam, modes = fr.buckling(U, fx, 3)
        o["lam"], o["modes"] = lam, modes
    return o
