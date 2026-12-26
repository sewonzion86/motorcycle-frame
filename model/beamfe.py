import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import scipy.linalg as sla

def tube_props(D, t):
    d = D - 2 * t
    A = np.pi / 4 * (D**2 - d**2)
    I = np.pi / 64 * (D**4 - d**4)
    J = 2 * I
    Zp = (D**3 - d**3) / 6.0
    return dict(D=D, t=t, A=A, I=I, J=J, S=I / (D / 2), Zp=Zp)

def _rot(xi, xj):
    ex = xj - xi
    Lm = np.linalg.norm(ex)
    ex = ex / Lm
    ref = np.array([0, 0, 1.0]) if abs(ex[2]) < 0.95 else np.array([1.0, 0, 0])
    ey = np.cross(ref, ex); ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    lam = np.vstack([ex, ey, ez])
    T = np.zeros((12, 12))
    for k in range(4):
        T[3*k:3*k+3, 3*k:3*k+3] = lam
    return T, Lm

def k_local(E, G, p, L):
    A, I, J = p["A"], p["I"], p["J"]
    k = np.zeros((12, 12))
    a = E*A/L; t = G*J/L
    b1 = 12*E*I/L**3; b2 = 6*E*I/L**2; b3 = 4*E*I/L; b4 = 2*E*I/L
    k[0, 0] = k[6, 6] = a; k[0, 6] = k[6, 0] = -a
    k[3, 3] = k[9, 9] = t; k[3, 9] = k[9, 3] = -t
    for (i, j, val) in [(1, 1, b1), (7, 7, b1), (1, 7, -b1), (1, 5, b2), (1, 11, b2),
                        (5, 7, -b2), (7, 11, -b2), (5, 5, b3), (11, 11, b3), (5, 11, b4)]:
        k[i, j] = k[j, i] = val
    for (i, j, val) in [(2, 2, b1), (8, 8, b1), (2, 8, -b1), (2, 4, -b2), (2, 10, -b2),
                        (4, 8, b2), (8, 10, b2), (4, 4, b3), (10, 10, b3), (4, 10, b4)]:
        k[i, j] = k[j, i] = val
    return k

def kg_local(P, p, L):
    g = np.zeros((12, 12))
    ent = [(1, 1, 6/5), (1, 5, L/10), (1, 7, -6/5), (1, 11, L/10),
           (2, 2, 6/5), (2, 4, -L/10), (2, 8, -6/5), (2, 10, -L/10),
           (4, 4, 2*L*L/15), (4, 8, L/10), (4, 10, -L*L/30),
           (5, 5, 2*L*L/15), (5, 7, -L/10), (5, 11, -L*L/30),
           (7, 7, 6/5), (7, 11, -L/10), (8, 8, 6/5), (8, 10, L/10),
           (10, 10, 2*L*L/15), (11, 11, 2*L*L/15)]
    for i, j, v in ent:
        g[i, j] = g[j, i] = v
    ip = p["J"] / p["A"]
    g[3, 3] = g[9, 9] = ip; g[3, 9] = g[9, 3] = -ip
    return P / L * g

class Frame:
    def __init__(self, X, elems, props, E, nu):
        self.X = np.asarray(X, float); self.el = elems; self.props = props
        self.E = E; self.G = E / (2 * (1 + nu))
        self.n = len(self.X); self.ndof = 6 * self.n
        self.cache = []
        K = np.zeros((self.ndof, self.ndof))
        for (i, j, key) in elems:
            T, Lm = _rot(self.X[i], self.X[j])
            kl = k_local(self.E, self.G, props[key], Lm)
            dofs = np.r_[6*i:6*i+6, 6*j:6*j+6]
            K[np.ix_(dofs, dofs)] += T.T @ kl @ T
            self.cache.append((T, Lm, kl, dofs))
        self.K = K

    def solve(self, F, fixed_dofs):
        free = np.setdiff1d(np.arange(self.ndof), fixed_dofs)
        U = np.zeros(self.ndof)
        U[free] = sla.solve(self.K[np.ix_(free, free)], F[free], assume_a="sym")
        R = self.K @ U - F
        return U, R

    def element_forces(self, U):
        out = []
        for (T, Lm, kl, dofs) in self.cache:
            out.append(kl @ (T @ U[dofs]))
        return out

    def stresses(self, U):
        res = []
        for (i, j, key), f in zip(self.el, self.element_forces(U)):
            p = self.props[key]
            N = f[6]
            T = f[9]
            Mi = np.hypot(f[4], f[5]); Mj = np.hypot(f[10], f[11])
            M = max(Mi, Mj)
            sig = abs(N) / p["A"] + M / p["S"]
            tau = abs(T) * (p["D"] / 2) / p["J"]
            vm = np.sqrt(sig**2 + 3 * tau**2)
            res.append(dict(N=N, M=M, T=T, vm=vm, sig_ax=N / p["A"]))
        return res

    def buckling(self, U, fixed_dofs, nmodes=3):
        Kg = np.zeros_like(self.K)
        for (i, j, key), (T, Lm, kl, dofs), f in zip(self.el, self.cache, self.element_forces(U)):
            Kg[np.ix_(dofs, dofs)] += T.T @ kg_local(f[6], self.props[key], Lm) @ T
        free = np.setdiff1d(np.arange(self.ndof), fixed_dofs)
        Kf = self.K[np.ix_(free, free)]; Gf = Kg[np.ix_(free, free)]
        mu, vec = sla.eig(sla.solve(Kf, Gf, assume_a="sym"))
        mu = mu.real
        lam = -1.0 / mu[mu < -1e-12]
        order = np.argsort(lam)
        lam = lam[order][:nmodes]
        idx = np.where(mu < -1e-12)[0][order][:nmodes]
        modes = []
        for k in idx:
            phi = np.zeros(self.ndof); phi[free] = vec[:, k].real
            modes.append(phi)
        return lam, modes

def subdivide(nodes_xyz, members, nsub):
    X = [np.asarray(x, float) for x in nodes_xyz]
    elems, owner = [], []
    for mi, (a, b, key) in enumerate(members):
        prev = a
        for s in range(1, nsub + 1):
            if s == nsub:
                nxt = b
            else:
                X.append(X[a] + (X[b] - X[a]) * s / nsub); nxt = len(X) - 1
            elems.append((prev, nxt, key)); owner.append(mi)
            prev = nxt
    return np.array(X), elems, np.array(owner)
