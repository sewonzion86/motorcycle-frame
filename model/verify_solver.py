import numpy as np
from beamfe import Frame, tube_props, subdivide

E, nu = 210e9, 0.3
p = tube_props(0.028, 0.0015)
props = {"t": p}
L = 0.5
rows = []

d = np.array([1.0, 0.6, 0.3]); d /= np.linalg.norm(d)
X, el, _ = subdivide([np.zeros(3), L * d], [(0, 1, "t")], 8)
fr = Frame(X, el, props, E, nu)
F = np.zeros(fr.ndof); perp = np.cross(d, [0, 0, 1.0]); perp /= np.linalg.norm(perp)
F[6*1:6*1+3] = 100 * perp
U, R = fr.solve(F, np.arange(6))
fe = U[6:9] @ perp; ex = 100 * L**3 / (3 * E * p["I"])
rows.append(("cantilever tip deflection [mm]", fe*1e3, ex*1e3))
s = fr.stresses(U)[0]["vm"]; sx = 100 * L / p["S"]
rows.append(("root bending stress [MPa]", s/1e6, sx/1e6))

F = np.zeros(fr.ndof); F[6*1+3:6*1+6] = 20 * d
U, R = fr.solve(F, np.arange(6))
rows.append(("tip twist [mrad]", (U[9:12] @ d)*1e3, 20 * L / (E/(2*(1+nu)) * p["J"])*1e3))

Lc = 1.0
X, el, _ = subdivide([np.zeros(3), np.array([0, 0, Lc])], [(0, 1, "t")], 10)
fr = Frame(X, el, props, E, nu)
F = np.zeros(fr.ndof); F[6*1+2] = -1.0
fixed = [0, 1, 2, 5, 6*1+0, 6*1+1]
U, R = fr.solve(F, fixed)
lam, _ = fr.buckling(U, fixed, 1)
rows.append(("Euler load pinned-pinned [kN]", lam[0]/1e3, np.pi**2*E*p["I"]/Lc**2/1e3))

print(f"{'check':34s} {'FE':>12s} {'exact':>12s} {'err %':>8s}")
ok = True
for name, a, b in rows:
    err = (a - b) / b * 100
    ok &= abs(err) < 0.5
    print(f"{name:34s} {a:12.4f} {b:12.4f} {err:8.3f}")
print("ALL PASS" if ok else "FAIL")
