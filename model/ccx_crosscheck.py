import os, json, shutil, subprocess
import numpy as np
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "calculix"); os.makedirs(OUT, exist_ok=True)
hc = json.load(open(os.path.join(HERE, "..", "handcalc", "handcalc_results.json")))
FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]
d = hc["braking_cases_g"]["2up+luggage"]

import sys
NSUB = int(sys.argv[1]) if len(sys.argv) > 1 else 4
fr = bike.build(NSUB)
ext, _ = bike.braking_ext(fr, FULL, d)
o = bike.run(fr, FULL, ext)
U_py = o["U"].reshape(-1, 6)[:, :3]

L = ["** Trellis frame, hard braking 2-up %.2f g - CalculiX cross-check" % d, "*NODE,NSET=NALL"]
L += [f"{i+1},{x[0]:.6f},{x[1]:.6f},{x[2]:.6f}" for i, x in enumerate(fr.X)]
sets = {}
eid = 0
for m in range(len(fr.members)):
    es = [fr.el[k] for k in np.where(fr.owner == m)[0]]
    chain = [es[0][0]] + [e[1] for e in es]
    key = es[0][2]
    ax = fr.X[chain[-1]] - fr.X[chain[0]]; ax /= np.linalg.norm(ax)
    ref = "0.,0.,1." if abs(ax[2]) < 0.95 else "1.,0.,0."
    for a, b, c in [(chain[q], chain[q + 1], chain[q + 2]) for q in range(0, NSUB, 2)]:
        eid += 1
        sets.setdefault((key, ref), []).append((eid, a + 1, b + 1, c + 1))
for k, ((key, ref), els) in enumerate(sets.items()):
    nm = f"E{k}"
    L.append(f"*ELEMENT,TYPE=B32R,ELSET={nm}")
    L += [f"{e},{a},{b},{c}" for e, a, b, c in els]
    D, t = fm.SECTIONS[key]
    L += [f"*BEAM SECTION,ELSET={nm},MATERIAL=ST,SECTION=PIPE", f"{D/2:.6f},{t:.6f}", ref]
L += ["*ELSET,ELSET=EALL"] + [f"E{k}" for k in range(len(sets))]
L += ["*MATERIAL,NAME=ST", "*ELASTIC", f"{fm.MAT['E']:.6e},{fm.MAT['nu']}", "*BOUNDARY"]
for dof in bike.fixed_dofs(fr):
    L.append(f"{dof//6+1},{dof%6+1},{dof%6+1},0.")
L += ["*STEP", "*STATIC", "*CLOAD"]
Fn = o["F"].reshape(-1, 6)
for i in range(fr.n):
    for c in range(3):
        if abs(Fn[i, c]) > 1e-9:
            L.append(f"{i+1},{c+1},{Fn[i, c]:.6f}")
L += ["*NODE PRINT,NSET=NALL", "U", "*EL PRINT,ELSET=EALL", "S", "*END STEP"]
open(os.path.join(OUT, "frame_brake_2up.inp"), "w").write("\n".join(L) + "\n")

if shutil.which("ccx"):
    r = subprocess.run(["ccx", "-i", "frame_brake_2up"], cwd=OUT, capture_output=True, text=True)
else:
    wsl_dir = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "wslpath", "-a", os.path.abspath(OUT).replace("\\", "/")],
                             capture_output=True, text=True).stdout.strip()
    r = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "-e", "bash", "-c", f"cd '{wsl_dir}' && ccx -i frame_brake_2up"],
                       capture_output=True, text=True)
print("\n".join(r.stdout.strip().splitlines()[-3:]))

txt = open(os.path.join(OUT, "frame_brake_2up.dat")).read()
dsec = txt.split("displacements")[1].split("stresses")[0]
U_cc = np.zeros_like(U_py)
for line in dsec.splitlines():
    p = line.split()
    if len(p) == 4 and p[0].isdigit():
        U_cc[int(p[0]) - 1] = [float(v) for v in p[1:]]
ssec = txt.split("stresses")[1]
vm = []
for line in ssec.splitlines():
    p = line.split()
    if len(p) == 8 and p[0].isdigit():
        sxx, syy, szz, sxy, sxz, syz = map(float, p[2:])
        vm.append(np.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2)
                          + 3 * (sxy**2 + sxz**2 + syz**2)))
vm = np.array(vm)
nmain = len(fm.nodes())
up, uc = U_py[:nmain], U_cc[:nmain]
mag_p, mag_c = np.linalg.norm(up, axis=1), np.linalg.norm(uc, axis=1)
corr = np.corrcoef(up.ravel(), uc.ravel())[0, 1]
idx = {n: fr.idx[n] for n in ("HT", "HB", "S", "U1_L", "R3_L")}
res = dict(nsub=NSUB, decel_g=d, max_disp_py_mm=mag_p.max() * 1e3, max_disp_ccx_mm=mag_c.max() * 1e3,
           disp_correlation=corr,
           nodes={n: dict(py_mm=(U_py[i] * 1e3).tolist(), ccx_mm=(U_cc[i] * 1e3).tolist()) for n, i in idx.items()},
           max_vm_py_MPa=o["vm"].max() / 1e6, max_vm_ccx_intpt_MPa=vm.max() / 1e6)
json.dump(res, open(os.path.join(HERE, "..", "results", f"ccx_crosscheck_n{NSUB}.json"), "w"), indent=1)
print(f"max |u|: python {res['max_disp_py_mm']:.4f} mm, ccx {res['max_disp_ccx_mm']:.4f} mm "
      f"({(res['max_disp_ccx_mm']/res['max_disp_py_mm']-1)*100:+.1f}%), correlation {corr:.4f}")
for n, v in res["nodes"].items():
    print(f"  {n:5s} py {np.round(v['py_mm'], 4)}  ccx {np.round(v['ccx_mm'], 4)}")
print(f"max von Mises: python {res['max_vm_py_MPa']:.1f} MPa (outer fibre, element ends), "
      f"ccx {res['max_vm_ccx_intpt_MPa']:.1f} MPa (integration points, inside the wall)")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(up.ravel() * 1e3, uc.ravel() * 1e3, "o", ms=3)
lim = np.abs(up).max() * 1e3 * 1.1; ax[0].plot([-lim, lim], [-lim, lim], "k--", lw=.8)
ax[0].set_xlabel("Python beam FE displacement [mm]"); ax[0].set_ylabel("CalculiX displacement [mm]")
ax[0].set_title(f"Joint displacements (all components), r = {corr:.4f}"); ax[0].grid(alpha=.3)
ax[1].bar(["Python", "CalculiX"], [res["max_disp_py_mm"], res["max_disp_ccx_mm"]], color=["C0", "C1"])
ax[1].set_ylabel("max |u| [mm]"); ax[1].set_title("Max displacement, braking 2-up"); ax[1].grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "figures", "ccx_crosscheck.png"), dpi=150); plt.close(fig)
