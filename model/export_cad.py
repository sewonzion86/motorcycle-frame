import os, json
import numpy as np
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__))
CAD = os.path.join(HERE, "..", "cad"); ANS = os.path.join(HERE, "..", "ansys")
os.makedirs(CAD, exist_ok=True); os.makedirs(ANS, exist_ok=True)
fr0 = bike.build(1)
nd = fm.nodes(); mem = fm.members()

with open(os.path.join(CAD, "members.csv"), "w") as f:
    f.write("node_a,node_b,section,group,OD_mm,wall_mm,length_mm,xa,ya,za,xb,yb,zb\n")
    for a, b, s, g in mem:
        D, t = fm.SECTIONS[s]; pa, pb = nd[a], nd[b]
        f.write(f"{a},{b},{s},{g},{D*1e3:.1f},{t*1e3:.1f},{np.linalg.norm(pb-pa)*1e3:.1f},"
                + ",".join(f"{v*1e3:.1f}" for v in np.r_[pa, pb]) + "\n")

sw = lambda p: (p[0], p[2], -p[1])
lines = ["' Svartpilen-401-class trellis frame centrelines (own representative model).",
         "' Tools > Macro > New, paste, run. Creates one 3D sketch per tube size;",
         "' then Insert > Weldments > Structural Member (ISO pipe or custom profile) per sketch.",
         "Dim swApp As Object", "Dim Part As Object", "Dim sm As Object", "",
         "Sub main()", "Set swApp = Application.SldWorks",
         "Set Part = swApp.NewDocument(swApp.GetUserPreferenceStringValue(8), 0, 0, 0)",
         "Set sm = Part.SketchManager", "sm.AddToDB = True"]
for s in fm.SECTIONS:
    sel = [(a, b) for a, b, ss, g in mem if ss == s]
    if not sel:
        continue
    D, t = fm.SECTIONS[s]
    lines += ["", f"' ---- {s}: OD {D*1e3:.0f} x {t*1e3:.1f} mm, {len(sel)} members",
              "sm.Insert3DSketch True"]
    for a, b in sel:
        pa, pb = sw(nd[a]), sw(nd[b])
        lines.append("sm.CreateLine " + ", ".join(f"{v:.5f}" for v in (*pa, *pb)))
    lines += ["sm.Insert3DSketch True",
              f"Part.FeatureByPositionReverse(0).Name = \"SK_{s}_{D*1e3:.0f}x{t*1e3:.1f}\""]
lines += ["sm.AddToDB = False", "Part.ViewZoomtofit2", "End Sub"]
open(os.path.join(CAD, "svartpilen_frame_sketch.swb"), "w").write("\n".join(lines) + "\n")

def tube_tris(pa, pb, r, n=16):
    ax = pb - pa; ax /= np.linalg.norm(ax)
    ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    ang = np.linspace(0, 2 * np.pi, n + 1)
    ring = [r * (np.cos(t) * e1 + np.sin(t) * e2) for t in ang]
    tris = []
    for k in range(n):
        a0, a1 = pa + ring[k], pa + ring[k + 1]; b0, b1 = pb + ring[k], pb + ring[k + 1]
        tris += [(a0, a1, b1), (a0, b1, b0), (pa, a1, a0), (pb, b0, b1)]
    return tris
with open(os.path.join(CAD, "svartpilen_frame.stl"), "w") as f:
    f.write("solid frame\n")
    for a, b, s, g in mem:
        for t in tube_tris(nd[a] * 1e3, nd[b] * 1e3, fm.SECTIONS[s][0] / 2 * 1e3):
            nrm = np.cross(t[1] - t[0], t[2] - t[0]); nn = np.linalg.norm(nrm)
            nrm = nrm / nn if nn > 0 else nrm
            f.write(f" facet normal {nrm[0]:.4e} {nrm[1]:.4e} {nrm[2]:.4e}\n  outer loop\n")
            for v in t:
                f.write(f"   vertex {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
            f.write("  endloop\n endfacet\n")
    f.write("endsolid frame\n")

hc = json.load(open(os.path.join(HERE, "..", "handcalc", "handcalc_results.json")))
FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]
fr = bike.build(4)
d = hc["braking_cases_g"]["2up+luggage"]
ext, _ = bike.braking_ext(fr, FULL, d)
o = bike.run(fr, FULL, ext)
keys = list(fm.SECTIONS)
L = ["/BATCH", "/TITLE,Trellis frame - hard braking 2-up %.2f g (cross-check of Python beam FE)" % d,
     "/PREP7", "ET,1,BEAM188", "KEYOPT,1,3,2      ! quadratic shape along length",
     f"MP,EX,1,{fm.MAT['E']:.6e}", f"MP,PRXY,1,{fm.MAT['nu']}", f"MP,DENS,1,{fm.MAT['rho']}"]
for k, s in enumerate(keys, 1):
    D, t = fm.SECTIONS[s]
    L += [f"SECTYPE,{k},BEAM,CTUBE,{s}", f"SECDATA,{(D/2-t)*1e0:.6f},{D/2:.6f},24"]
for i, x in enumerate(fr.X, 1):
    L.append(f"N,{i},{x[0]:.6f},{x[1]:.6f},{x[2]:.6f}")
L.append(f"N,{fr.n+1},0,0,10      ! orientation node (global +z)")
for (i, j, s) in fr.el:
    L += [f"SECNUM,{keys.index(s)+1}", f"E,{i+1},{j+1},{fr.n+1}"]
L.append("FINISH"); L.append("/SOLU")
Fn = o["F"].reshape(-1, 6)
for i in range(fr.n):
    for c, lab in enumerate(("FX", "FY", "FZ")):
        if abs(Fn[i, c]) > 1e-9:
            L.append(f"F,{i+1},{lab},{Fn[i, c]:.6f}")
for dof in bike.fixed_dofs(fr):
    L.append(f"D,{dof//6+1},{['UX','UY','UZ','ROTX','ROTY','ROTZ'][dof%6]},0")
U = o["U"].reshape(-1, 6)
ht, hb, s_ = fr.idx["HT"] + 1, fr.idx["HB"] + 1, fr.idx["S"] + 1
L += ["SOLVE", "FINISH", "/POST1", "SET,LAST",
      "/COM, ==== compare with Python beam FE (results/results.json) ====",
      f"/COM, Python: UX(HT)={U[ht-1,0]*1e3:.4f} mm  UZ(HT)={U[ht-1,2]*1e3:.4f} mm  "
      f"UX(HB)={U[hb-1,0]*1e3:.4f} mm  UX(S)={U[s_-1,0]*1e3:.4f} mm  UZ(S)={U[s_-1,2]*1e3:.4f} mm",
      f"/COM, Python: max von Mises {o['vm'].max()/1e6:.2f} MPa (tube: |N|/A + M/S, torsion incl.)",
      f"PRNSOL,U,COMP", f"*GET,uxht,NODE,{ht},U,X", f"*GET,uzht,NODE,{ht},U,Z",
      f"*GET,uxs,NODE,{s_},U,X", f"*GET,uzs,NODE,{s_},U,Z",
      "ETABLE,SMAXI,SMISC,31", "ETABLE,SMAXJ,SMISC,36",
      "ESORT,ETAB,SMAXI,0,1", "*GET,smx,SORT,,MAX",
      "/COM, ANSYS results:", "*STATUS,uxht", "*STATUS,uzht", "*STATUS,uxs", "*STATUS,uzs",
      "*STATUS,smx", "/COM, (SMISC 31 = max combined direct stress at node I; von Mises not",
      "/COM,  identical - compare displacements first, then stresses within a few %)", "FINISH"]
open(os.path.join(ANS, "frame_brake_2up.inp"), "w").write("\n".join(L) + "\n")
print("wrote cad/members.csv, cad/svartpilen_frame_sketch.swb, cad/svartpilen_frame.stl, "
      "ansys/frame_brake_2up.inp")
print(f"python ref: UX(HT)={U[ht-1,0]*1e3:.4f} UZ(HT)={U[ht-1,2]*1e3:.4f} mm, max vm {o['vm'].max()/1e6:.2f} MPa")
