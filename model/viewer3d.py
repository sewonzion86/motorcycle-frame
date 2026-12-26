import os, json
import numpy as np
import bike, frame_model as fm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
V3 = os.path.join(ROOT, "3d"); os.makedirs(V3, exist_ok=True)
hc = json.load(open(os.path.join(ROOT, "handcalc", "handcalc_results.json")))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
SOLO = [fm.RIDER]; FULL = [fm.RIDER, fm.PILLION, fm.LUGGAGE]
fr = bike.build(4)

def scale(pl, k):
    return [(n, m * k, p, c, a) for (n, m, p, c, a) in pl]

cases = []
def add(name, pl, ext, gravity=True, factor=1.0):
    o = bike.run(fr, pl, ext, gravity)
    cases.append(dict(name=name, U=(o["U"].reshape(-1, 6)[:, :3] * factor).round(9).tolist(),
                      vm=(o["vm"] * factor / 1e6).round(3).tolist()))

gs, gf = hc["braking_cases_g"]["solo"], hc["braking_cases_g"]["2up+luggage"]
add(f"Hard braking 2-up {gf:.2f} g", FULL, bike.braking_ext(fr, FULL, gf)[0])
add(f"Hard braking solo {gs:.2f} g", SOLO, bike.braking_ext(fr, SOLO, gs)[0])
add("Static 2-up + luggage (175 kg)", FULL, bike.braking_ext(fr, FULL, 0)[0])
k = R["max_load"]["k_yield_static"]
add(f"Static at first-yield payload ({k*175:.0f} kg)", scale(FULL, k), bike.braking_ext(fr, scale(FULL, k), 0)[0])
gp = min(p["a_peak_g"] for p in R["crash"]["pulses"])
add(f"Frontal crash {gp:.0f} g quasi-static (linear, >355 = yielded)", SOLO,
    bike.crash_ext(fr, SOLO, 1.0)[0], gravity=False, factor=gp)

rad = [fm.SECTIONS[k][0] / 2 for (_, _, k) in fr.el]
grp = [fr.members[o][3] for o in fr.owner]
data = dict(X=fr.X.round(6).tolist(), el=[[i, j] for i, j, _ in fr.el], r=rad, grp=grp,
            cases=cases, Sy=fm.MAT["Sy"] / 1e6,
            extra=dict(front_axle=fm.FRONT_AXLE.tolist(), rear_axle=fm.REAR_AXLE.tolist(),
                       Rw=fm.R_WHEEL, pivot=fm.PIVOT.tolist(), shockA=fm.SHOCK_LOWER.tolist(),
                       shockS=list(fm.CENTRE["S"]), hb=fm.H_BOT.tolist()))

html = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Trellis frame - 3D FEA viewer</title>
<style>
html,body{margin:0;height:100%;background:#16181d;color:#e8e8e8;font:13px 'Segoe UI',Arial,sans-serif;overflow:hidden}
#ui{position:absolute;top:10px;left:10px;background:rgba(30,33,40,.92);padding:10px 12px;border-radius:8px;max-width:330px}
#ui h3{margin:0 0 6px;font-size:14px} select,input{width:100%} label{display:block;margin-top:7px}
#info{margin-top:8px;font-size:12px;line-height:1.5} #bar{height:12px;border-radius:3px;margin-top:4px;
background:linear-gradient(90deg,#30123b,#4662d7,#36aaf9,#1ae4b6,#72fe5e,#c8ef34,#faba39,#f66b19,#ca2a04,#7a0403)}
#ticks{display:flex;justify-content:space-between;font-size:11px} #hint{position:absolute;bottom:8px;left:10px;font-size:11px;color:#999}
canvas{display:block}
</style></head><body><canvas id="c"></canvas>
<div id="ui"><h3>Svartpilen-401-class trellis frame &middot; FEA</h3>
<label>Load case<select id="case"></select></label>
<label>Deformation scale: <span id="dsv"></span><input id="ds" type="range" min="0" max="400" value="150"></label>
<label><input id="wheels" type="checkbox" checked style="width:auto"> show wheels / fork / swingarm / shock</label>
<label><input id="cap" type="checkbox" style="width:auto"> cap colour scale at yield (355 MPa)</label>
<div id="bar"></div><div id="ticks"><span>0</span><span id="mid"></span><span id="max"></span></div>
<div style="font-size:11px">von Mises [MPa]</div><div id="info"></div></div>
<div id="hint">drag: rotate &middot; shift+drag / right-drag: pan &middot; wheel: zoom &middot; double-click: reset &middot; hover a tube for its stress</div>
<script>
const D = __DATA__;
const cv=document.getElementById('c'), g=cv.getContext('2d');
let W,H; function rs(){W=cv.width=innerWidth*devicePixelRatio;H=cv.height=innerHeight*devicePixelRatio;
cv.style.width=innerWidth+'px';cv.style.height=innerHeight+'px';draw()} addEventListener('resize',rs);
const sel=document.getElementById('case'); D.cases.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.text=c.name;sel.add(o)});
let yaw=-0.75,pitch=0.35,zoom=1,pan=[0,0],hover=-1;
const ctr=[0.55,0,0.55];
const turbo=[[48,18,59],[70,98,215],[54,170,249],[26,228,182],[114,254,94],[200,239,52],[250,186,57],[246,107,25],[202,42,4],[122,4,3]];
function col(t){t=Math.max(0,Math.min(1,t))*(turbo.length-1);const i=Math.min(Math.floor(t),turbo.length-2),f=t-i;
return turbo[i].map((a,k)=>Math.round(a+(turbo[i+1][k]-a)*f))}
function proj(p){let x=p[0]-ctr[0],y=p[1]-ctr[1],z=p[2]-ctr[2];
const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
let x1=x*cy-y*sy,y1=x*sy+y*cy; let y2=y1*cp-z*sp, z2=y1*sp+z*cp;
const s=Math.min(W,H)*0.62*zoom; return [W/2+x1*s+pan[0],H/2-z2*s+pan[1],y2,s]}
function ring(c,r,ax,n){const ref=Math.abs(ax[2])<.9?[0,0,1]:[1,0,0];let e1=cr(ax,ref);e1=nz(e1);const e2=cr(ax,e1),pts=[];
for(let k=0;k<n;k++){const t=2*Math.PI*k/n;pts.push(c.map((v,i)=>v+r*(Math.cos(t)*e1[i]+Math.sin(t)*e2[i])))}return pts}
const cr=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]], nz=a=>{const l=Math.hypot(...a);return a.map(v=>v/l)};
let segs=[];
function draw(){if(!W)return; const C=D.cases[+sel.value], ds=+document.getElementById('ds').value;
document.getElementById('dsv').textContent='x'+ds;
const cap=document.getElementById('cap').checked; const vmax=cap?D.Sy:Math.max(...C.vm);
document.getElementById('max').textContent=vmax.toFixed(0); document.getElementById('mid').textContent=(vmax/2).toFixed(0);
g.fillStyle='#16181d';g.fillRect(0,0,W,H);
const P=D.X.map((x,i)=>x.map((v,k)=>v+ds*C.U[i][k]));
segs=[];
D.el.forEach(([i,j],e)=>{const a=proj(P[i]),b=proj(P[j]);segs.push({e,a,b,z:(a[2]+b[2])/2,w:2*D.r[e]*a[3]})});
// ghost (undeformed)
g.strokeStyle='rgba(160,160,160,.25)';g.lineWidth=1*devicePixelRatio;
D.el.forEach(([i,j])=>{const a=proj(D.X[i]),b=proj(D.X[j]);g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke()});
if(document.getElementById('wheels').checked) extras();
segs.sort((p,q)=>q.z-p.z); g.lineCap='round';
for(const s of segs){const c=col(C.vm[s.e]/vmax);const over=C.vm[s.e]>D.Sy;
 g.strokeStyle=`rgb(${c[0]*.55|0},${c[1]*.55|0},${c[2]*.55|0})`;g.lineWidth=s.w+2*devicePixelRatio;
 g.beginPath();g.moveTo(s.a[0],s.a[1]);g.lineTo(s.b[0],s.b[1]);g.stroke();
 g.strokeStyle=`rgb(${c})`;g.lineWidth=s.w;g.stroke();
 g.strokeStyle='rgba(255,255,255,.35)';g.lineWidth=s.w*.3;g.stroke();
 if(s.e===hover){g.strokeStyle='#fff';g.lineWidth=s.w+5;g.globalAlpha=.5;g.stroke();g.globalAlpha=1}}
const mx=C.vm.indexOf(Math.max(...C.vm)); const umax=Math.max(...C.U.map(u=>Math.hypot(...u)))*1e3;
let h=`<b>max von Mises</b> ${Math.max(...C.vm).toFixed(1)} MPa &middot; <b>FoS</b> ${(D.Sy/Math.max(...C.vm)).toFixed(2)}<br>`+
 `<b>max displacement</b> ${umax.toFixed(3)} mm<br>critical: ${D.grp[mx]} tube near the steering head` ;
if(hover>=0) h+=`<br><span style="color:#ffd27a">hovered tube: ${C.vm[hover].toFixed(1)} MPa (${D.grp[hover]}, &Oslash;${(D.r[hover]*2000).toFixed(0)} mm)</span>`;
document.getElementById('info').innerHTML=h;}
function circle3(c,r,ax,col){const pts=ring(c,r,ax,48).map(proj);g.strokeStyle=col;g.lineWidth=3*devicePixelRatio;
g.beginPath();pts.forEach((p,k)=>k?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.closePath();g.stroke()}
function line3(a,b,col,w){const p=proj(a),q=proj(b);g.strokeStyle=col;g.lineWidth=w*devicePixelRatio;g.beginPath();g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1]);g.stroke()}
function extras(){const E=D.extra;
 circle3(E.front_axle,E.Rw,[0,1,0],'rgba(120,130,150,.6)');circle3(E.rear_axle,E.Rw,[0,1,0],'rgba(120,130,150,.6)');
 circle3(E.front_axle,E.Rw*.6,[0,1,0],'rgba(120,130,150,.3)');circle3(E.rear_axle,E.Rw*.6,[0,1,0],'rgba(120,130,150,.3)');
 for(const s of [-1,1]){line3([E.front_axle[0],s*.09,E.front_axle[2]],[E.hb[0],s*.09,E.hb[2]],'rgba(200,200,210,.7)',7);
  line3([E.rear_axle[0],s*.11,E.rear_axle[2]],[E.pivot[0],s*.11,E.pivot[2]],'rgba(170,170,180,.7)',7)}
 line3(E.shockA,E.shockS,'rgba(220,80,220,.85)',8);}
// interaction
let drag=null;
cv.addEventListener('mousedown',e=>{drag={x:e.clientX,y:e.clientY,b:e.button,s:e.shiftKey}});
addEventListener('mouseup',()=>drag=null); cv.addEventListener('contextmenu',e=>e.preventDefault());
addEventListener('mousemove',e=>{if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
 if(drag.b===2||drag.s){pan[0]+=dx*devicePixelRatio;pan[1]+=dy*devicePixelRatio}else{yaw-=dx*.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.008))}draw();return}
 const mx=e.clientX*devicePixelRatio,my=e.clientY*devicePixelRatio;let best=-1,bd=1e9;
 for(const s of segs){const vx=s.b[0]-s.a[0],vy=s.b[1]-s.a[1];const t=Math.max(0,Math.min(1,((mx-s.a[0])*vx+(my-s.a[1])*vy)/(vx*vx+vy*vy+1e-9)));
  const d=Math.hypot(mx-s.a[0]-t*vx,my-s.a[1]-t*vy);if(d<Math.max(6,s.w/2)&&s.z<bd+1e9&&d<bd){bd=d;best=s.e}}
 if(best!==hover){hover=best;draw()}});
cv.addEventListener('wheel',e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*.001);draw()},{passive:false});
cv.addEventListener('dblclick',()=>{yaw=-.75;pitch=.35;zoom=1;pan=[0,0];draw()});
['case','ds','wheels','cap'].forEach(id=>document.getElementById(id).addEventListener('input',draw));
rs();
</script></body></html>"""
open(os.path.join(V3, "frame_3d_viewer.html"), "w", encoding="utf-8").write(html.replace("__DATA__", json.dumps(data)))

def tube_mesh(n=12):
    P, Q, cell_el = [], [], []
    for e, (i, j, k) in enumerate(fr.el):
        a, b = fr.X[i], fr.X[j]; r = fm.SECTIONS[k][0] / 2
        ax = (b - a) / np.linalg.norm(b - a)
        ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        base = len(P)
        for end, node in ((a, i), (b, j)):
            for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
                P.append((end + r * (np.cos(t) * e1 + np.sin(t) * e2), node))
        for q in range(n):
            q2 = (q + 1) % n
            Q.append((base + q, base + q2, base + n + q2, base + n + q)); cell_el.append(e)
    return P, Q, cell_el
P, Q, cell_el = tube_mesh()
for ci, c in enumerate(cases):
    U = np.array(c["U"]); vm = np.array(c["vm"])
    fn = os.path.join(V3, ["brake2up", "brakesolo", "static2up", "maxload", "crash"][ci] + ".vtk")
    with open(fn, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{c['name']}\nASCII\nDATASET POLYDATA\nPOINTS {len(P)} float\n")
        f.write("\n".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p, _ in P) + "\n")
        f.write(f"POLYGONS {len(Q)} {5*len(Q)}\n" + "\n".join("4 " + " ".join(map(str, q)) for q in Q) + "\n")
        f.write(f"CELL_DATA {len(Q)}\nSCALARS von_Mises_MPa float 1\nLOOKUP_TABLE default\n")
        f.write("\n".join(f"{vm[e]:.3f}" for e in cell_el) + "\n")
        f.write(f"SCALARS FoS float 1\nLOOKUP_TABLE default\n" + "\n".join(f"{min(fm.MAT['Sy']/1e6/max(vm[e],1e-6), 99):.3f}" for e in cell_el) + "\n")
        f.write(f"POINT_DATA {len(P)}\nVECTORS displacement_m float\n")
        f.write("\n".join(f"{U[nd][0]:.6e} {U[nd][1]:.6e} {U[nd][2]:.6e}" for _, nd in P) + "\n")
print("wrote 3d/frame_3d_viewer.html and", len(cases), "ParaView .vtk files")
