import csv
import math
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
E, G, DENSITY, YIELD = 210e9, 210e9 / 2.6, 7850.0, 355e6


def tubes(path=ROOT / "cad" / "members.csv"):
    out = []
    for r in csv.DictReader(open(path)):
        a, b = (np.array([float(r[k + e]) for k in "xyz"]) / 1000 for e in "ab")
        out.append({"a": r["node_a"], "b": r["node_b"], "group": r["group"], "section": r["section"], "od": float(r["OD_mm"]) / 1000, "wall": float(r["wall_mm"]) / 1000, "pa": a, "pb": b})
    return out


def section(od, wall):
    r, i = od / 2, od / 2 - wall
    inertia = math.pi * (r ** 4 - i ** 4) / 4
    return math.pi * (r ** 2 - i ** 2), inertia, 2 * inertia, r


def mesh(members, pieces=4):
    index, points, elements = {}, [], []

    def node(key, p):
        if key not in index:
            index[key] = len(points)
            points.append(p)
        return index[key]

    for m in members:
        node(m["a"], m["pa"])
        node(m["b"], m["pb"])
    for k, m in enumerate(members):
        chain = [index[m["a"]]] + [node((k, j), m["pa"] + (m["pb"] - m["pa"]) * j / pieces) for j in range(1, pieces)] + [index[m["b"]]]
        elements += [(i, j, k) for i, j in zip(chain, chain[1:])]
    return np.array(points), elements, index


def axes(p, q):
    x = (q - p) / np.linalg.norm(q - p)
    up = np.array([1.0, 0, 0]) if abs(x[2]) > 0.9 else np.array([0, 0, 1.0])
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    return np.array([x, y, np.cross(x, y)])


def beam(length, area, inertia, polar):
    k = np.zeros((12, 12))
    ea, gj, ei = E * area / length, G * polar / length, E * inertia
    for i, j, v in ((0, 6, ea), (3, 9, gj)):
        k[[i, j], [i, j]] += v
        k[[i, j], [j, i]] -= v
    for v, r, s in ((1, 5, 1), (2, 4, -1)):
        d = [v, r, v + 6, r + 6]
        k[np.ix_(d, d)] += ei / length ** 3 * np.array([
            [12, 6 * s * length, -12, 6 * s * length],
            [6 * s * length, 4 * length ** 2, -6 * s * length, 2 * length ** 2],
            [-12, -6 * s * length, 12, -6 * s * length],
            [6 * s * length, 2 * length ** 2, -6 * s * length, 4 * length ** 2]])
    return k


class Frame:
    def __init__(self, members=None, pieces=4):
        self.members = members or tubes()
        self.points, self.elements, self.index = mesh(self.members, pieces)
        rows, cols, vals, self.parts = [], [], [], []
        for i, j, k in self.elements:
            m = self.members[k]
            length = np.linalg.norm(self.points[j] - self.points[i])
            area, inertia, polar, radius = section(m["od"], m["wall"])
            t = np.kron(np.eye(4), axes(self.points[i], self.points[j]))
            local = beam(length, area, inertia, polar)
            dof = np.r_[6 * i:6 * i + 6, 6 * j:6 * j + 6]
            rows.append(np.repeat(dof, 12))
            cols.append(np.tile(dof, 12))
            vals.append((t.T @ local @ t).ravel())
            self.parts.append((dof, local @ t, area, inertia, polar, radius))
        n = 6 * len(self.points)
        self.stiffness = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()

    def mass(self):
        return sum(DENSITY * section(m["od"], m["wall"])[0] * np.linalg.norm(m["pb"] - m["pa"]) for m in self.members)

    def solve(self, loads, held):
        n = self.stiffness.shape[0]
        free = np.setdiff1d(np.arange(n), held)
        u = np.zeros(n)
        u[free] = splu(self.stiffness[free][:, free]).solve(loads[free])
        return u, self.stiffness @ u - loads

    def stress(self, u):
        out = np.zeros((len(self.elements), 2))
        for e, (dof, matrix, area, inertia, polar, radius) in enumerate(self.parts):
            f = matrix @ u[dof]
            for end in (0, 1):
                axial, twist, my, mz = f[6 * end], f[6 * end + 3], f[6 * end + 4], f[6 * end + 5]
                normal = abs(axial) / area + math.hypot(my, mz) * radius / inertia
                out[e, end] = math.sqrt(normal ** 2 + 3 * (twist * radius / polar) ** 2)
        return out

    def dof(self, node, direction):
        return 6 * self.index[node] + direction


def deck(path=ROOT / "calculix" / "frame_brake_2up.inp"):
    block, points, loads, held = None, {}, [], []
    for line in open(path):
        line = line.strip()
        if line.startswith("*"):
            block = line.split(",")[0]
        elif block == "*NODE":
            n, *p = line.split(",")
            points[int(n)] = np.array([float(x) for x in p])
        elif block == "*CLOAD":
            n, d, f = line.split(",")
            loads.append((int(n), int(d) - 1, float(f)))
        elif block == "*BOUNDARY":
            n, first, last, _ = line.split(",")
            held += [(int(n), d - 1) for d in range(int(first), int(last) + 1)]
    return points, loads, held


def braking(pieces=4):
    frame = Frame(pieces=pieces)
    points, loads, held = deck()
    vector = np.zeros(frame.stiffness.shape[0])
    tree = {tuple(np.round(p, 5)): i for i, p in enumerate(frame.points)}
    find = lambda n: tree.get(tuple(np.round(points[n], 5)), int(np.argmin(np.linalg.norm(frame.points - points[n], axis=1))))
    for n, d, f in loads:
        vector[6 * find(n) + d] += f
    return frame, vector, np.array([6 * find(n) + d for n, d in held])


if __name__ == "__main__":
    frame, loads, held = braking()
    moved, _ = frame.solve(loads, held)
    stress = frame.stress(moved).max()
    travel = np.linalg.norm(moved.reshape(-1, 6)[:, :3], axis=1).max()
    print(f"{len(frame.members)} tubes, {frame.mass():.2f} kg")
    print(f"highest stress {stress / 1e6:.1f} MPa, safety factor {YIELD / stress:.2f}, largest displacement {1000 * travel:.4f} mm")
