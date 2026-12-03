"""Virial stress of a periodic configuration under an eam/alloy (setfl) potential, without LAMMPS.

Gives the same numbers as LAMMPS ``compute pressure NULL virial`` (no kinetic part), returned as
stress = -pressure in GPa, order xx yy zz xy xz yz.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

EV_PER_A3_TO_GPA = 160.21766208


class EAM:
    def __init__(self, path):
        with open(path) as f:
            lines = f.readlines()
        head = lines[3].split()
        self.elements = head[1:1 + int(head[0])]
        nrho, drho, nr, dr, cut = lines[4].split()
        nrho, nr, drho, dr, self.cutoff = int(nrho), int(nr), float(drho), float(dr), float(cut)
        values = " ".join(lines[5:]).split()      # numbers, plus the lattice name of each element
        r, rho = np.arange(nr) * dr, np.arange(nrho) * drho
        pos, self.embed, self.density = 0, [], []
        for _ in self.elements:
            pos += 4                                   # atomic number, mass, lattice constant, lattice
            self.embed.append(CubicSpline(rho, np.array(values[pos:pos + nrho], float)))
            pos += nrho
            self.density.append(CubicSpline(r, np.array(values[pos:pos + nr], float)))
            pos += nr
        self.rphi = {}
        for i in range(len(self.elements)):
            for j in range(i + 1):
                self.rphi[i, j] = self.rphi[j, i] = CubicSpline(r, np.array(values[pos:pos + nr], float))   # r * phi(r)
                pos += nr

    def stress(self, positions, cell, types):
        """positions (N, 3); cell (3, 3), rows are the lattice vectors; types (N,), 0-based element index."""
        inv = np.linalg.inv(cell)
        frac = (positions @ inv) % 1.0
        n = len(positions)
        reps = [int(np.ceil(self.cutoff * np.linalg.norm(inv[:, k]))) for k in range(3)]
        shifts = np.array([(a, b, c) for a in range(-reps[0], reps[0] + 1)
                           for b in range(-reps[1], reps[1] + 1) for c in range(-reps[2], reps[2] + 1)])
        images = (frac[None] + shifts[:, None]).reshape(-1, 3) @ cell
        home = frac @ cell
        neighbours = cKDTree(images).query_ball_point(home, self.cutoff)
        i = np.repeat(np.arange(n), [len(p) for p in neighbours])
        k = np.concatenate([np.asarray(p, int) for p in neighbours])
        j = np.tile(np.arange(n), len(shifts))[k]
        d = images[k] - home[i]
        r = np.linalg.norm(d, axis=1)
        keep = r > 1e-8
        i, j, d, r = i[keep], j[keep], d[keep], r[keep]
        ti, tj = types[i], types[j]

        f_j, df_j = np.zeros_like(r), np.zeros_like(r)
        for e in range(len(self.elements)):
            m = tj == e
            f_j[m], df_j[m] = self.density[e](r[m]), self.density[e](r[m], 1)
        rho = np.bincount(i, weights=f_j, minlength=n)
        dF = np.zeros(n)
        for e in range(len(self.elements)):
            m = types == e
            dF[m] = self.embed[e](rho[m], 1)
        dphi = np.zeros_like(r)
        for a in range(len(self.elements)):
            for b in range(len(self.elements)):
                m = (ti == a) & (tj == b)
                if m.any():
                    s, rr = self.rphi[a, b], r[m]
                    dphi[m] = (s(rr, 1) - s(rr) / rr) / rr

        # every bond appears once from each end: half the pair term, and the embedding term of the centre atom
        dE = 0.5 * dphi + dF[i] * df_j
        w = -(dE / r)[:, None] * d
        virial = np.array([(d[:, a] * w[:, b]).sum() for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))])
        return -virial / abs(np.linalg.det(cell)) * EV_PER_A3_TO_GPA
