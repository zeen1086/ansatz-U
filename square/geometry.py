"""Rows are direct lattice vectors. Atom and site indices start at zero."""
from collections import deque
from itertools import product
import hashlib
import json

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def integer_rows(rows):
    a = np.asarray(rows, float)
    check(a.shape == (3, 3) and np.isfinite(a).all() and np.array_equal(a, a.round()),
          "expected three integer supercell rows")
    check(np.linalg.det(a) > 0.5, "need a right-handed nonsingular supercell")
    return a.astype(int)


def directions(u, n):
    u = np.asarray(u, float)
    check(u.shape == (n, 3) and np.allclose(np.linalg.norm(u, axis=1), 1, rtol=0, atol=1e-8),
          f"expected {n} unit spin directions")
    return u


def nearest(x):
    return x - np.rint(x)


class PeriodicBasis:
    """Low-level basis for QE registration and multisite matrix tests."""

    planar = False

    def __init__(self, spec):
        check(spec["soc"] is False, "SOC is unsupported")
        self.lattice = np.array(spec["lattice_A"], float)
        check(self.lattice.shape == (3, 3) and np.isfinite(self.lattice).all()
              and np.linalg.det(self.lattice) > 0, "invalid lattice")
        gram = self.lattice @ self.lattice.T
        check(np.allclose(gram, np.diag([gram[0, 0], gram[0, 0], gram[2, 2]]),
                          rtol=1e-8, atol=1e-8), "require a=b and orthogonal a,b,c")
        atoms = spec["atoms"]
        self.xyz = np.array([r[1:] for r in atoms], float)
        self.elements = [r[0] for r in atoms]
        check(self.xyz.shape == (len(atoms), 3) and np.isfinite(self.xyz).all()
              and all(isinstance(e, str) and e for e in self.elements), "bad basis")
        self.xyz %= 1
        for i, x in enumerate(self.xyz):
            check(not np.any(np.max(abs(nearest(self.xyz[:i] - x)), axis=1) < 1e-7),
                  "duplicate basis position")
        self.magnetic = list(spec["magnetic"])
        check(self.magnetic and len(set(self.magnetic)) == len(self.magnetic)
              and all(type(i) is int and 0 <= i < len(atoms) for i in self.magnetic),
              "invalid magnetic atom indices")
        tags = spec.get("classes", self.elements)
        check(len(tags) == len(atoms) and all(isinstance(t, str) for t in tags),
              "need one site class per basis atom")
        self.hubbard = {}
        for h in spec["hubbard"]:
            i, shell, u = h["atom"], h["shell"], h["U_eV"]
            check(type(i) is int and i in self.magnetic and i not in self.hubbard
                  and len(shell) == 2 and shell[0].isdigit() and shell[1] in "spdf"
                  and np.isfinite(u) and u > 0, "bad or duplicate magnetic Hubbard shell")
            self.hubbard[i] = (shell, float(u))
        self.kind = [(e, tags[i], i in self.magnetic, self.hubbard.get(i))
                     for i, e in enumerate(self.elements)]
        self.identity = hashlib.sha256(json.dumps(
            [self.lattice.tolist(), self.xyz.tolist(), self.kind, self.magnetic],
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def actions(self):
        """Keep only signed tetragonal operations mapping *every* atom and class.

        Return row action, basis permutation and lattice shift per atom.
        Fractional translations can interchange magnetic sites.
        """
        for swap, sx, sy, sz in product([0, 1], [-1, 1], [-1, 1], [-1, 1]):
            r = np.diag([sx, sy, sz])[[swap, 1-swap, 2]]
            for k, kind in enumerate(self.kind):
                if kind != self.kind[0]:
                    continue
                y = (self.xyz - self.xyz[0]) @ r + self.xyz[k]
                delta = y[:, None, :] - self.xyz[None, :, :]
                match = np.max(abs(nearest(delta)), axis=2) < 1e-7
                if not (np.all(match.sum(0) == 1) and np.all(match.sum(1) == 1)):
                    continue
                perm = match.argmax(1)
                if all(self.kind[i] == self.kind[j] for i, j in enumerate(perm)):
                    yield r, perm, np.rint(y - self.xyz[perm]).astype(int)


class Crystal(PeriodicBasis):
    """One magnetic site per chemical cell, with planar spin periodicity."""

    planar = True

    def __init__(self, spec):
        super().__init__(spec)
        check(len(self.magnetic) == 1, "2D square model requires one magnetic atom per parent cell")
        check(spec.get("in_plane", True) is True, "only in-plane exchange is supported")


class Cell:
    """Exact translation classes modulo the row lattice of a supercell."""

    def __init__(self, crystal, rows):
        self.crystal = crystal
        if crystal.planar and np.shape(rows) == (2, 2):
            rows = np.pad(np.asarray(rows), ((0, 1), (0, 1)))
            rows[2, 2] = 1
        self.rows = integer_rows(rows)
        if crystal.planar:
            check(np.array_equal(self.rows[2], [0, 0, 1]) and not self.rows[:2, 2].any(),
                  "use an in-plane supercell with unmodified c vector")
        self.lattice = self.rows @ crystal.lattice
        self.size = round(np.linalg.det(self.rows))
        self.adj = np.rint(np.linalg.inv(self.rows) * self.size).astype(int)
        check(np.array_equal(self.rows @ self.adj, self.size*np.eye(3)), "bad integer inverse")
        self._index = {}
        reps = []
        queue = deque([np.zeros(3, int)])
        steps = np.eye(3, dtype=int)
        while queue:
            t = queue.popleft()
            key = self.key(t)
            if key not in self._index:
                self._index[key] = len(reps)
                reps.append(t)
                queue.extend(t + steps)
        check(len(reps) == self.size, "wrong number of translations")
        self.reps = np.array(reps)
        self.nspin = self.size * len(crystal.magnetic)

    def key(self, t):
        return tuple((t @ self.adj) % self.size)

    def index(self, t):
        return self._index[self.key(t)]

    def positions(self):
        x = self.reps[:, None, :] + self.crystal.xyz
        frac = (x.reshape(-1, 3) @ self.adj / self.size) % 1
        frac[abs(frac - 1) < 1e-12] = 0
        return frac

    def register(self, elements, fractional):
        """Input atom order -> canonical cell-major basis. Require a bijection."""
        crystal = self.crystal
        n = len(crystal.xyz)
        x = np.array(fractional, float)
        check(x.shape == (n*self.size, 3) and len(elements) == len(x)
              and np.isfinite(x).all(), "wrong atom count or coordinates")
        mapping = []
        for e, p in zip(elements, x @ self.rows):
            delta = p - crystal.xyz
            hits = np.flatnonzero(np.max(abs(nearest(delta)), axis=1) < 1e-7)
            check(len(hits) == 1 and e == crystal.elements[hits[0]], "atom/basis mismatch")
            i = int(hits[0])
            mapping.append(n*self.index(np.rint(delta[i]).astype(int)) + i)
        check(len(set(mapping)) == len(mapping), "duplicate or missing periodic atom")
        return mapping

    def modes(self, cutoff_inv_A):
        """One representative of each nonzero +/- G pair, in supercell coordinates."""
        check(np.isfinite(cutoff_inv_A) and cutoff_inv_A >= 0, "bad reciprocal cutoff")
        g = 2*np.pi*np.linalg.inv(self.lattice).T
        bounds = np.ceil(cutoff_inv_A*np.linalg.norm(self.lattice, axis=1)/(2*np.pi)).astype(int)
        if self.crystal.planar:
            bounds[2] = 0
        for h in product(*(range(-n, n+1) for n in bounds)):
            if h > (0, 0, 0) and np.linalg.norm(h @ g) <= cutoff_inv_A + 1e-12:
                yield h
