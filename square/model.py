"""Direct no-SOC reference fits from compatible, externally prepared labels.

A stencil is explicit per output site. All outputs are fitted together from
the same training set. No fallback to weights from another site or material.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .geometry import Crystal, check, directions
from .electronic import shells, hermitian
from .fields import deposit
from .identity import digest


@dataclass
class Sample:
    cell: object
    spins: np.ndarray             # canonical unit directions
    lengths: np.ndarray           # positive magnetic moments, in Bohr magnetons
    coefficients: dict            # as in fields.deposit, in a fixed local basis
    occupations: dict             # spin-major complex N, keyed by (translation, atom)
    spatial_id: str               # recorded when the coefficients were produced

    def fields(self, grid, patches):
        return deposit(self.cell, grid, patches, self.coefficients,
                       crystal_id=self.cell.crystal.identity, expected_spatial_id=self.spatial_id)


def gather(cell, u, stencil):
    """Local vectors at [basis atom, dx, dy, dz] relative to each primitive tile."""
    mag = cell.crystal.magnetic
    values = u.reshape(cell.size, len(mag), 3)
    check(len(stencil) > 0, "empty local stencil")
    result = []
    for atom, *shift in stencil:
        check(atom in mag and len(shift) == 3 and all(type(i) is int for i in shift),
              "bad magnetic neighbour")
        check(shift[2] == 0, "magnetic stencil must be in-plane")
        result.append(values[[cell.index(t) for t in cell.reps + shift], mag.index(atom)])
    return np.stack(result, axis=1)


class Unrepresentable(ValueError):
    """A particular candidate failed to represent a required physical output."""


def length_features(u, crystal, stencil):
    """Invariant correlations of unit directions, before moment prediction."""
    i, j = np.triu_indices(u.shape[1], 1)
    # Average pair products over the actual site group. For a manually
    # restricted stencil keep only its stabilizer. Automatic shells are closed.
    site, = crystal.magnetic
    indices = {tuple(entry[1:]): k for k,entry in enumerate(stencil)}
    check(len(indices) == len(stencil), "duplicate magnetic neighbour")
    pairs = np.zeros((len(u), len(i)))
    count = 0
    for r, perm, _ in crystal.actions():
        if perm[site] != site:
            continue
        order = [indices.get(tuple(t @ r)) for t in indices]
        if None in order:
            continue
        v = u[:, order]
        pairs += np.einsum("tpc,tpc->tp", v[:, i], v[:, j])
        count += 1
    check(count > 0, "no symmetry preserves magnetic stencil")
    return np.column_stack([np.ones(len(u)), pairs/count])


def scale_spins(cell, u, stencil, weight):
    raw = gather(cell, u, stencil)
    length = (length_features(raw, cell.crystal, stencil) @ weight)[:, 0]
    if not (np.isfinite(length).all() and (length > 0).all()):
        raise Unrepresentable("invalid predicted moment")
    return length, gather(cell, u * length[:, None], stencil)


def features(x, cubic, correlated, quartic=False):
    # Time reversal even scalars and odd vectors. Shared weights over x,y,z.
    n, k, _ = x.shape
    i, j = np.triu_indices(k, 1)
    dot = np.einsum("tpc,tpc->tp", x[:, i], x[:, j])
    # Local norms carry information even in a single-spin stencil.
    dots = np.column_stack([np.sum(x*x, axis=2), dot])
    even = np.column_stack([np.ones(n), dots])
    vector = x
    if cubic:
        vector = (x[:, :, None, :]*even[:, None, :, None]).reshape(n, -1, 3)
    basis = dict(v=even, B=vector)
    if quartic:
        a, b = np.triu_indices(dots.shape[1])
        basis["v"] = np.column_stack([even, dots[:, a]*dots[:, b]])
    if correlated:
        cross = np.cross(x[:, i], x[:, j])
        odd = np.array([np.sum(x[:, a]*np.cross(x[:, b], x[:, c]), axis=1)
                        for a, b, c in combinations(range(k), 3)]).reshape(-1, n).T
        basis.update(se=even, so=odd, vo=vector, ve=cross)
    return basis


def decompose(n):
    """Pauli coordinates in a real orbital basis, keeping both complex sectors."""
    m = n.shape[-1]//2
    uu, ud, du, dd = n[:, :m, :m], n[:, :m, m:], n[:, m:, :m], n[:, m:, m:]
    scalar = ((uu+dd)/2).reshape(len(n), -1)
    vec = (np.stack([ud+du, 1j*(ud-du), uu-dd], axis=-1)/2).reshape(len(n), -1, 3)
    return dict(se=scalar.real, so=scalar.imag, vo=vec.real, ve=vec.imag)


def compose(y, size):
    s = size//2
    a = (y["se"]+1j*y["so"]).reshape(-1, s, s)
    x, b, z = (y["vo"]+1j*y["ve"]).reshape(-1, s, s, 3).transpose(3, 0, 1, 2)
    return np.block([[a+z, x-1j*b], [x+1j*b, a-z]])


def channels(a):
    return a.transpose(0, 2, 1).reshape(len(a)*3, a.shape[1]) if a.ndim == 3 else a


def ridge(a, y, penalty):
    check(np.isfinite(penalty) and penalty >= 0, "bad ridge penalty")
    a, y = channels(a), channels(y)
    check(a.ndim == y.ndim == 2 and len(a) == len(y) and np.isrealobj(y)
          and np.isfinite(y).all(), "bad fit targets")
    if a.shape[1] == 0:
        if np.max(abs(y)) >= 1e-10:
            raise Unrepresentable("stencil cannot represent this occupation sector")
        return np.zeros((0, y.shape[1]))
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    inv = np.divide(s, s*s+penalty, out=np.zeros_like(s), where=s > s.max()*1e-12)
    return ((vt.T*inv) @ u.T) @ y


@dataclass
class DirectFit:
    crystal_id: str
    stencils: dict
    cubic: bool
    weights: dict
    spatial_id: str
    quartic: bool

    @property
    def model_id(self):
        """Numerical identity of the predictor, independent of model version names."""
        meta = ["square.moment_scaled.v1", self.crystal_id, self.spatial_id,
                self.cubic, self.quartic, self.stencils]
        arrays = (([i, key], self.weights[i][key]) for i in sorted(self.weights)
                  for key in sorted(self.weights[i]))
        return digest(meta, arrays)

    def predict(self, cell, spins):
        check(isinstance(cell.crystal, Crystal) and cell.crystal.identity == self.crystal_id,
              "model/crystal mismatch")
        u = directions(spins, cell.nspin)
        site, = cell.crystal.magnetic
        weights = self.weights[site]
        lengths, x = scale_spins(cell, u, self.stencils[site], weights["length"])
        basis = features(x, self.cubic, bool(cell.crystal.hubbard), self.quartic)
        y = {}
        for name, a in basis.items():
            w = weights[name]
            y[name] = a @ w if a.ndim == 2 else np.einsum("tpc,po->toc", a, w)
        coefficients = {site: (y["v"], y["B"])}
        occupations = {}
        if cell.crystal.hubbard:
            size = shells(cell)[0, site][0]
            for t, n in enumerate(compose(y, size)):
                hermitian(n, size)
                occupations[t, site] = n
        return Sample(cell, u, lengths.ravel(), coefficients, occupations, self.spatial_id)


def refit(samples, stencils, *, cubic, penalties, quartic=False):
    """Fit lengths on unit directions, then v, B and N on predicted moments."""
    check(len(samples) and type(cubic) is bool, "need training data and a vector degree choice")
    c = samples[0].cell.crystal
    check(isinstance(c, Crystal) and type(quartic) is bool, "require a 2D square model")
    spatial = samples[0].spatial_id
    check(isinstance(spatial, str) and spatial.strip() and
          all(item.spatial_id == spatial for item in samples), "incompatible spatial labels")
    check(set(stencils) == set(c.magnetic), "provide a stencil per magnetic basis atom")
    stencils = {site: tuple(map(tuple, rows)) for site, rows in stencils.items()}
    for item in samples:
        cell = item.cell
        check(isinstance(cell.crystal, Crystal) and cell.crystal.identity == c.identity
              and set(item.coefficients) == set(c.magnetic)
              and set(item.occupations) == set(shells(cell)), "incompatible training sample")
        directions(item.spins, cell.nspin)
        check(item.lengths.shape == (cell.nspin,) and np.isfinite(item.lengths).all()
              and np.all(item.lengths > 0),
              "bad moment label")
        for key, (size, _) in shells(cell).items():
            hermitian(item.occupations[key], size)
    site, = c.magnetic
    stencil = stencils[site]
    raw = [gather(t.cell, np.asarray(t.spins), stencil) for t in samples]
    length = ridge(length_features(np.concatenate(raw), c, stencil),
                   np.concatenate([t.lengths for t in samples])[:, None], penalties["length"])
    xs, ys = [], []
    for item in samples:
        n = item.cell.size
        _, scaled = scale_spins(item.cell, np.asarray(item.spins), stencil, length)
        xs.append(scaled)
        v, b = item.coefficients[site]
        check(v.ndim == 2 and b.ndim == 3 and b.shape[-1] == 3 and len(v) == len(b) == n,
              "coefficient shapes must match translation count")
        y = dict(v=v, B=b)
        if c.hubbard:
            y.update(decompose(np.stack([item.occupations[t, site] for t in range(n)])))
        ys.append(y)
    basis = features(np.concatenate(xs), cubic, bool(c.hubbard), quartic)
    w = {name: ridge(a, np.concatenate([y[name] for y in ys]),
                     penalties[name if name in ("v", "B") else "N"])
         for name, a in basis.items()}
    w["length"] = length
    return DirectFit(c.identity, stencils, cubic, {site: w}, spatial, quartic)
