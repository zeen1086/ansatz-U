"""Isotropic J, unit spins. Positive J favours antiparallel alignment."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .geometry import Cell, check, directions
from .identity import check_records


@dataclass(frozen=True)
class Bonds:
    identity: str
    distance_A: float
    members: tuple   # (basis atom i, basis atom j, primitive x, y, z)


def canonical(i, j, t):
    return min((int(i), int(j), *map(int, t)), (int(j), int(i), *map(int, -t)))


def enumerate_bonds(crystal, cutoff_A, in_plane):
    """Group undirected bonds by space-group action, never by distance alone."""
    check(np.isfinite(cutoff_A) and cutoff_A > 0 and type(in_plane) is bool,
          "require positive cutoff_A and explicit in_plane flag")
    check(not crystal.planar or in_plane, "only in-plane exchange is supported")
    lengths = np.linalg.norm(crystal.lattice, axis=1)
    limits = np.ceil(cutoff_A/lengths).astype(int)
    if crystal.planar:
        limits[2] = 0
    actions = list(crystal.actions())
    seen = set()
    result = []
    for i, j in product(crystal.magnetic, repeat=2):
        for t in product(*(range(-b, b+1) for b in limits)):
            t = np.array(t)
            delta = t + crystal.xyz[j] - crystal.xyz[i]
            if in_plane and abs(delta[2]) > 1e-8:
                continue
            d = np.linalg.norm(delta @ crystal.lattice)
            if d < 1e-8 or d > cutoff_A + 1e-9 or canonical(i, j, t) in seen:
                continue
            orbit = {canonical(perm[i], perm[j], t @ r + shift[j] - shift[i])
                     for r, perm, shift in actions}
            seen.update(orbit)
            result.append(Bonds(crystal.identity, float(d), tuple(sorted(orbit))))
    check(result, "no bonds inside this cutoff")
    return sorted(result, key=lambda group: (round(group.distance_A, 8), group.members))


def correlations(cell, bonds, spins):
    """Cell totals. Preserve all image multiplicities, including self-images."""
    mag = cell.crystal.magnetic
    u = directions(spins, cell.nspin).reshape(cell.size, len(mag), 3)
    out = []
    for group in bonds:
        check(group.identity == cell.crystal.identity, "wrong crystal for bonds")
        value = 0.
        for i, j, *t in group.members:
            targets = [cell.index(x) for x in cell.reps + t]
            value += np.sum(u[:, mag.index(i)] * u[targets, mag.index(j)])
        out.append(value)
    return np.array(out)


def design(corr, sizes=None, groups=None):
    """Mapping uses per-site rows and group intercepts. DLM uses whole-cell differences."""
    a = np.array(corr, float)
    check(a.ndim == 2 and min(a.shape) > 0 and np.isfinite(a).all(), "invalid correlations")
    if sizes is None:
        check(groups is None, "DLM differences have no intercept")
        return a
    n = np.array(sizes, float)
    g = np.asarray(groups)
    check(n.shape == g.shape == (len(a),) and np.all(n > 0) and np.isfinite(n).all(),
          "need a site count and offset group for every configuration")
    a /= n[:, None]
    for label in np.unique(g):
        a[g == label] -= a[g == label].mean(axis=0)
    return a


def diagnose(a, rtol=1e-10):
    _, s, vh = np.linalg.svd(a, full_matrices=len(a) < a.shape[1])
    rank = int(np.count_nonzero(s > rtol * max(1., s[0])))
    return dict(rank=rank, columns=a.shape[1], singular_values=s.tolist(),
                condition=float(s[0]/s[-1]) if rank == a.shape[1] else None,
                null_space=vh[rank:].tolist())


def fit(corr, energies_eV, *, sizes=None, groups=None):
    """Fit cell energies for mapping, or paired flip differences for DLM."""
    a = design(corr, sizes, groups)
    diag = diagnose(a)
    check(diag["rank"] == a.shape[1], f"unidentifiable exchanges: {diag}")
    y = design(np.asarray(energies_eV, float)[:, None]*1000, sizes, groups)[:, 0]
    check(len(y) == len(a), "one energy per row required")
    j = np.linalg.lstsq(a, y, rcond=None)[0]
    return dict(**diag, J_meV=j.tolist(), rms_meV=float(np.mean((y-a @ j)**2)**.5),
                normalization="per flip" if sizes is None else "per magnetic site")


def frozen_pairs(bonds, records, *, legacy=False):
    """Reduce complete directed collinear frozen-potential pair curvatures.

    Angles use a common transverse rotation axis. The two collinear spin
    signs are supplied per pair because the magnetic period may be larger
    than the chemical period used for the bond orbits.
    """
    check(bonds and all(b.identity == bonds[0].identity for b in bonds), "mixed bond crystals")
    identity = check_records(bonds[0].identity, records, "force", legacy)
    values = {}
    for row in records:
        pair = tuple(row["pair"])
        check(len(pair) == 5 and all(type(i) is int for i in pair)
              and pair not in values, "invalid or duplicate directed pair")
        product_sign = row["spin_product"]
        k = row["K_theta_meV"]
        check(product_sign in (-1, 1) and np.isfinite(k), "collinear pair required")
        values[pair] = float(product_sign*k)
    result = []
    for orbit in bonds:
        jj = []
        for i, j, x, y, z in orbit.members:
            for pair in ((i,j,x,y,z),(j,i,-x,-y,-z)):
                check(pair in values, f"missing directed pair {pair}")
                jj.append(values.pop(pair))
        result.append(dict(J_meV=float(np.mean(jj)), spread_meV=float(np.ptp(jj)),
                           count=len(jj), identity=identity))
    check(not values, "unexpected pairs outside declared bond set")
    return result


def analyse(crystal, bonds, records, method, *, legacy=False):
    """Validate identities before fitting. Direction-only design checks need no energies."""
    check(method in ("mapping", "dlm"), "unknown exchange method")
    check(not any("reference_energy_eV" in row and
                  (method != "dlm" or "energy_eV" not in row) for row in records),
          "unexpected or unpaired reference energy")
    counts, values, groups, energies = [], [], [], []
    for row in records:
        cell = Cell(crystal, row["rows"])
        u = directions(row["spins"], cell.nspin)
        x = correlations(cell, bonds, u)
        counts.append(cell.nspin)
        if method == "dlm":
            ref = directions(row["reference_spins"], cell.nspin)
            different = np.linalg.norm(u-ref, axis=1) > 1e-8
            check(different.sum() == 1 and np.linalg.norm(u[different]+ref[different]) < 1e-8,
                  "DLM requires a single reversed site in the same cell")
            x -= correlations(cell, bonds, ref)
            if "energy_eV" in row:
                check("reference_energy_eV" in row, "missing DLM reference energy")
                energies.append(row["energy_eV"] - row["reference_energy_eV"])
        else:
            groups.append(row["group"])
            if "energy_eV" in row:
                energies.append(row["energy_eV"])
        values.append(x)
    kwargs = {} if method == "dlm" else dict(sizes=counts, groups=groups)
    check(len(energies) in (0, len(values)), "partial energy table")
    if energies:
        identity = check_records(crystal.identity, records, method, legacy)
        return dict(fit(values, energies, **kwargs), identity=identity)
    return diagnose(design(values, **kwargs))
