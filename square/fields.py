"""Local scalar/vector field tables on arbitrary registered periodic cells."""
from dataclasses import dataclass

import numpy as np

from .geometry import check
from .identity import digest


@dataclass(frozen=True)
class Patch:
    """One basis site's nodes and window, relative to its primitive-cell origin."""
    nodes: np.ndarray              # signed integer triplets in primitive FFT grid steps
    weight: np.ndarray             # per-node partition weights
    scalar: np.ndarray             # node x scalar feature
    magnetic: np.ndarray           # node x vector feature


def spatial_id(crystal, grid, patches):
    """Bind primitive grid, atom order, windows and spatial coefficient columns."""
    grid = np.asarray(grid)
    check(grid.shape == (3,) and grid.dtype.kind in "iu" and np.all(grid > 0), "bad grid")
    check(set(patches) == set(crystal.magnetic), "missing or extra spatial table")
    meta = ["square.spatial.v1", crystal.identity, grid.tolist(), "x-fastest"]
    arrays = (([i, key], getattr(patches[i], key)) for i in crystal.magnetic
              for key in ("nodes", "weight", "scalar", "magnetic"))
    return digest(meta, arrays)


def deposit(cell, grid, patches, coefficients, *, crystal_id, expected_spatial_id=None,
            legacy=False):
    """Sum translated windows. Return zero-mean v, B (eV) and removed mean (eV).

    Field indexing is [translation, primitive grid with x fastest, v/Bx/By/Bz].
    Each dictionary is keyed by the basis atom, allowing different local frames,
    grid supports and feature counts on the different basis sites.
    """
    check(crystal_id == cell.crystal.identity, "field/crystal mismatch")
    if legacy:
        check(expected_spatial_id is None, "cannot bypass a declared spatial identity")
    else:
        check(expected_spatial_id and expected_spatial_id == spatial_id(cell.crystal, grid, patches),
              "spatial table identity missing or mismatched")
    grid = np.asarray(grid)
    check(grid.shape == (3,) and grid.dtype.kind in "iu" and np.all(grid > 0), "bad grid")
    check(set(patches) == set(coefficients) == set(cell.crystal.magnetic),
          "require a field table and coefficient pair per magnetic basis site")
    field = np.zeros((cell.size, int(np.prod(grid)), 4))
    for site, patch in patches.items():
        nodes = np.asarray(patch.nodes)
        check(nodes.ndim == 2 and len(nodes) and nodes.shape[1] == 3
              and nodes.dtype.kind in "iu", "bad FFT offsets")
        v, b = coefficients[site]
        weight, scalar, magnetic, v, b = map(np.asarray,
                                              (patch.weight, patch.scalar, patch.magnetic, v, b))
        check(weight.shape == (len(nodes),) and scalar.ndim == magnetic.ndim == 2
              and len(scalar) == len(magnetic) == len(nodes)
              and v.shape == (cell.size, scalar.shape[1])
              and b.shape == (cell.size, magnetic.shape[1], 3), "inconsistent v/B shapes")
        check(all(np.isrealobj(a) and np.isfinite(a).all()
                  for a in (v, b, scalar, magnetic, weight)), "non-real or nonfinite fields")
        shifts, inverse = np.unique(nodes // grid, axis=0, return_inverse=True)
        offsets = np.ravel_multi_index((nodes % grid).T, grid, order="F")
        for i, t in enumerate(cell.reps):
            dest = np.array([cell.index(t+r) for r in shifts])[inverse.reshape(-1)]
            local = np.column_stack((scalar @ v[i], magnetic @ b[i]))
            np.add.at(field, (dest, offsets), local * weight[:, None])
    mean = float(field[:, :, 0].mean())
    field[:, :, 0] -= mean
    return field, mean
