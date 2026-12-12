"""Dense per-k reference for supplied Wannier data, with no frozen V1 dimensions."""
from importlib import import_module

import numpy as np

from .geometry import check

grid_ops = import_module("7_spin.density_map")


def adjoint(a):
    return a.conj().T


def hermitian(a, size):
    check(a.shape == (size, size) and np.isfinite(a).all()
          and np.allclose(a, adjoint(a), atol=1e-9, rtol=0), "invalid Hermitian block")


def shells(cell):
    """Keys are (translation index, basis atom). N rows are spin-major."""
    sizes = {}
    for t in range(cell.size):
        for site, (orb, u) in cell.crystal.hubbard.items():
            sizes[t, site] = (2*(2*"spdf".index(orb[1])+1), u)
    return sizes


def hubbard(cell, occupations):
    expected = shells(cell)
    check(set(expected) == set(occupations), "occupation/shell mismatch")
    energy, potentials = 0., {}
    for key, (size, u) in expected.items():
        n = np.asarray(occupations[key])
        hermitian(n, size)
        energy += .5*u*np.trace(n - n @ n).real
        potentials[key] = u*(.5*np.eye(size)-n)
    return float(energy), potentials


def assemble(cell, wave, h0, field, projectors, n_input, *, offset_eV):
    """Grid values absorb sqrt(dV) in wave. h0 excludes all local fields and U.

    Spin-interleaved Wannier columns, spin-major projector rows. Return H and S
    for a generalized eigenproblem. No implicit smearing or orbital ordering.
    """
    check(wave.ndim == 2 and wave.shape[1] > 0 and wave.shape[1] % cell.size == 0
          and np.isfinite(wave).all(), "invalid supercell wave")
    dim = 2*wave.shape[1]
    hermitian(h0, dim)
    check(field.shape == (len(wave), 4) and np.isrealobj(field) and np.isfinite(field).all()
          and np.isfinite(offset_eV), "invalid field/gauge")
    s = adjoint(wave) @ wave
    check(np.linalg.eigvalsh(s).min() > 1e-12, "singular overlap")
    overlap = np.kron(s, np.eye(2))
    h = h0 + grid_ops.project(wave, field) + offset_eV*overlap
    _, vu = hubbard(cell, n_input)
    check(set(projectors) == set(vu), "wrong Hubbard projectors")
    for key, potential in vu.items():
        a = projectors[key]
        check(a.shape == (len(potential), dim), "projector shape mismatch")
        h += adjoint(a) @ potential @ a
    hermitian(h, dim)
    return h, overlap


def readout(cell, wave, h0, projectors, density_matrix):
    """One k contribution, before k weights and complementary-space addition."""
    dim = 2*wave.shape[1]
    hermitian(density_matrix, dim)
    hermitian(h0, dim)
    expected = shells(cell)
    check(set(projectors) == set(expected), "wrong output projectors")
    n = {}
    for key, a in projectors.items():
        size, _ = expected[key]
        check(a.shape == (size, dim), "output projector shape mismatch")
        n[key] = a @ density_matrix @ adjoint(a)
        hermitian(n[key], size)
    rho = grid_ops.density(wave, density_matrix)
    bare = np.sum(density_matrix*h0.T).real
    return rho, n, float(bare)


def complete_energy(cell, n_output, *, Fband, Eband, bare, EH, Exc, Exc_core, ion):
    """Complete trial free energy in eV per cell, for externally integrated terms.

    bare includes any required excluded-space bare contribution. Exc includes
    the core. Always supply output occupations with the complement included.
    """
    eu, _ = hubbard(cell, n_output)
    terms = dict(Fband=Fband, minus_Eband=-Eband, bare=bare, EH=EH,
                 Exc=Exc, minus_Exc_core=-Exc_core, ion=ion, EU=eu)
    check(all(np.isrealobj(x) and np.ndim(x) == 0 and np.isfinite(x) for x in terms.values()),
          "bad energy component")
    return float(sum(terms.values())), terms
