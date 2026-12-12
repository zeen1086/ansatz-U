"""Projected in-plane scalar feedback around a fixed-electron backend."""
from dataclasses import dataclass

import numpy as np

from .geometry import Crystal, check


@dataclass(frozen=True)
class Response:
    """The backend evaluates one complete fixed-number state for this potential."""
    energy_eV: float
    target_v_eV: np.ndarray | None = None


def _harmonics(cell, grid, modes):
    grid = np.asarray(grid)
    check(grid.shape == (3,) and grid.dtype.kind in "iu" and (grid > 0).all(), "invalid FFT grid")
    # Tile-major, then x-fastest, matching fields.deposit.
    xyz = np.indices(tuple(grid)).reshape(3,-1,order="F").T / grid
    q = np.asarray(modes) @ np.linalg.inv(cell.rows).T
    limit = np.abs(q)*2
    check(np.all(limit < grid), "selected mode hits or exceeds the grid Nyquist limit")
    t = (cell.reps[:,None,:]+xyz).reshape(-1,3)
    return np.exp(2j*np.pi*(t @ q.T))


def evaluate(prediction, grid, patches, solve, *, feedback, cutoff_inv_A=None,
             tolerance_eV=None, mixing=None, max_steps=None):
    """Call solve(field_eV, N_input) for every step, including the final one.

    The callback owns k sampling, chemical potential, charge checks, density,
    native functional and energy. Only v is updated. All fields are tile-major.
    """
    cell = prediction.cell
    check(isinstance(cell.crystal, Crystal), "expected 2D magnetic periodicity")
    check(feedback in ("off", "longwave"), "choose off or longwave explicitly")
    field, mean = prediction.fields(grid, patches)
    n_input = {key: n.copy() for key,n in prediction.occupations.items()}
    for n in n_input.values():
        n.setflags(write=False)
    modes = []
    if feedback == "longwave":
        check(cutoff_inv_A is not None, "specify a physical reciprocal cutoff")
        modes = list(cell.modes(cutoff_inv_A))
    if modes:
        check(tolerance_eV is not None and np.isfinite(tolerance_eV) and tolerance_eV > 0
              and mixing is not None and 0 < mixing <= 1
              and type(max_steps) is int and max_steps >= 1, "invalid feedback controls")
        waves = _harmonics(cell, grid, modes)
    history = []
    for step in range(max_steps if modes else 1):
        snapshot = field.copy()
        snapshot.setflags(write=False)
        result = solve(snapshot, n_input.copy())
        check(np.isfinite(result.energy_eV), "backend returned nonfinite energy")
        if modes:
            target = np.asarray(result.target_v_eV)
            check(target.shape == field.shape[:2] and np.isrealobj(target)
                  and np.isfinite(target).all(), "backend must supply a scalar target")
            delta = (target-field[:,:,0]).ravel()
            amplitudes = waves.conj().T @ (delta-delta.mean()) / len(delta)
            correction = 2*(waves @ amplitudes).real
            history.append(float(np.sqrt(np.mean(correction**2))))
            if history[-1] > tolerance_eV:
                field[:,:,0] += mixing * correction.reshape(target.shape)
                continue
        return dict(energy_eV=float(result.energy_eV), feedback=feedback, modes=modes,
                    steps=step+1, rms_eV=history, removed_mean_eV=mean, field_eV=field)
    raise RuntimeError(f"projected scalar feedback did not converge: {history[-1]} eV RMS")
