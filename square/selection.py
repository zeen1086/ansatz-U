"""Grouped selection on common field labels. No electronic-structure calls."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .fields import spatial_id
from .geometry import Crystal, check
from .model import refit, Unrepresentable


@dataclass
class Expansion:
    """A fixed spatial basis and matched coefficient labels in case order."""
    name: str
    patches: dict
    samples: list


def stencil(crystal, radius_A):
    """Complete in-plane coordination shells respecting actual site actions."""
    check(isinstance(crystal, Crystal) and np.isfinite(radius_A) and radius_A >= 0,
          "require a square layer and nonnegative radius")
    site, = crystal.magnetic
    a = np.linalg.norm(crystal.lattice[0])
    m = int(np.ceil(radius_A/a))
    shifts = set()
    for rot, perm, _ in crystal.actions():
        check(perm[site] == site, "site permutation outside square model")
        for i, j in product(range(-m, m+1), repeat=2):
            if np.hypot(i,j)*a <= radius_A + 1.e-10:
                shifts.add(tuple(map(int, [i,j,0] @ rot)))
    order = sorted(shifts, key=lambda t: (sum(k*k for k in t), t))
    return {site: [[site, *t] for t in order]}


def _validate(expansions, groups, grid, targets, scales):
    check(len(expansions) > 0 and len(groups) == len(targets) and len(groups) > 1, "empty design")
    ref = expansions[0].samples
    check(len(ref) == len(groups), "inconsistent case count")
    c = ref[0].cell.crystal
    keys = {"length", "v", "B"} | ({"N"} if c.hubbard else set())
    check(set(scales) == keys and all(np.isfinite(v) and v > 0 for v in scales.values()),
          "provide positive error scales for all active outputs")
    check(len(set(e.name for e in expansions)) == len(expansions), "duplicate expansion name")
    for exp in expansions:
        sid = spatial_id(c, grid, exp.patches)
        check(len(exp.samples) == len(ref), "inconsistent case count")
        for t, base, field in zip(exp.samples, ref, targets):
            check(t.spatial_id == sid and t.cell.crystal.identity == c.identity
                  and np.array_equal(t.cell.rows, base.cell.rows)
                  and np.array_equal(t.spins, base.spins)
                  and np.array_equal(t.lengths, base.lengths)
                  and set(t.occupations) == set(base.occupations)
                  and all(np.array_equal(t.occupations[k], base.occupations[k]) for k in t.occupations),
                  "candidates must represent the same ordered cases")
            check(field.shape == (t.cell.size, int(np.prod(grid)), 4)
                  and np.isrealobj(field) and np.isfinite(field).all(), "bad common field label")
    return c


def _errors(pred, base, field, grid, patches):
    f, _ = pred.fields(grid, patches)
    dv = f[:,:,0] - field[:,:,0]
    err = dict(length=pred.lengths-base.lengths, v=dv-dv.mean(), B=f[:,:,1:]-field[:,:,1:])
    if base.occupations:
        err["N"] = np.stack([pred.occupations[k]-n for k,n in base.occupations.items()])
    return {k: float(np.mean(abs(x)**2)) for k,x in err.items()}


def select_and_refit(expansions, *, groups, grid, targets, radii_A, degrees, penalties, scales):
    """Leave one group out, select by normalized MSE and refit all active outputs.

    Pass training data only. Targets are common physical fields before projection.
    Use fixed, label-independent spatial bases and coefficient transforms here.
    """
    c = _validate(expansions, groups, grid, targets, scales)
    folds = list(dict.fromkeys(groups))
    check(len(folds) > 1, "need at least two independent validation groups")
    reports, best = [], None
    for exp, radius, degree, penalty in product(expansions, radii_A, degrees, penalties):
        check(degree in ((2,1),(2,3),(4,1),(4,3)), "expected (v degree, B degree)")
        kw = dict(stencils=stencil(c, radius), quartic=degree[0] == 4,
                  cubic=degree[1] == 3, penalties=penalty)
        errors = []
        trial = dict(expansion=exp.name, spatial_id=exp.samples[0].spatial_id,
                     radius_A=radius, degrees=degree, penalties=penalty)
        try:
            for held in folds:
                train = [s for s,g in zip(exp.samples, groups) if g != held]
                model = refit(train, **kw)
                rows = [_errors(model.predict(s.cell, s.spins), s, field, grid, exp.patches)
                        for s,g,field in zip(exp.samples,groups,targets) if g == held]
                errors.append({k: float(np.mean([r[k] for r in rows])) for k in scales})
        except Unrepresentable as error:
            reports.append(dict(trial, rejected=str(error)))
            continue
        mse = {k: float(np.mean([r[k] for r in errors])) for k in scales}
        score = float(np.mean([mse[k]/scales[k]**2 for k in scales]))
        check(np.isfinite(score), "nonfinite selection score")
        reports.append(dict(trial, group_mse=errors, mse=mse, score=score))
        if best is None or score < best[0]:
            best = score, len(reports)-1, exp, kw
    check(best is not None, "no viable candidate")
    _, index, winner, options = best
    final = refit(winner.samples, **options)
    return final, dict(winner=index, groups=folds, scales=scales, candidates=reports)
