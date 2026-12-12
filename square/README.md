# Two-dimensional square spin lattices without SOC

Use one magnetic basis atom per chemical cell, a=b and orthogonal axes.
The spin pattern, exchange displacements and scalar feedback modes are planar.
Each spin remains a three-component unit vector. Preserve the electronic c
vector, ligand heights, grid and k-point integration along z. An electrostatic
boundary condition for an isolated sheet requires a matching external solver.
The low-level PeriodicBasis type retains support for multisite data checks.
The older two-site examples are regression fixtures outside the CLI scope.

## Inspect a material and plan the calculation

```sh
MAT=examples/square/LaNiO2.json
"$ANSATZ_PYTHON" -B -m square "$MAT" bonds
"$ANSATZ_PYTHON" -B -m square "$MAT" inspect /external/cases/T*/scf.in
"$ANSATZ_PYTHON" -B -m square "$MAT" prepare /external/primitive/scf.in \
  examples/square/planar_case.json --pseudo-dir /external/pseudo \
  --output /external/new_case/scf.in
```

- `lattice_A` contains three row vectors in Å. `atoms` lists element and
  fractional position in the parent cell. All indices are zero-based.
  `magnetic` lists the basis atoms carrying the ordered spin directions.
  Optional `classes` assigns one label per atom to separate chemically
  identical sites with different environments or orbital definitions.
  Keep all ligand atoms. Bond equivalence includes allowed basis permutations
  and fractional translations. Only operations preserving the full decorated
  basis are used. The assumed axis set distinguishes c even if a equals c.
- `hubbard` must be explicit. Use [] for no U, or one object per correlated
  magnetic atom as in [LaNiO₂](../examples/square/LaNiO2.json).
  Use an ortho-atomic Dudarev shell with positive Ueff in eV, or an empty
  list to disable U. Site-indexed U is retained internally. All translated
  copies of the single magnetic site have the same value. Changing U requires
  matched DFT labels and a fresh model.
- `cutoff_A` sets the exchange analysis radius. Only `in_plane=true` is
  supported. A 2×2 integer supercell matrix M with positive determinant is
  extended to diag(M,1). An equivalent 3×3 matrix is accepted. The direct
  lattice is `diag(M,1) @ lattice_A`. For the ordering of `spins`, iterate
  `Cell(crystal, rows).reps` then `crystal.magnetic`. The translation
  representatives follow breadth-first visits in the positive x, y, z
  directions. `inspect` reorders QE inputs and reports target directions,
  QE atom indices and design rank. Use measured directions for DFT analysis.
- QE input requires `noncolin=.true.`, SOC off, crystal coordinates, and
  either ibrav 6 with A and C or celldm, or ibrav 0 with vectors in Å.
  Supply a primitive template with positive magnetic starts and an unshifted,
  commensurate automatic k mesh. `prepare` requires the project's directional
  constraint extension. It assigns separate constrained species, folds k
  weights, preserves template cutoffs and electronic solver settings and
  refuses to overwrite a file. Avoid fixed nbnd, grid overrides and other
  indexed settings in the template. The optional common dense/smooth
  `primitive_fft` requires ecutrho = 4 ecutwfc. Check generated inputs
  against the intended QE build, pseudopotentials and convergence targets.

## Fit and assemble from external data

The reference routines are independent of the legacy LaNiO₂ binary format.
They expose numerical operations for a material adapter. The legacy QE label
reader, native RVR cache and complete-energy batch driver still implement the
registered LaNiO₂ workflow. They cannot take an arbitrary material JSON.

1. Prepare `square.model.Sample` records on the same crystal, scalar gauge,
   projection basis and orbital order. For each site provide local scalar
   and vector expansion coefficients [tile, feature] and [tile, feature, 3],
   moment lengths and, for +U, complex Hermitian occupations with all up
   orbitals followed by all down orbitals. Local orbital bases must be real.
   Keep the input and output occupations distinct. Record
   `square.fields.spatial_id(crystal, grid, patches)` when exporting local
   coefficients and pass it as the last field of each Sample. This SHA-256
   covers the basis atom order, primitive grid, nodes, windows and ordered
   scalar and magnetic spatial columns. Training rejects mixed spatial IDs.
2. Each new model requires a complete fit of all applicable outputs.
   `refit(train, stencils, cubic=..., quartic=..., penalties=...)` gives
   manual control. Stencils are keyed by the sole magnetic atom index.
   Entries have the form [atom, dx, dy, 0]. The penalties apply to
   `length`, `v`, `B` and, for +U, `N`. Fit length from unit-direction
   pair products averaged over site operations preserving the stencil.
   Multiply every spin by its predicted length **before** constructing v,
   B and complex N descriptors, both in training and prediction. No DFT
   moments are requested at prediction time. The spin-vector basis is
   rotationally covariant. Full spatial covariance of orbital and field
   tables still requires material-specific validation.
3. `prediction = model.predict(cell, spins)` carries the spatial identity
   recorded at fit time. `field, mean = prediction.fields(grid, patches)`
   verifies the tables before reconstruction. Nodes are signed grid offsets
   from the primitive tile origin. `model.model_id` hashes the predictor
   recipe, geometry, spatial ID and fitted weights. Record the training data
   and version name separately. An identical predictor can result from a
   fresh fit. The low-level `deposit` requires `expected_spatial_id` from the
   coefficient producer. Only unlabelled historical coefficients can be
   read explicitly with `legacy=True`. Computing a new expected ID from an
   untrusted table at read time defeats this check.
4. `square.electronic.assemble` returns H and S at one k point given a bare
   H0, sampled supercell Wannier functions including sqrt(dV), a real
   [grid point, 4] potential in eV, spin-major projectors and N input.
   Use the same grid ordering for wavefunctions and field. The explicit
   absolute scalar offset multiplies S. Solve the generalized eigenproblem
   externally and determine occupations at the common fixed electron number.
   Use `readout` for active-space contributions and sum with k weights.
   Add the matched complementary space, evaluate the density functional
   and pass integrated components in eV and N output to `complete_energy`.
   A coherent choice of smearing, functional, reference energy and gauge
   is required.

## Select a model or fix it manually

`square.selection.select_and_refit` takes a list of fixed spatial
`Expansion(name, patches, samples)` candidates. Use the same training case
order for all expansions. Provide precomputed local coefficient labels for
each fixed expansion. Candidate bases and transforms must be independent of
the validation labels. Reserve a separate test set before this step.

```python
from square.selection import select_and_refit

model, report = select_and_refit(
    expansions, groups=training_groups, grid=grid, targets=common_fields,
    radii_A=radii, degrees=[(2, 1), (2, 3), (4, 1), (4, 3)],
    penalties=penalty_options, scales=error_scales)
best = report["candidates"][report["winner"]]
```

The program builds full in-plane neighbour shells. Each group is held out
once. Both fit stages are rerun inside each fold. Compare reconstructed
fields on a common grid [tile, point, 4] in eV with the mean scalar removed.
Specify a positive error scale for each fitted output, in its own units.
The score averages scaled mean-square errors equally over outputs and
groups. Degrees specify the highest scalar and vector order. The selected
configuration is refitted on all training cases. Reported scores measure
model selection performance. Use independent data for the final accuracy
assessment.

## Evaluate directly or with scalar feedback

`square.feedback.evaluate(prediction, grid, patches, solve, feedback="off")`
calls the electronic backend once. For `feedback="longwave"`, supply
`cutoff_inv_A`, `mixing`, `tolerance_eV` and `max_steps`. The callback
`solve(field_eV, N_input)` must return a `Response` with complete energy
and, when active, a target scalar potential [tile, point] in eV in the
same gauge. Recompute electronic states and the common chemical potential
at fixed electron count on every call. Preserve the model scalar offset
in the backend. Never use a precomputed density for a new field.

The reference loop uses linear mixing of the real in-plane projection.
Only nonzero conjugate pairs are updated. B, input N and lengths remain
fixed. The convergence residual is the projected real-space RMS before
mixing. An empty mode set gives the direct result. Nonconvergence raises
an error. This driver requires an external solver and functional. It does
not implement a specific material's screened Hartree preconditioner.

## Analyse exchange data

```sh
"$ANSATZ_PYTHON" -B -m square "$MAT" mapping /external/energy_cases.json
"$ANSATZ_PYTHON" -B -m square "$MAT" dlm /external/flip_pairs.json
"$ANSATZ_PYTHON" -B -m square "$MAT" force /external/frozen_pairs.json
"$ANSATZ_PYTHON" -B -m unittest discover -s tests -p test_square.py
```

Use one material, model, energy definition and feedback setting per table.
Each file is a JSON list. Each result row must carry the following nonempty
string fields in addition to the method-specific columns below.

| Field | Producer and scope |
|---|---|
| crystal_id | `Crystal.identity` of the common parent structure and Hubbard definition |
| model_id | Numerical predictor ID bound to the fitted weights |
| basis_id | Producer ID of the shared Wannier basis, projector convention, grid, bare background and complement |
| settings_id | Producer ID of the shared energy protocol, including gauge, integration policy, smearing, feedback, convergence and energy definition |

DLM rows also carry `reference_identity`, a JSON object with these four
fields taken from the reference result. Force rows also require a common
`reference_id` for the frozen state and perturbation convention. Use the same
parent basis and integration policy IDs across compatible folded supercells.
Keep cell and k-specific hashes in the per-case calculation manifest.
The analysis checks the declared IDs for agreement. The electronic data
producer must verify the underlying files and convergence.

Use `--legacy` only for a wholly unlabelled archived table. Its output is
marked `legacy_unverified`. Partial or conflicting identities are rejected.
From Python, call `square.exchange.analyse` or `square.exchange.frozen_pairs`
with the same inputs and optional `legacy=True`. Design-only checks need
no numerical result identities.

The output ordering follows `bonds`. J is in meV
per undirected bond for unit spins, positive for antiferromagnetic coupling.
Members are [atom i, atom j, dx, dy, dz] with the translation applied to j.
Self-images and periodic multiplicities are retained.

| Command | Required fields in each row | Reduction |
|---|---|---|
| mapping | rows, spins, group, energy_eV | Divide cell totals by magnetic site count and remove one intercept per comparable group. |
| dlm | rows, spins, reference_spins, energy_eV, reference_energy_eV | Subtract the reference from a single-site reversal in the same cell, with no intercept. |
| force | pair, spin_product, K_theta_meV | Supply both directions of each bond with collinear sign product ±1 and mixed angle curvature about the same transverse axis. The code reports mean J and spread. |

Omit energies from the entire mapping or DLM table to inspect singular values
and null directions. The fit rejects rank deficiency. Curvatures must be
computed by an external frozen-potential calculation. If magnetic order breaks
bond equivalence, inspect directed values before interpreting the mean.
