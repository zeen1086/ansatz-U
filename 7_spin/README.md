# Calculate Hamiltonians, energies and torques

Run from the repository root with Python 3.11+, NumPy and SciPy. Build the
native programs and prepare the model, RVR and pure H0 background using the
[RVR guide](../6_RVR/README.md). Use `--help` on the Hamiltonian or kz command
to see path overrides.

```sh
make local-rvr
```

## Single Hamiltonian

```sh
python3 local_vfunc.py cal_Hsk
```

The default L=4 case reads `../work/L04_structure.npz`, `../work/kpoints.dat`,
`../work/RVR/B_general` and `../work/basis/pure_H0.au`. It writes per-k
Hamiltonians and `HAMILTONIAN.json` to a new `../work/H_case/`. Add
`--derivative-sites 1 2` for angular derivatives with the default 0.001 rad step.

## Configure the spin runs

Edit [production.json](../examples/7_spin/production.json). Relative paths
in it start at the repository root. Set `model_id` to the ID in the exported
`V_FUNC.json`.

| Setting | Files or directory |
|---|---|
| `python`, `native_build` | Python interpreter and build directory containing `local/cal_Hsk` |
| `interface` | Directory containing the matching `V_func_tmp` |
| `work` | Directory containing `RVR/B_general`, `RVR/PROJECTION.json`, `basis/pure_H0.au` with its JSON record, and `basis/bloch.npy` for complete energy |
| `references` | Matching Wannier package with `data.npz`, `k_*.npz` and `wr_*.npy` |
| `input_root`, `spin_work` | Parent of `inputs/Lxx/structure.npz` and `CASE.json`, and the band results directory |
| `complete_energy.work`, `complete_energy.shared_work` | Complete-energy results and shared caches |
| `complete_energy.reference_run` | Reference with `results/BANDS.npz`, `results/FIELDS.npz` and `inputs/reference_actual/DENSITY.bin` |
| `complete_energy.pseudo_dir`, `complete_energy.native_binary` | Matching La, Ni and O pseudopotentials and the QE adapter |
| `complete_energy.sizes` | Sizes to run from 4, 6 and 8 |

The example `work` is `../work`, where the RVR guide writes. Match the geometry, Wannier basis, Ueff
and scalar gauge across inputs.

## Band free energy and torque

```sh
python3 7_spin/run_material.py spectrum --L 4 --case 1
python3 7_spin/run_material.py torque --L 4 --case 1
```

For L=4 the default mesh is 2×2×8. Run each case in `CASE.json`, then collect:

```sh
python3 7_spin/run_material.py collect --L 4
```

Results go under `spin_work/J/`. Each `TORQUE.json` records `F_eV` and
`torque_eV`. Set the k-point worker counts and BLAS threads to fit the allocation.

For separate kz workers, put the [task list](../examples/7_spin/batch_tasks.json)
in `../work/tasks.json`. Each row is `[L, mesh, inner_step_rad, case_index]`.
The slice for worker N comes from `rvr_slices` key `"N"` when set, otherwise
from `../work/rvr_slices/zN.bin`.

```sh
python3 7_spin/kz_production.py stage --z 0
python3 7_spin/kz_production.py prepare
python3 7_spin/kz_production.py spectrum --z 0
python3 7_spin/kz_production.py spectrum-finish
python3 7_spin/kz_production.py torque --z 0
python3 7_spin/kz_production.py torque-finish
```

Run each line with `--z` for **all eight workers (0–7)**. Run `prepare` once
before starting spectra. Wait for every spectrum worker before
`spectrum-finish`, then start torque workers. Run `torque-finish` once after
all eight finish.

## Complete energy, torque and J12/K4

Band free energy assumes an orthonormal basis. Complete trial-density free
energy includes the overlap metric and fixed reference complement. Choose
the observable before comparing energies or exchange values.

Build the adapter against matching QE 7.6 libraries and Intel compiler flags:

```sh
mkdir -p ../build/qe_adapter
make -C ../qe-7.6/PP/src -f "$PWD/7_spin/Makefile.native" \
  TASK_DIR="$PWD/../build/qe_adapter" native
```

Start eight concurrent workers from one shell or batch job so they share a
run ID. This starts worker 0. Use indices 1 through 7 for the others.

```sh
python3 7_spin/complete_energy.py 0
```

After all workers finish:

```sh
python3 7_spin/complete_readout.py summary
```

J12 uses the cases in `CASE.json`. For K4, set `"curvature": {"sites": [1, 2]}`
inside `complete_energy`. K4 uses `structure.npz` to generate 25 probes for
two native, one-based Ni sites. Optional `inner_step_rad` and `outer_steps_rad`
set the derivative steps. Use three positive outer steps h, 2h and 4h.

Read complete energies in `Lxx/case_XX/ENERGY.json` and results in
`Lxx/RESULT.json`. The summary writes `J12_by_size.csv` or
`Lxx/K4_eV_per_rad2.csv`. K4 is the periodic-supercell curvature in the
two sites' tangent coordinates.

## Restart and check

Stop all previous workers before restarting. Rerun with the same inputs,
code and executables. A new shell or job gets a fresh run ID. Check
`attempts/<ID>/FAILURE.json` and logs if workers wait. Use fresh cache and
result directories when changing inputs, code or curvature settings.

```sh
python3 7_spin/complete_readout.py selfcheck
python3 -B tests/check.py
```

To check density tiling with the actual reference and QE adapter:

```sh
python3 7_spin/native_input.py check
```

This also reads `reference_actual_ENERGY.dat` and `reference_actual_TRUE.bin`
from `reference_run/results/native/`. It creates a new `native_check/` under
`complete_energy.shared_work`.
