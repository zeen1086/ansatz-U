# Project the frozen V1 model and build a Hamiltonian

Run from the repository root with Python 3.11+, NumPy and SciPy. Programs live
in `../build/` and data in `../work/`. Add `--help` to a command to see its
path overrides.

## Build and export

```sh
make local-rvr
```

If you already have a matching model and pure H0 background, go straight to
projection. To export the registered frozen V1 weights and their DFT background:

```sh
python3 local_vfunc.py export --frozen-v1 --scalar-offset-eV=-7.187822007469299
python3 local_vfunc.py export-background
```

The frozen export reads `../work/frozen_V1/result/final` and the original
four-Ni geometry in `../work/L02_structure.npz`. It writes
`../work/model/V_func_tmp` by default. Use the stated offset only with this
model and background. For a new fit, follow the [fit export](../4_potential/README.md).
The structure NPZ holds `cell` and `positions` in Å, `species` as atomic
numbers, zero-based `ni` indices and unit `spins`.

Export packages the single-response rule `N_single_response_to_v_B` and its
runtime. It accepts coupled V1 weights or saved single-response weights.
Background export reads the DFT-only `../work/DFT_only/primitive.bin` and writes
`../work/basis/pure_H0.au` and its JSON record. Use the same Wannier basis
throughout.

## Prepare and run the projection

Put `wan_1` through `wan_30` in `../work/wan/`. Each file is a little-endian
complex128 stream in Fortran order, shaped `(n_translation, n_grid)` on the
model grid. In `../work/weighted_translations.dat`, put the count on the first
line and one `Rx Ry Rz weight` row per translation.

```sh
python3 local_vfunc.py prepare-projection --grid-weight 1 --kz 0 0.125 0.25 0.375 0.5 0.625 0.75 0.875
../build/local/rvr prepare
../build/local/rvr project
../build/local/rvr combine
```

Weight 1 is for the discretely normalized inputs. Supply the integration
weight for your Wannier functions and the kz values you need. Preparation
creates a new `../work/RVR/` directory and writes `projection.nml`.
The native stages cache the fields, project the rows and merge them into
`B_general`. For a different control file, pass its path after the stage name.

To project only orbital 1, or only its third kz point, use one-based indices:

```sh
../build/local/rvr project 1
../build/local/rvr project 1 3
```

Assign one writer per orbital/kz shard and wait for all shards before combining.
To keep the caches and shards after a successful merge, use:

```sh
../build/local/rvr combine --keep-intermediates
```

To resume, rerun the interrupted stages with the same inputs. Move a rejected
shard aside before retrying. Validation samples the first and last shard
blocks and checks the final header and size. A successful merge prints
`B_GENERAL_COMPLETE`. Keep `B_general`, `PROJECTION.json`, `projection.nml`
and `kz.dat` together.

## Build a single Hamiltonian

Reuse the projection for other L×L×1 cells and spin textures with the same
primitive geometry, model and basis. The kx and ky values may change. Each kz
must be in the projection.

```sh
python3 local_vfunc.py cal_Hsk --derivative-sites 1 2
```

The command reads `../work/L04_structure.npz` and `../work/kpoints.dat`.
The k-point file starts with the count, followed by `kx ky kz weight` rows
whose weights sum to 1. The model directory and native build come from
`interface` and `native_build` in the [spin config](../examples/7_spin/production.json).

Use a new output directory (default `../work/H_case`). It receives
`HAMILTONIAN.json`, one `value.k000001.h`-style matrix per k point, and the
requested derivatives. Matrices are 60L² by 60L² in eV, little-endian complex128
in Fortran order. Derivative sites use native Ni numbering `x*L+y+1`. The
default step about the global y axis is 0.001 rad. Omit `--derivative-sites`
for H alone. Use `--components` for H0/Hv/HB/HU or `--keep-intermediates`
for native inputs and diagnostics.

See the [spin guide](../7_spin/README.md) for energies, torques and batch runs.
