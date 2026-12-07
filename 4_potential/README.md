# Run SCF preparation, label extraction and fitting

Run every command from the repository root. Paths are relative to it:

```text
../work/base/scf.in   your base SCF input
../work/pseudo/       pseudopotentials
../qe-7.6/            QE 7.6, built with the project's magnetic modifications
../work/...           everything this page writes
```

Use Python 3.11+ with NumPy/SciPy. The supported labels are the registered
four-Ni, noncollinear, no-SOC PBE LaNiO₂ cell with ortho-atomic U=1 eV.

## 1. Generate and run magnetic SCFs

```sh
python3 4_potential/generate_configs.py \
  --scf ../work/base/scf.in --pseudo-dir ../work/pseudo --seed 0 \
  --output ../work/cases
```

Run each generated `scf.in` in its own case directory with your usual QE
launcher. For one single-process case, `fm`:

```sh
(cd ../work/cases/fm && ../../../qe-7.6/bin/pw.x -in scf.in > scf.out)
```

Repeat for the other cases in `../work/cases/`. Continue only with converged
SCFs; keep each complete `scf.out` and the `tmp/*.save` directory.

## 2. Build the label exporter

```sh
make -C ../qe-7.6/PP/src -f "$PWD/4_potential/Makefile.labels" \
  BUILD="$PWD/../work/label-build"
```

`make -C` changes directory, so these two paths are written from the current
directory. Extraction runs on one MPI rank and does not need wavefunctions.

## 3. Extract each converged case

The save directory must contain `data-file-schema.xml`, `charge-density.dat`
and `occup.txt`. For case `fm`:

```sh
python3 4_potential/extract_labels.py \
  --save ../work/cases/fm/tmp/*.save \
  --scf-output ../work/cases/fm/scf.out \
  --executable ../work/label-build/export_labels.x \
  --output ../work/labels/fm
```

Repeat for every converged case, replacing `fm` with the case name.

## 4. Fit

```sh
cp 4_potential/fit.toml ../work/fit.toml
```

In `../work/fit.toml`, list the label directories under `[data].labels` and give
one positive `[data].weights` entry per case. Then run:

```sh
python3 4_potential/fit.py --config ../work/fit.toml --output ../work/fit
```

To continue an interrupted fit, rerun with `--resume`; labels, settings and code
must be unchanged. Exit code 2 means the optimizer did not report success; see
`../work/fit/RESULT.json`.

## 5. Export the fitted model

`../work/fit/RESULT.json` names the fitted model directory under `"bundle"`,
for example `../work/fit/model_000123`. Use that directory in both places:

```sh
python3 local_vfunc.py export \
  --source ../work/fit/model_000123 --code 4_potential/local \
  --structure ../work/fit/model_000123/structure.npz \
  --scalar-offset-eV 0 --output ../work/model
```

Offset 0 keeps the fitted mean-zero scalar gauge. Before combining with an
absolute-energy background, use the physically matched offset instead; the fit
does not determine it.
