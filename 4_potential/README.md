# Prepare SCFs, extract labels and fit a model

Run these commands from the repository root with Python 3.11+, NumPy and SciPy.
Each command's `--help` shows the options for overriding its paths.
The workflow uses the four-Ni, noncollinear, no-SOC PBE LaNiO₂ cell with
ortho-atomic U = 1 eV and the project's modified QE 7.6 in `../qe-7.6/`.

## Generate and run the cases

Put the base input in `../work/base/scf.in`. Put pseudopotentials in
`../work/pseudo/` or set `pseudo_dir` in the base input if that directory is absent.

```sh
python3 4_potential/generate_configs.py
```

Run each generated input in its case directory. For example, to run `fm`:

```sh
(cd ../work/cases/fm && ../../../qe-7.6/bin/pw.x -in scf.in > scf.out)
```

Keep the complete `scf.out` and one `tmp/*.save` directory per case, including
`data-file-schema.xml`, `charge-density.dat` and `occup.txt`.

## Build the exporter and extract labels

```sh
make -C ../qe-7.6/PP/src -f "$PWD/4_potential/Makefile.labels" \
  BUILD="$PWD/../work/label-build"
```

Extract a named case into `../work/labels/fm`:

```sh
python3 4_potential/extract_labels.py fm
```

Or extract all converged cases that have no labels yet:

```sh
python3 4_potential/extract_labels.py --all
```

## Fit and export

```sh
python3 4_potential/fit.py
```

If `../work/fit.toml` is missing, the command creates it and exits with code 1.
Edit `[data].labels` and set one positive `[data].weights` entry per case, then
rerun. Use `--resume` for an interrupted fit with the same labels, settings and
code. Exit code 2 means the optimizer reported failure. See `../work/fit/RESULT.json`.

```sh
python3 local_vfunc.py export
```

Export reads the bundle named in `RESULT.json` and writes `../work/model`.
The default 0 eV scalar offset keeps the fitted cell mean at zero. An
absolute-energy background needs a physically matched offset.
