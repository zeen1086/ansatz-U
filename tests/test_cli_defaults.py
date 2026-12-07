"""The short commands must dispatch with the same paths and numbers as the long forms."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import local_vfunc

ROOT = Path(local_vfunc.__file__).resolve().parent
WORK = ROOT.parent/'work'
sys.path.insert(0, str(ROOT/'7_spin'))
import kz_production


class CliDefaultTests(unittest.TestCase):
    def local_call(self, function, *args):
        with TemporaryDirectory() as cwd, chdir(cwd), patch.object(sys, 'argv', ['local_vfunc.py', *args]), redirect_stdout(StringIO()), \
                patch.object(local_vfunc, function, return_value={}) as run:
            local_vfunc.main()
        return run.call_args.args

    def test_rvr_and_hamiltonian_paths(self):
        config = import_module('7_spin.common')
        self.assertEqual(self.local_call('export_background', 'export-background'),
                         (WORK/'DFT_only/primitive.bin', WORK/'basis/pure_H0.au'))
        for command, function, extra, paths in [
            ('prepare-projection', 'prepare_projection', ['--grid-weight', '1', '--kz', '0', '.125'],
             dict(model=Path('/custom/models/V_func_tmp'), wan_dir=WORK/'wan', translations=WORK/'weighted_translations.dat',
                  background=WORK/'basis/pure_H0.au', output=WORK/'RVR')),
            ('cal_Hsk', 'hamiltonian', [], dict(model=Path('/custom/models/V_func_tmp'), structure=WORK/'L04_structure.npz',
                 output=WORK/'H_case', rvr=WORK/'RVR/B_general', background=WORK/'basis/pure_H0.au',
                 kpoints=WORK/'kpoints.dat', binary=Path('/custom/build/local/cal_Hsk'))),
        ]:
            with self.subTest(command=command):
                flags = [arg for key, path in paths.items() for arg in ('--'+key.replace('_','-'), str(path))]
                with patch.object(config, 'INTERFACE', Path('/custom/models')), patch.object(config, 'BUILD', Path('/custom/build')):
                    short, = self.local_call(function, command, *extra)
                explicit, = self.local_call(function, command, *extra, *flags)
                self.assertEqual(vars(short), vars(explicit))

    def test_frozen_export_and_fit_export(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.local_call('export', 'export', '--frozen-v1')
        with patch.object(import_module('7_spin.common'), 'INTERFACE', Path('/custom/models')):
            frozen = self.local_call('export', 'export', '--frozen-v1', '--scalar-offset-eV=-7.187822007469299')
        self.assertEqual(frozen, (WORK/'frozen_V1/result/final', ROOT/'4_potential/local', WORK/'L02_structure.npz',
                                  Path('/custom/models/V_func_tmp'), -7.187822007469299))
        with patch.object(Path, 'read_text', return_value='{"bundle":"result/final"}'):
            fitted = self.local_call('export', 'export')
        source = WORK/'fit/result/final'
        self.assertEqual(fitted, (source, ROOT/'4_potential/local', source/'structure.npz', WORK/'model', 0.0))

    def test_kz_paths_and_slice_overrides(self):
        kz = kz_production
        with patch.object(kz, 'compute_node'), patch.object(kz, 'binding'), patch.object(kz, 'check_regression'), \
                patch.object(kz, 'stage_slice', return_value={}) as stage, redirect_stdout(StringIO()):
            for slices, flags, expected in [
                ({}, [], WORK/'rvr_slices/z3.bin'),
                ({'3': '/custom/slice'}, [], Path('/custom/slice')),
                ({'3': '/custom/slice'}, ['--rvr', 'my-slice'], Path('my-slice')),
            ]:
                with patch.dict(kz.CONFIG, rvr_slices=slices), patch.object(sys, 'argv', ['kz', 'stage', '--z', '3', *flags]):
                    kz.main()
                stage.assert_called_with(kz.FULL_RVR, expected, 3)
            for flags, expected in [([], WORK/'tasks.json'), (['--tasks','my-tasks'], Path('my-tasks'))]:
                with patch.object(sys, 'argv', ['kz', 'prepare', *flags]), patch.object(kz, 'read', return_value=[]) as read:
                    kz.main()
                read.assert_called_once_with(expected)
