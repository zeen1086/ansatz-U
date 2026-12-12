"""Dimension-free no-SOC regressions. No pseudopotentials or solver needed."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from square.geometry import Cell, Crystal, PeriodicBasis
from square.exchange import correlations, enumerate_bonds, fit, frozen_pairs
from square.electronic import assemble, complete_energy, hubbard, readout
from square.fields import Patch, deposit, spatial_id
from square.model import Sample, refit, compose, decompose
from square.qe import register, render, targets, fold
from square.exchange import analyse


def example(name):
    return json.loads((Path(__file__).resolve().parents[1]/f"examples/square/{name}.json").read_text())


def random_spins(rng, n):
    u = rng.normal(size=(n, 3))
    return u/np.linalg.norm(u, axis=1)[:, None]


class SquareTest(unittest.TestCase):
    def setUp(self):
        self.mn = PeriodicBasis(example("MnF2"))
        self.ni = Crystal(example("LaNiO2"))
        self.rng = np.random.default_rng(512)
        self.ids = dict(crystal_id=self.ni.identity, model_id="fit", basis_id="w", settings_id="fixed")

    def test_ligands_and_fractional_translations(self):
        actions = list(self.mn.actions())
        self.assertEqual(len(actions), 16)
        self.assertEqual(sum(p[0] == 0 for _, p, _ in actions), 8)
        b = enumerate_bonds(self.mn, 7, False)
        self.assertEqual([len(g.members) for g in b[:3]], [2, 8, 4])
        self.assertEqual(len(b), 8)
        self.assertAlmostEqual(b[-1].distance_A, b[-2].distance_A)
        self.assertNotEqual(b[-1].members, b[-2].members)
        cell = Cell(self.mn, np.eye(3))
        np.testing.assert_allclose(correlations(cell, b[:3], [[0,0,1], [0,0,-1]]), [2,-8,4])

    def test_site_classes_and_negative_inputs(self):
        spec = example("MnF2")
        spec["classes"] = ["A", "B"] + ["F"]*4
        groups = enumerate_bonds(PeriodicBasis(spec), 3.4, False)
        self.assertEqual(len(groups), 2)
        with self.assertRaises(ValueError):
            Crystal(dict(spec, soc=True))
        spec["lattice_A"][0][0] *= 1.2
        with self.assertRaises(ValueError):
            Crystal(spec)
        with self.assertRaises(ValueError):
            Cell(self.mn, np.diag([2, 1, 0.5]))

    def test_shear_order_and_wrapping(self):
        cell = Cell(self.mn, [[2,0,0], [1,1,0], [1,0,1]])
        order = self.rng.permutation(12)
        names = np.tile(self.mn.elements, 2)[order]
        positions = cell.positions()[order]+self.rng.integers(-3,4,(12,3))
        np.testing.assert_array_equal(cell.register(names, positions), order)
        with self.assertRaises(ValueError):
            cell.register(names, np.zeros_like(positions))
        self.assertEqual(cell.index(np.array([0,0,1])), cell.index(np.array([1,0,0])))
        self.assertEqual(len(fold("12 12 18 0 0 0", cell)), 1296)
        with self.assertRaises(ValueError):
            fold("3 3 3 0 0 0", cell)

    def test_square_mapping_and_modes(self):
        b = enumerate_bonds(self.ni, 11.3, True)
        self.assertEqual([len(x.members) for x in b], [2,2,2,4,2])
        cell = Cell(self.ni, np.diag([6,6,1]))
        cutoff = np.sqrt(2)*2*np.pi/(6*self.ni.lattice[0,0])
        self.assertEqual(list(cell.modes(cutoff)), [(0,1,0),(1,-1,0),(1,0,0),(1,1,0)])
        j = np.array([10., -2., .3, .4, -.5])
        records = []
        for n in range(20):
            u = random_spins(self.rng, cell.nspin)
            x = correlations(cell, b, u)
            records.append(dict(rows=cell.rows, spins=u, energy_eV=x @ j/1000 + n%2, group=n%2, **self.ids))
        np.testing.assert_allclose(analyse(self.ni,b,records,"mapping")["J_meV"], j, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "unidentifiable"):
            analyse(self.ni,b,records[:3],"mapping")
        with self.assertRaises(ValueError):
            fit([[1,1],[1,1]],[1,2])

    def test_dlm_preserves_self_images(self):
        b = enumerate_bonds(self.mn, 5, False)
        cell = Cell(self.mn, np.diag([2,1,1]))
        ref = random_spins(self.rng, cell.nspin)
        flip = ref.copy()
        flip[1] *= -1
        diff = correlations(cell,b,flip)-correlations(cell,b,ref)
        self.assertAlmostEqual(diff[0], 0.)
        ids = dict(self.ids, crystal_id=self.mn.identity)
        record = dict(rows=cell.rows, spins=flip, reference_spins=ref,
                      reference_identity=ids.copy(), **ids,
                      energy_eV=-3+diff[1]*.013, reference_energy_eV=-3.)
        j = analyse(self.mn, b[1:2], [record], "dlm")
        self.assertAlmostEqual(j["J_meV"][0], 13.)
        with self.assertRaisesRegex(ValueError, "DLM reference"):
            bad = dict(record, reference_identity=dict(ids, settings_id="other"))
            analyse(self.mn, b[1:2], [bad], "dlm")
        with self.assertRaises(ValueError):
            analyse(self.mn, b[1:2], [dict(record, spins=-ref)], "dlm")

    def test_qe_roundtrip_explicit_u(self):
        base = """&CONTROL
 calculation='scf'
/
&SYSTEM
 ibrav=6, A=4.874, C=3.299, nat=6, ntyp=2, noncolin=.true.,
 ecutwfc=96, ecutrho=384, starting_magnetization(1)=0.33
/
&ELECTRONS
 conv_thr=1d-9
/
ATOMIC_SPECIES
Mn 54.94 Mn.upf
F 19 F.upf
ATOMIC_POSITIONS crystal
Mn 0 0 0
Mn .5 .5 .5
F .30459 .30459 0
F .69541 .69541 0
F .80459 .19541 .5
F .19541 .80459 .5
K_POINTS automatic
4 4 4 0 0 0
"""
        with tempfile.TemporaryDirectory() as folder:
            for name in ("Mn.upf", "F.upf"):
                (Path(folder)/name).touch()
            cell = Cell(self.mn, [[2,0,0],[0,1,0],[1,0,1]])
            u = random_spins(self.rng,4)
            text = render(cell,base,u,folder,1,[60,60,40])
            self.assertNotIn("HUBBARD",text)
            info = register(self.mn,text)
            np.testing.assert_allclose(targets(info),u,atol=1e-12)
            self.assertEqual(info["base"]["groups"]["SYSTEM"]["nr1"], "240")
            cs = example("MnF2")
            cs["hubbard"] = [dict(atom=i,shell="3d",U_eV=2.25) for i in (0,1)]
            plus = Cell(PeriodicBasis(cs),cell.rows)
            with self.assertRaisesRegex(ValueError, "Hubbard"):
                register(plus.crystal,text)
            text = render(plus,base+"HUBBARD (ortho-atomic)\nU Mn-3d 2.25\n",u,folder,1)
            self.assertEqual(text.count("-3d 2.25"),4)
            with self.assertRaises(ValueError):
                register(self.mn,text)

    def test_force_pairs_require_complete_orbits(self):
        b = enumerate_bonds(self.ni, 4, True)
        rows = [dict(pair=[1,1,x,y,0],spin_product=-1,K_theta_meV=-14.,reference_id="af",**self.ids)
                for x,y in [(0,1),(0,-1),(1,0),(-1,0)]]
        self.assertEqual(frozen_pairs(b,rows)[0]["J_meV"], 14.)
        with self.assertRaises(ValueError):
            frozen_pairs(b,rows[:-1])
        with self.assertRaisesRegex(ValueError, "identities"):
            frozen_pairs(b,[*rows[:-1],dict(rows[-1],reference_id="fm")])

    def test_no_u_fit(self):
        cell = Cell(Crystal(dict(example("LaNiO2"), hubbard=[])), np.diag([2,1,1]))
        samples = []
        for _ in range(8):
            u = random_spins(self.rng,2)
            co = {1:(np.full((2,1),u[0] @ u[1]), u[:,None,:])}
            samples.append(Sample(cell,u,np.ones(2),co,{},"test_basis"))
        m = refit(samples,{1:[[1,0,0,0],[1,1,0,0]]},
                  cubic=False,penalties=dict(length=0.,v=0.,B=0.))
        y = m.predict(cell,-u)
        self.assertEqual(y.occupations,{})
        np.testing.assert_allclose(y.coefficients[1][1],-co[1][1],atol=1e-12)
        np.testing.assert_allclose(y.coefficients[1][0],co[1][0],atol=1e-12)

    def test_field_windows(self):
        cell = Cell(self.mn,np.diag([1,1,2]))
        p = Patch(np.array([[0,0,0],[0,0,-1]]),np.ones(2),np.ones((2,1)),np.ones((2,1)))
        q = Patch(np.array([[0,0,0]]),np.ones(1),np.ones((1,1)),np.ones((1,2)))
        coeff = {0:(np.array([[2],[3]]),np.ones((2,1,3))),
                 1:(np.array([[1],[1]]),np.ones((2,2,3)))}
        sid = spatial_id(self.mn,[1,1,2],{0:p,1:q})
        f, mean = deposit(cell, [1,1,2], {0:p,1:q},coeff,crystal_id=self.mn.identity,
                          expected_spatial_id=sid)
        np.testing.assert_array_equal(f[:,:,0]+mean, [[3,3],[4,2]])
        np.testing.assert_array_equal(f[:,:,1], [[3,1],[3,1]])
        with self.assertRaises(ValueError):
            deposit(cell, [1,1,2], {0:p,1:q},coeff,crystal_id=self.ni.identity)

    def test_metric_gauge_and_trace(self):
        for c in (self.mn,self.ni):
            cell = Cell(c,np.eye(3))
            z = lambda *s: self.rng.normal(size=s)+1j*self.rng.normal(size=s)
            w = z(11,3)/4
            h0 = np.eye(6)
            field = self.rng.normal(size=(11,4))
            proj, occ = {}, {}
            if c.hubbard:
                proj[0,1] = z(10,6)/10
                x = z(10,10)/50
                occ[0,1] = .4*np.eye(10)+x+x.conj().T
            h, s = assemble(cell,w,h0,field,proj,occ,offset_eV=.45)
            d = z(6,3)
            d = d @ d.conj().T
            rho,n,bare = readout(cell,w,h0,proj,d)
            vu = hubbard(cell,occ)[1]
            work = sum(np.trace(n[key] @ v).real for key,v in vu.items())
            self.assertAlmostEqual(rho[:,0].sum(),np.trace(s @ d).real)
            self.assertAlmostEqual(np.trace(d @ (h-.45*s)).real,bare+(field*rho).sum()+work)
            e, terms = complete_energy(cell,n,Fband=1,Eband=2,bare=bare,EH=3,Exc=-4,Exc_core=-1,ion=5)
            self.assertAlmostEqual(e,bare+4+terms["EU"])
            if not c.hubbard:
                self.assertEqual(terms["EU"],0.)
            else:
                with self.assertRaises(ValueError):
                    assemble(cell,w,h0,field,proj,{},offset_eV=0)

    def test_exchange_identity_and_legacy(self):
        bonds = enumerate_bonds(self.ni, 4, True)
        old = [dict(rows=np.diag([2,1,1]),spins=[[0,0,1],[0,0,z]],
                    energy_eV=z*.01, group="pair") for z in (1,-1)]
        with self.assertRaisesRegex(ValueError,"missing result identity"):
            analyse(self.ni,bonds,old,"mapping")
        out = analyse(self.ni,bonds,old,"mapping",legacy=True)
        self.assertEqual(out["identity"]["status"], "legacy_unverified")
        good = [dict(row,**self.ids) for row in old]
        for key in self.ids:
            bad = [good[0],dict(good[1],**{key:"other"})]
            for legacy in (True,False):
                with self.assertRaises(ValueError):
                    analyse(self.ni,bonds,bad,"mapping",legacy=legacy)

    def test_prediction_binds_field_columns(self):
        cell = Cell(self.ni,np.eye(3))
        patch = Patch(np.array([[0,0,0],[1,0,0]]),np.ones(2),np.eye(2),np.ones((2,1)))
        sid = spatial_id(self.ni,[2,1,1],{1:patch})
        args = dict(stencils={1:[[1,0,0,0]]},cubic=False,
                    penalties=dict(length=0.,v=0.,B=0.,N=0.))
        spin = np.array([[1.,0.,0.]])
        sample = Sample(cell,spin,np.ones(1),{1:(np.array([[1.,2.]]),spin[:,None,:])},
                        {(0,1):.5*np.eye(10)},sid)
        fitted = refit([sample],**args)
        prediction = fitted.predict(cell,spin)
        fields,mean = prediction.fields([2,1,1],{1:patch})
        np.testing.assert_allclose(fields[0,:,0]+mean,[1.,2.])
        before = fitted.model_id
        fitted.weights[1]["v"][0,0] += 1.
        self.assertNotEqual(fitted.model_id,before)
        patch.scalar[:] = patch.scalar[:,::-1].copy()
        with self.assertRaisesRegex(ValueError,"spatial table"):
            prediction.fields([2,1,1],{1:patch})
        sample.spatial_id = spatial_id(self.ni,[2,1,1],{1:patch})
        with self.assertRaisesRegex(ValueError,"spatial labels"):
            refit([sample,prediction],**args)

    def test_complex_fit_covariance(self):
        cell = Cell(self.ni, np.diag([3,1,1]))
        stencil={1:[[1,i,0,0] for i in range(3)]}
        samples=[]
        for _ in range(12):
            u = random_spins(self.rng,3)
            lengths = 1 + .15*(u*np.roll(u,-1,axis=0)).sum(1)
            physical = u*lengths[:,None]
            v = (physical*np.roll(physical,-1,axis=0)).sum(1)[:,None]
            b = physical[:,None,:]
            occ = {}
            for i in range(3):
                x = self.rng.normal(size=(10,10))+1j*self.rng.normal(size=(10,10))
                occ[i,1] = .5*np.eye(10)+.01*(x+x.conj().T)
            samples.append(Sample(cell,u,lengths,{1:(v,b)},occ,"test_basis"))
        m = refit(samples,stencil,cubic=True,penalties=dict(length=0.,v=0.,B=0.,N=.01))
        a = m.predict(cell,u)
        np.testing.assert_allclose(a.lengths,samples[-1].lengths,atol=1e-11)
        np.testing.assert_allclose(a.coefficients[1][0],v,atol=1e-11)
        np.testing.assert_allclose(a.coefficients[1][1],b,atol=1e-11)
        r = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        rot = m.predict(cell,u @ r.T)
        rev = m.predict(cell,-u)
        unitary = np.kron(np.diag(np.exp([-.25j*np.pi,.25j*np.pi])),np.eye(5))
        tr = np.kron([[0,1],[-1,0]],np.eye(5))
        for key,n in a.occupations.items():
            np.testing.assert_allclose(compose(decompose(n[None]),10)[0],n,atol=1e-11)
            np.testing.assert_allclose(rot.occupations[key],unitary @ n @ unitary.conj().T,atol=1e-11)
            np.testing.assert_allclose(rev.occupations[key],tr @ n.conj() @ tr.T,atol=1e-11)
        with self.assertRaises(ValueError):
            m.predict(Cell(self.mn, np.eye(3)),u)
