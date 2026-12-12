"""2D magnetic layer, moment scaling, grouped validation and scalar feedback."""
import unittest

import numpy as np

from square.electronic import hubbard, shells
from square.exchange import enumerate_bonds
from square.feedback import Response, evaluate
from square.fields import Patch, spatial_id
from square.geometry import Crystal, Cell, PeriodicBasis
from square.model import Sample, refit
from square.selection import Expansion, select_and_refit, stencil


SPEC = dict(lattice_A=[[1,0,0],[0,1,0],[0,0,18]], atoms=[["X",0,0,0]],
            magnetic=[0], soc=False, hubbard=[])
GRID = [2,1,1]
PENALTY = dict(length=0., v=0., B=0., N=0.)


def tables(factor=1.):
    return {0: Patch(np.array([[0,0,0],[1,0,0]]),np.ones(2),
                     np.array([[1.],[-1.]]), np.array([[1.],[factor]]))}


def labelled(cell, rng, patches):
    spins = rng.normal(size=(cell.size,3))
    spins /= np.linalg.norm(spins, axis=1)[:,None]
    norm = []
    for i,t in enumerate(cell.reps):
        neighbours = [cell.index(t+d) for d in ([1,0,0],[-1,0,0],[0,1,0],[0,-1,0])]
        norm.append(1.4 + .07 * np.sum(spins[neighbours] @ spins[i]))
    length = np.array(norm)
    physical = spins*length[:,None]
    co = {0:(length[:,None]**2,physical[:,None,:])}
    occ = {}
    if cell.crystal.hubbard:
        for t,(x,y,z) in enumerate(physical):
            occ[t,0] = np.eye(2)*.5 + .15*np.array([[z,x-1j*y],[x+1j*y,-z]])
    return Sample(cell, spins, length, co, occ, spatial_id(cell.crystal, GRID, patches))


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(314)
        self.layer = Crystal(SPEC)
        self.plus = Crystal(dict(SPEC,hubbard=[dict(atom=0,shell="1s",U_eV=2.7)]))
        self.patches = tables()

    def test_scope(self):
        with self.assertRaisesRegex(ValueError,"one magnetic"):
            Crystal(dict(SPEC,atoms=[["X",0,0,0],["Y",.5,.5,.5]],magnetic=[0,1]))
        with self.assertRaises(ValueError):
            Crystal(dict(SPEC,in_plane=False))
        with self.assertRaises(ValueError):
            enumerate_bonds(self.layer,1.2,False)
        with self.assertRaises(ValueError):
            Cell(self.layer,np.diag([2,2,2]))
        with self.assertRaises(ValueError):
            Cell(self.layer,[[2,0,1],[0,2,0],[0,0,1]])
        cell = Cell(self.layer,[[2,1],[0,3]])
        self.assertEqual(cell.nspin,6)
        self.assertTrue(all(z == 0 for x,y,z in cell.modes(4.)))
        self.assertEqual(len(stencil(self.layer,1.01)[0]),5)
        self.assertEqual(len(stencil(self.layer,1.42)[0]),9)
        sample = labelled(cell,self.rng,self.patches)
        with self.assertRaisesRegex(ValueError,"in-plane"):
            refit([sample],{0:[[0,0,0,1]]},cubic=False,penalties=PENALTY)

    def test_distinct_u_in_underlying_site_table(self):
        c = PeriodicBasis(dict(SPEC,atoms=[["X",0,0,0],["Y",.5,.5,.5]],magnetic=[0,1],
                               hubbard=[dict(atom=i,shell="1s",U_eV=u) for i,u in enumerate([1.,3.])]))
        cell = Cell(c,np.eye(3))
        energy,vu = hubbard(cell,{key:np.eye(2)*.25 for key in shells(cell)})
        np.testing.assert_allclose(vu[0,1],3*vu[0,0])
        self.assertAlmostEqual(energy,.75)
        self.assertEqual(hubbard(Cell(self.layer,np.eye(2)),{}),(0.,{}))

    def test_length_drives_all_three_outputs(self):
        cell = Cell(self.plus,[[3,0],[0,3]])
        samples = [labelled(cell,self.rng,self.patches) for _ in range(10)]
        model = refit(samples,stencil(self.plus,1.05),cubic=False,penalties=PENALTY)
        untouched = labelled(cell,self.rng,self.patches)
        pred = model.predict(cell,untouched.spins)
        np.testing.assert_allclose(pred.lengths,untouched.lengths,atol=1e-11)
        for a,b in zip(pred.coefficients[0],untouched.coefficients[0]):
            np.testing.assert_allclose(a,b,atol=1e-11)
        for key,n in pred.occupations.items():
            np.testing.assert_allclose(n,untouched.occupations[key],atol=1e-11)
        model.weights[0]["length"] *= .9
        changed = model.predict(cell,untouched.spins)
        for a,b in zip(pred.coefficients[0],changed.coefficients[0]):
            self.assertGreater(np.linalg.norm(a-b),.01)
        self.assertGreater(np.linalg.norm(changed.occupations[0,0]-pred.occupations[0,0]),.01)

    def test_selection_uses_common_grid_and_whole_groups(self):
        cell = Cell(self.layer,[[3,0],[0,3]])
        samples = [labelled(cell,self.rng,self.patches) for _ in range(9)]
        fields = [s.fields(GRID,self.patches)[0] for s in samples]
        bad = tables(-1.)
        other = [Sample(cell,s.spins,s.lengths,s.coefficients,{},spatial_id(self.layer,GRID,bad))
                 for s in samples]
        expansions = [Expansion("reversed",bad,other),Expansion("correct",self.patches,samples)]
        args = dict(grid=GRID, targets=fields,radii_A=[0.,1.01],degrees=[(2,1),(4,3)],
                    penalties=[PENALTY],scales=dict(v=1.,B=1.,length=1.))
        model,report = select_and_refit(expansions,groups=[i//3 for i in range(9)],**args)
        best = report["candidates"][report["winner"]]
        self.assertEqual((best["expansion"],best["radius_A"]),("correct",1.01))
        self.assertLess(best["score"],1.e-20)
        self.assertEqual(len(best["group_mse"]),3)
        self.assertEqual(model.spatial_id,samples[0].spatial_id)
        with self.assertRaisesRegex(ValueError,"groups"):
            select_and_refit(expansions,groups=[1]*9,**args)

    def test_projected_iteration_and_no_modes(self):
        cell = Cell(self.plus,[[4,0],[0,1]])
        sample = labelled(cell,self.rng,self.patches)
        initial = sample.fields(GRID,self.patches)[0]
        x = cell.reps[:,0,None]+np.array([0.,.5])
        low = .1*np.cos(2*np.pi*x/4)+.04*np.sin(2*np.pi*x/4)
        high = .07*np.sin(2*np.pi*x/2)
        def solve(field,n):
            np.testing.assert_array_equal(field[:,:,1:],initial[:,:,1:])
            self.assertFalse(field.flags.writeable)
            for key,value in n.items():
                np.testing.assert_array_equal(value,sample.occupations[key])
            return Response(float(np.sum(field**2)),initial[:,:,0]+low+high+3.)
        args = (sample,GRID,self.patches,solve)
        off = evaluate(*args,feedback="off")
        empty = evaluate(*args,feedback="longwave",cutoff_inv_A=.01)
        self.assertEqual(off["energy_eV"],empty["energy_eV"])
        self.assertEqual(empty["steps"],1)
        self.assertEqual(empty["modes"],[])
        options = dict(feedback="longwave",cutoff_inv_A=1.6,mixing=1.,tolerance_eV=1e-10)
        done = evaluate(*args,**options,max_steps=2)
        self.assertEqual(done["modes"],[(1,0,0)])
        np.testing.assert_allclose(done["field_eV"][:,:,0]-initial[:,:,0],low,atol=1e-12)
        self.assertEqual(done["steps"],2)
        self.assertAlmostEqual(done["energy_eV"],np.sum(done["field_eV"]**2))
        with self.assertRaisesRegex(RuntimeError,"did not converge"):
            evaluate(*args,**options,max_steps=1)
