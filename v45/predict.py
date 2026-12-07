"""C9 spin-only full model. predict(kind, unit_spins, lsign, ux) returns v (eV), B (Ry), N.
Fields are x-fast. v uses native even-x points on sheared grids. B uses the full grid.
A kind can also be supplied as (kind, grid). For new secant cells the scalar baseline is square.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
if __package__:
    from .xc76 import b_xc
else:
    from xc76 import b_xc
HERE=Path(__file__).resolve().parent
@lru_cache(12)
def arrays(file):
    with np.load(HERE/file,allow_pickle=False) as z: return dict(z)
def predict(kind,spins,lsign,ux):
    if isinstance(kind,tuple):
        kind,grid=kind
        name='structure_'+kind+'_'+'x'.join(map(str,grid))+'.npz'
    else:
        files=list(HERE.glob('structure_'+kind+'_*.npz'))
        if len(files)!=1: raise ValueError('Specify a bundled (cell kind, grid) key')
        name=files[0].name
    geom=arrays(name)
    src=geom['src']
    s=np.asarray(spins,float)
    ux=np.asarray(ux,float)
    if s.shape!=(len(src),3) or not np.isfinite(s).all() or not np.allclose(np.linalg.norm(s,axis=1),1.,rtol=0,atol=1e-12):
        raise ValueError('Expected finite unit Ni directions in the geometry site order')
    if ux.shape!=(3,) or not np.isfinite(ux).all(): raise ValueError('Expected a finite three-component ux')
    env=s[src]
    dots=(env[:,:1]*env).sum(-1)
    dots[:,0]=1.
    corr=dots[:,1:5].mean(1)
    lo,hi=np.sin(np.deg2rad([5.,20.]))**2
    t=np.clip((1.-corr**2-lo)/(hi-lo),0.,1.)
    g=t**3*(10.+t*(-15.+6.*t))
    f=corr>0
    weights=((1-g)*(~f),g,(1-g)*f)
    x=np.concatenate([w[:,None]*dots for w in weights],axis=1)
    u=np.concatenate([w[:,None,None]*env for w in weights],axis=1)
    op=csr_matrix((geom['data'],geom['indices'],geom['indptr']),shape=tuple(geom['shape']))
    def tbl(name):
        z=arrays(name)
        return np.concatenate([z[k] for k in ('low_neel','wide','low_fm')],axis=1)
    m=op@(tbl('m.npz')@u).reshape(-1,3)
    n=op@(x@tbl('density.npz').T).ravel()
    grid=tuple(geom['grid'])
    if geom['halfgrid']:
        # All four scalar FFT channels use the same reciprocal-space alias choice.
        n=complete(n,grid,geom['cell'])
        m=complete(m,grid,geom['cell'])
    b=b_xc(np.column_stack((n,m)),geom['cell'],grid,geom['miller'],geom['rho_core'],lsign,ux)
    a=arrays('v.npz')
    basis=arrays('descriptor.npz')
    pair=(env[:,basis['pairs'][:,0]]*env[:,basis['pairs'][:,1]]).sum(-1)
    prod=np.column_stack((pair,pair[:,basis['left']]*pair[:,basis['right']]))
    proj=csr_matrix((basis['data'],basis['indices'],basis['indptr']),shape=tuple(basis['shape']))
    c=(proj@prod.T).T
    coef=np.column_stack((c@a['cluster_transform'],np.ones(len(s))))
    y=coef@a['table'].T
    if kind in ('straight','sheared'): y+=a['b_'+kind]
    v=op@y.ravel()
    v-=v.mean()
    tab=arrays('occupation.npz')
    xm=x.copy()
    xm[:,[0,9,18]]=0.
    cross=np.cross(s[:,None,:],u)
    cross[:,[0,9,18]]=0.
    a0=np.einsum('sd,dij->sij',x,tab['A'])
    av=np.einsum('sdc,dij->scij',u,tab['K'])+np.einsum('sd,sc,dij->scij',xm,s,tab['L'])
    av=av+1j*np.einsum('sdc,dij->scij',cross,tab['J'])
    xx,yy,zz=np.moveaxis(av,1,0)
    N=.5*np.block([[a0+zz,xx-1j*yy],[xx+1j*yy,a0-zz]])
    return v,b,N

def complete(even,grid,cell):
    nx,ny,nz=grid
    scalar=even.ndim==1
    a=even.reshape((nx//2,ny,nz,-1),order='F')
    coeff=np.fft.fftn(a,axes=(0,1,2))
    h,k,l=(np.rint(np.fft.fftfreq(n)*n).astype(int) for n in (nx//2,ny,nz))
    image=np.where(h>=0,h-nx//2,h+nx//2)
    metric=2*np.pi*np.linalg.inv(cell).T
    def norm(i): return np.sum((np.stack(np.meshgrid(i,k,l,indexing='ij'),axis=-1)@metric)**2,axis=-1)
    x,y=norm(h),norm(image)
    tie=abs(x-y)<=16*np.finfo(float).eps*np.maximum(x,y)
    w=np.where(tie,.5,(x<y).astype(float))[...,None]
    full=np.empty((*grid,a.shape[-1]),complex)
    full[h%nx]=2*w*coeff
    full[image%nx]=2*(1-w)*coeff
    out=np.fft.ifftn(full,axes=(0,1,2)).real
    out[::2]=a
    return out.ravel(order='F') if scalar else out.reshape(-1,3,order='F')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',help='npz containing kind, spins, lsign and ux')
    p.add_argument('output',help='output npz for v_eV, B_Ry and N')
    a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as z:
        v,b,N=predict(str(z['kind']),z['spins'],bool(z['lsign']),z['ux'])
    np.savez(a.output,v_eV=v,B_Ry=b,N=N)
