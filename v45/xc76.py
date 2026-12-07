"""QE 7.6 native PBE spin potential for a full noncollinear density, in Ry.

cell has lattice vectors as rows in bohr. Fields have x as the fastest index.
Only the spin difference is needed. The common correlation gradient flux in
gradcorr cancels exactly because v2c_ud == v2c_up == v2c_down for PBE.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.fft import fftn, ifftn


class GSphere:
    def __init__(self, cell, grid, miller):
        self.shape = tuple(reversed(grid))
        self.idx = np.ravel_multi_index(tuple((miller % grid).T[::-1]), self.shape)
        self.g = miller @ (2 * np.pi * np.linalg.inv(cell).T)

    def forward(self, x):
        return fftn(x.reshape(self.shape)).ravel()[self.idx]

    def inverse(self, fg):
        box = np.zeros(self.shape, dtype=complex)
        box.ravel()[self.idx] = fg
        return ifftn(box).real.ravel()

    def gradient(self, x):
        fg = 1j * self.forward(x)
        return np.column_stack([self.inverse(fg * g) for g in self.g.T])

    def divergence(self, h):
        return self.inverse(1j * sum(self.forward(v) * g for v, g in zip(h.T, self.g.T)))

    def project(self, rho):
        return np.column_stack([self.inverse(self.forward(col)) for col in rho.T])


def core_density(cell, grid, miller, atoms, pp_dir):
    """QE read_pseudo/msh, rhoc_mod/init_tab_rhc and interp_tab, set_rhoc."""
    sphere = GSphere(cell, grid, miller)
    q = np.linalg.norm(sphere.g, axis=1)
    x = q / 0.01
    base = x.astype(int)
    p = x - base
    u, v, w = 1-p, 2-p, 3-p
    qtab = np.arange(base.max()+4) * 0.01
    coeff = np.zeros(len(q), complex)
    for filename in sorted({name for name, _ in atoms}):
        tree = ET.parse(Path(pp_dir)/filename)
        if tree.find('PP_HEADER').get('core_correction').upper() not in ('T', 'TRUE'):
            continue
        r, rab, core = [np.fromstring(tree.findtext(key), sep=' ')
                        for key in ('PP_MESH/PP_R', 'PP_MESH/PP_RAB', 'PP_NLCC')]
        size = min(np.searchsorted(r, 10., side='right') + 1, len(r))
        size = 2*((size+1)//2)-1
        r = r[:size]
        weight = (core[:size] * r**2 * rab[:size]) / 3
        weight[1:-1:2] *= 4
        weight[2:-1:2] *= 2
        bessel = np.sinc(qtab[:, None] * r / np.pi)
        bessel[:, r <= 1e-8] = 1
        tab = (4*np.pi/abs(np.linalg.det(cell))) * (bessel @ weight)
        radial = (tab[base]*u*v*w/6 + tab[base+1]*p*v*w/2
                  - tab[base+2]*p*u*w/2 + tab[base+3]*p*u*v/6)
        structure_factor = sum(np.exp(-1j*(sphere.g @ pos)) for name,pos in atoms if name == filename)
        coeff += radial * structure_factor
    return sphere.inverse(coeff) * np.prod(grid)


def pw_spin(rs, z):
    """PW92 energy and vc_up - vc_down (twice the polarization derivative)."""
    def energy(a, a1, b1, b2, b3, b4):
        root = np.sqrt(rs)
        om = 2*a*(b1*root + b2*rs + b3*rs*root + b4*rs**2)
        return -2*a*(1+a1*rs)*np.log1p(1/om)
    e0 = energy(.031091, .21370, 7.5957, 3.5876, 1.6382, .49294)
    e1 = energy(.015545, .20548, 14.1189, 6.1977, 3.3662, .62517)
    alpha = -energy(.016887, .11125, 10.357, 3.6231, .88026, .49671) / 1.709921
    den = 2**(4/3)-2
    f = ((1+z)**(4/3) + (1-z)**(4/3) - 2) / den
    df = (4/3)*(np.cbrt(1+z)-np.cbrt(1-z))/den
    mix = alpha*(1-z**4) + (e1-e0)*z**4
    deriv = mix*df + 4*f*z**3*(e1-e0-alpha)
    return e0 + f*mix, 2*deriv


def lda_split(n, amag):
    arho = np.abs(n)
    active = (arho > 1e-10) & (amag > 1e-20)
    n = arho[active]
    z = np.minimum(amag[active] / n, 1.)
    _, vc = pw_spin(.6203504908994 / np.cbrt(n), z)
    vx = (4/3)*(-1.10783814957303361)*(2/3)*(np.cbrt((1+z)*n)-np.cbrt((1-z)*n))
    split = np.zeros_like(amag)
    split[active] = vx + vc
    return split


def exchange(nspin, grad, total):
    """gcx_spin spin scaling followed by pbex(iflag=1), in Hartree."""
    mag = np.linalg.norm(grad, axis=1)
    active = (total > 1e-10) & (nspin > 1e-10) & (mag > 1e-10)
    n, g = 2*nspin[active], 2*mag[active]
    kf = 3.093667726280136 * np.cbrt(n)
    dsg = .5/kf
    s = g*dsg/n
    mu, k = .2195149727645171, .804
    f2 = 1 + s**2*mu/k
    fx = k - k/f2
    dfx = 2*mu*s/f2**2
    ex = -.75/np.pi*kf
    v1, v2 = np.zeros_like(total), np.zeros_like(total)
    v1[active] = (4/3)*ex*(fx - dfx*s)
    v2[active] = 2*ex*dfx*dsg/g
    return v1, v2[:,None]*grad


def correlation_split(total, spin_diff, grad):
    """pbec_spin: difference of the two v1c derivatives at fixed gradients."""
    g = np.linalg.norm(grad, axis=1)
    active = (total > 1e-6) & (g > 1e-6) & (np.abs(spin_diff) <= total)
    n = total[active]
    z = np.clip(spin_diff[active]/n, -1+1e-6, 1-1e-6)
    rs = .6203504908994 / np.cbrt(n)
    ec, vc_diff = pw_spin(rs, z)
    ks = 1.128379167095513*np.sqrt(1.919158292677513/rs)
    f = .5*((1+z)**(2/3) + (1-z)**(2/3))
    df = ((1+z)**(-1/3) - (1-z)**(-1/3))/3
    t2 = (g[active]/(2*f*ks*n))**2
    ga, be = .031091, .06672455060314922
    expe = np.exp(-ec/(f**3*ga))
    af = be/ga/(expe-1)
    y = af*t2
    den = 1+y+y**2
    xy, qy = (1+y)/den, y**2*(2+y)/den**2
    s1 = 1+be/ga*t2*xy
    h0 = f**3*ga*np.log(s1)
    dh = -t2/s1*qy*af*expe*vc_diff
    dhz = (3*h0/f - be*t2*f**2/s1*(2*xy-qy*(3*af*expe*ec/f**3/be+2)))*df
    split = np.zeros_like(total)
    split[active] = dh + 2*dhz
    return split


def b_xc(rho, cell, grid, miller, rho_core, lsign, ux):
    """XC Pauli coefficients (Ry), shape (prod(grid), 3), x fastest."""
    sphere = GSphere(cell, grid, miller)
    n, m = rho[:,0], rho[:,1:]
    amag = np.linalg.norm(m, axis=1)
    sign = np.copysign(1., m[:,0]*ux[0] + m[:,1]*ux[1] + m[:,2]*ux[2]) if lsign else 1.
    total = n + rho_core
    split = lda_split(total, amag)
    # v_xc restores valence charge by subtracting the core before gradcorr.
    valence = np.where(np.abs(total) < 1e-10, total, total-rho_core)
    signed = sign*amag
    up = .5*(valence+signed) + .5*rho_core
    down = .5*(valence-signed) + .5*rho_core
    gu, gd = sphere.gradient(up), sphere.gradient(down)
    gga_n = up + down
    vu, hu = exchange(up, gu, gga_n)
    vd, hd = exchange(down, gd, gga_n)
    corr = correlation_split(gga_n, up-down, gu+gd)
    gga = vu-vd+corr-sphere.divergence(hu-hd)
    split += np.where(amag > 1e-12, sign*gga, 0.)
    # In Ry the factor e2=2 cancels the Pauli factor 1/2.
    direction = np.divide(m, amag[:,None], out=np.zeros_like(m), where=amag[:,None]>0)
    return split[:,None]*direction
