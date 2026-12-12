"""Register QE spin targets and generate fixed-structure no-SOC SCF inputs."""
from importlib import import_module
from itertools import product
from pathlib import Path
import math
import re

import numpy as np

from .geometry import Cell, check, directions

qe = import_module("4_potential.generate_configs")


def flag(x):
    x = x.lower()
    check(x in (".true.", ".false.", "true", "false", "t", "f"), "bad logical value")
    return x in (".true.", "true", "t")


def lattice(system, cards):
    ibrav = qe.integer(system["ibrav"])
    if ibrav == 6 and "CELL_PARAMETERS" not in cards:
        if "a" in system and "celldm(1)" not in system:
            a, c = map(qe.number, (system["a"], system["c"]))
        else:
            a = qe.number(system["celldm(1)"]) * qe.BOHR_ANGSTROM
            c = a * qe.number(system["celldm(3)"])
        check(a > 0 and c > 0, "nonpositive lattice parameter")
        return np.diag([a, a, c])
    check(ibrav == 0 and cards["CELL_PARAMETERS"][0] == "angstrom",
          "require ibrav=6 or explicit CELL_PARAMETERS angstrom")
    return np.array([[qe.number(x) for x in row.split()] for row in cards["CELL_PARAMETERS"][1]])


def register(crystal, text):
    """Return QE atom -> canonical atom and canonical magnetic site -> QE atom."""
    base = qe.parse_scf(text)
    system, cards = base["groups"]["SYSTEM"], base["cards"]
    check(flag(system.get("noncolin", "f")) and not flag(system.get("lspinorb", "f")),
          "require noncolin true and SOC off")
    check(not any(k.startswith(("lda_plus_u", "hubbard_")) for k in system),
          "use an explicit HUBBARD card")
    rows = lattice(system, cards) @ np.linalg.inv(crystal.lattice)
    check(np.max(abs(rows-rows.round())) < 1e-7, "cell is not a registered supercell")
    cell = Cell(crystal, rows.round())
    species = {}
    for row in cards["ATOMIC_SPECIES"][1]:
        name, mass, pseudo = row.split()
        check(name not in species and qe.number(mass) > 0, "invalid species")
        species[name] = (mass, pseudo)
    check(cards["ATOMIC_POSITIONS"][0] == "crystal", "use fractional positions")
    names, pos, elements = [], [], []
    for row in cards["ATOMIC_POSITIONS"][1]:
        name, x, y, z = row.split()
        match = re.fullmatch(r"([A-Z][a-z]?)[0-9A-Z_]*", name)
        check(name in species and match, f"unsupported species label {name}")
        names.append(name)
        elements.append(match[1])
        pos.append(list(map(qe.number, (x, y, z))))
    check(set(names) == set(species), "unused or missing species")
    atom_map = cell.register(elements, pos)
    hub = {}
    if "HUBBARD" in cards:
        mode, lines = cards["HUBBARD"]
        check(mode == "ortho-atomic", "only ortho-atomic U supported")
        for line in lines:
            key, orb, value = line.split()
            name, shell = orb.split("-")
            check(key.upper() == "U" and name in species and name not in hub,
                  "expected a single on-site U per correlated species")
            hub[name] = (shell, qe.number(value))
    n = len(crystal.xyz)
    signatures = {}
    for i, name in zip(atom_map, names):
        kind = crystal.kind[i % n]
        check(signatures.setdefault(kind, species[name]) == species[name],
              "conflicting mass or pseudopotential in one site class")
        check(crystal.hubbard.get(i % n) == hub.get(name), "Hubbard shell/U mismatch")
    lookup = np.argsort(atom_map)
    magnetic = [int(lookup[t*n+i]) for t in range(cell.size) for i in crystal.magnetic]
    return dict(base=base, cell=cell, species=species, names=names,
                atom_map=atom_map, magnetic=magnetic)


def targets(info):
    system = info["base"]["groups"]["SYSTEM"]
    spins = []
    for i in info["magnetic"]:
        j = 1 + list(info["species"]).index(info["names"][i])
        check(qe.number(system.get(f"starting_magnetization({j})", "0")) > 0,
              "positive starting moment required for a directed spin target")
        theta, phi = np.deg2rad([qe.number(system[f"angle{k}({j})"]) for k in (1, 2)])
        check(0 <= theta <= np.pi, "polar angle outside [0, 180] degrees")
        spins.append([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    return np.array(spins)


def fold(mesh, cell):
    """Require a mesh closed under all supercell reciprocal translations."""
    mesh = [qe.integer(x) for x in mesh.split()]
    check(len(mesh) == 6 and min(mesh[:3]) > 0 and not any(mesh[3:]),
          "require an unshifted automatic primitive mesh")
    common = math.lcm(*mesh[:3])
    q = np.array(list(product(*(range(k) for k in mesh[:3])))) * (common // np.array(mesh[:3]))
    k, counts = np.unique((q @ cell.rows.T) % common, axis=0, return_counts=True)
    check(np.all(counts == cell.size), "incommensurate primitive k mesh")
    return k / common


def fft_grid(cell, primitive, cutoff_Ry):
    """Embed primitive grid points exactly and resolve the given kinetic cutoff."""
    check(len(primitive) == 3 and all(type(n) is int and n > 0 for n in primitive)
          and cutoff_Ry > 0, "invalid FFT settings")
    grid = []
    for j, vector in enumerate(cell.lattice):
        multiple = math.lcm(*(n*cell.size // math.gcd(int(cell.adj[i,j]), n*cell.size)
                              for i, n in enumerate(primitive)))
        radius = np.sqrt(cutoff_Ry)*np.linalg.norm(vector)/(2*np.pi*qe.BOHR_ANGSTROM)
        grid.append(multiple * math.ceil((2*math.floor(radius)+1)/multiple))
    return grid


def render(cell, text, spins, pseudo_dir, penalty_Ry, primitive_fft=None):
    """Expand a primitive template. All scientific parameters come from the caller."""
    c = cell.crystal
    src = register(c, text)
    check(src["cell"].size == 1 and np.array_equal(src["cell"].rows, np.eye(3)),
          "template must use the declared primitive vectors")
    spins = directions(spins, cell.nspin)
    check(np.isfinite(penalty_Ry) and penalty_Ry > 0, "need positive penalty in Ry")
    groups, cards = src["base"]["groups"], src["base"]["cards"]
    system = groups["SYSTEM"]
    check(cards["K_POINTS"][0] == "automatic", "template needs automatic k mesh")
    k = fold(cards["K_POINTS"][1][0], cell)
    starts = system.copy()
    for key in list(system):
        if qe.MAGNETIC.fullmatch(key) or key.startswith("celldm(") or key in ("a", "b", "c"):
            del system[key]
        elif "(" in key or key in ("tot_magnetization", "tot_charge", "nspin", "nbnd",
                                   "nr1", "nr2", "nr3", "nr1s", "nr2s", "nr3s"):
            raise ValueError(f"cannot automatically transfer {key} to a new cell")
    pseudo_dir = Path(pseudo_dir).resolve()
    groups["CONTROL"].update(outdir="'./tmp'", pseudo_dir=qe.quoted(str(pseudo_dir)),
                             restart_mode="'from_scratch'")
    groups["CONTROL"].pop("wfcdir", None)
    groups["ELECTRONS"].update(startingpot="'atomic'", startingwfc="'atomic+random'")
    system.update(ibrav="0", report="1", nat=str(len(c.xyz)*cell.size), nosym=".true.", noinv=".true.",
                  constrained_magnetization="'atomic vector direction'", **{"lambda": str(penalty_Ry)})
    species, positions, hub = {}, [], []
    original = np.argsort(src["atom_map"])
    if primitive_fft is not None:
        cutoff = qe.number(system["ecutrho"])
        check(abs(cutoff - 4*qe.number(system["ecutwfc"])) < 1e-8,
              "common dense and smooth FFT option requires ecutrho = 4 * ecutwfc")
        for axis, count in enumerate(fft_grid(cell, primitive_fft, cutoff), 1):
            system[f"nr{axis}"] = system[f"nr{axis}s"] = str(count)
    suffixes = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    used = {}
    for k_atom, x in enumerate(cell.positions()):
        t, i = divmod(k_atom, len(c.xyz))
        old = src["names"][original[i]]
        mass, pseudo = src["species"][old]
        check(Path(pseudo).name == pseudo and (pseudo_dir/pseudo).is_file(), f"missing {pseudo}")
        name = old
        mag = i in c.magnetic
        if mag:
            element = c.elements[i]
            index = used.get(element, 0)
            check(index < len(suffixes), f"too many constrained {element} species")
            name = element + suffixes[index]
            used[element] = index + 1
        if name not in species:
            species[name] = (mass, pseudo, mag)
            j = len(species)
            system[f"constrain_species({j})"] = ".true." if mag else ".false."
            system[f"starting_magnetization({j})"] = "0.0"
            if mag:
                src_index = 1 + list(src["species"]).index(old)
                start = starts[f"starting_magnetization({src_index})"]
                check(qe.number(start) > 0, "need positive starting moment")
                system[f"starting_magnetization({j})"] = start
                u = spins[t*len(c.magnetic)+c.magnetic.index(i)]
                system[f"angle1({j})"] = f"{np.degrees(np.arctan2(np.linalg.norm(u[:2]), u[2])):.14g}"
                system[f"angle2({j})"] = f"{np.degrees(np.arctan2(u[1], u[0])) % 360:.14g}"
                if i in c.hubbard:
                    shell, value = c.hubbard[i]
                    hub.append(f"U {name}-{shell} {value}")
        else:
            check(not mag and species[name] == (mass, pseudo, False), "species label collision")
        positions.append(name + " " + " ".join(f"{v:.15g}" for v in x))
    system["ntyp"] = str(len(species))
    lines = []
    for group, data in groups.items():
        lines.extend([f"&{group}", *(f"  {key} = {v}," for key, v in data.items()), "/"])
    lines += ["ATOMIC_SPECIES", *(f"{name} {m} {p}" for name, (m,p,_) in species.items())]
    lines += ["CELL_PARAMETERS angstrom", *(" ".join(map(str, row)) for row in cell.lattice)]
    lines += ["ATOMIC_POSITIONS crystal", *positions, "K_POINTS crystal", str(len(k))]
    lines += [" ".join(map(str, [*q, 1/len(k)])) for q in k]
    if hub:
        lines += ["HUBBARD (ortho-atomic)", *hub]
    out = "\n".join(lines) + "\n"
    recovered = register(c, out)
    check(np.allclose(targets(recovered), spins, atol=1e-8, rtol=0), "spin round trip failed")
    return out
