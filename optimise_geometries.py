"""Recalculate the geometries and energies of data/molecules.json (about one hour).

B3LYP / 6-31+G** in PySCF, with water as a polarisable continuum (IEF-PCM). The stored
geometries are the starting point.  python optimise_geometries.py [molecule ...]
"""

import json
import sys
from pathlib import Path

from pyscf import dft, gto
from pyscf.geomopt.geometric_solver import optimize

FILE = Path(__file__).parent / "data" / "molecules.json"


def in_water(molecule):
    method = dft.RKS(molecule, xc="b3lyp").density_fit().PCM()
    method.with_solvent.method = "IEF-PCM"
    method.with_solvent.eps = 78.3553
    return method


def main():
    molecules = json.loads(FILE.read_text())
    for name in sys.argv[1:] or list(molecules):
        m = molecules[name]
        start = gto.M(atom=list(zip(m["symbols"], m["xyz"])), charge=m["charge"], basis="6-31+g**", verbose=0)
        final = optimize(in_water(start), maxsteps=60)
        m["xyz"] = final.atom_coords(unit="Ang").round(5).tolist()
        m["energy_water"] = in_water(final).kernel()
        m["energy_gas"] = dft.RKS(final, xc="b3lyp").density_fit().kernel()
        print(name, m["energy_water"], m["energy_gas"])
        FILE.write_text(json.dumps(molecules, indent=1))


if __name__ == "__main__":
    main()
