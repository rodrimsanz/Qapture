"""Run the optimisations behind the figures and store them in data/results.json (about 1 hour).

python run_vqe.py            everything
python run_vqe.py LiH ...    only some parts, with the names of PARTS
"""

import json
import sys
from pathlib import Path

import numpy as np

from chemistry import MOLECULES, build, fragment, resources
from vqe import irregular_register, lowest_on_ring, optimise, register_for

OUTPUT = Path(__file__).parent / "data" / "results.json"
FRAGMENTS = {"CO2": (3, 4), "NH3": (3, 4), "NH2COO-": (3, 4)}  # orbitals, electrons
SIX_ATOMS_DISTANCE = 8.0  # um
LAYOUTS = 12  # irregular registers tried with global pulses


def diatomic(symbols, distance):
    from pyscf import gto

    return gto.M(atom=[(symbols[0], (0, 0, 0)), (symbols[1], (0, 0, distance))], basis="sto-3g", verbose=0)


def capture_fragments():
    for name, (orbitals, electrons) in FRAGMENTS.items():
        yield name, fragment(build(name, "6-31g*"), orbitals, electrons)


def with_moved_atoms(f, starts):
    """Best energy with global pulses when the atoms leave the ring."""
    return min(min(optimise(f, irregular_register(f.qubits, seed), 10, starts, local=False)[1])
               for seed in range(LAYOUTS))


def curve(symbols, orbitals, distances, pulses, starts, moved=False):
    """Energies along a bond, with global pulses and with one detuning per atom."""
    rows = []
    for r in distances:
        f = fragment(diatomic(symbols, r), orbitals, 2, optimise_orbitals=False)
        row = {"distance": r, "hartree_fock": f.hartree_fock, "exact": f.exact}
        for name, local in (("global", False), ("local", True)):
            row[name] = min(optimise(f, register_for(f.qubits), pulses, starts, local)[1])
        if moved:
            row["moved"] = with_moved_atoms(f, starts)
        rows.append(row)
        print(r, {k: round((v - f.exact) * 1e3, 3) for k, v in row.items() if k != "distance"}, flush=True)
    return rows


def record(f, pulses, energies):
    """What the figures and the tests need from a search."""
    return {"hartree_fock": f.hartree_fock, "exact": f.exact, "vqe": min(energies),
            "matrix": np.round(f.matrix, 10).tolist(), "pulses": np.round(pulses, 6).tolist()}


def fragments():
    return {name: record(f, *optimise(f, register_for(f.qubits), 10, starts=16))
            for name, f in capture_fragments()}


def spacing():
    return {name: [{"spacing": d,
                    "errors": sorted(optimise(f, register_for(f.qubits, d), 10, starts=12)[1] - f.exact)}
                   for d in (6.0, 7.0, 8.0, 9.0, 10.0, 12.0)]
            for name, f in capture_fragments()}


def global_pulses():
    """Errors of the fragments without a detuning for each atom."""
    return {name: {"ring": lowest_on_ring(f) - f.exact, "moved": with_moved_atoms(f, 8) - f.exact}
            for name, f in capture_fragments()}


def six_atoms():
    """A larger fragment of CO2. The search needs many more steps than with four atoms."""
    f = fragment(build("CO2", "6-31g*"), 4, 4)
    pulses, energies = optimise(f, register_for(6, SIX_ATOMS_DISTANCE), 20, starts=6, iterations=15000,
                                tolerance=1e-13)
    return record(f, pulses, energies) | {"errors": sorted(energies - f.exact)}


PARTS = {
    "H2": lambda: curve("HH", 2, [0.5, 0.6, 0.74, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5], 4, 6),
    "LiH": lambda: curve(("Li", "H"), 3, [1.2, 1.4, 1.6, 1.9, 2.2, 2.6, 3.0, 3.4], 10, 8, moved=True),
    "fragments": fragments,
    "spacing": spacing,
    "global_pulses": global_pulses,
    "six_atoms": six_atoms,
    "resources": lambda: {name: resources(name) for name in MOLECULES},
}


def main():
    for part in sys.argv[1:] or PARTS:
        found = PARTS[part]()
        results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
        results[part] = found
        OUTPUT.write_text(json.dumps(results))
        print(part, "done", flush=True)


if __name__ == "__main__":
    main()
