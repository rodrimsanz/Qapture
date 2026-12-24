"""Run the optimisations behind the figures and store them in data/results.json (about 10 minutes).

python run_vqe.py
"""

import json
from pathlib import Path

import numpy as np

from chemistry import MOLECULES, build, fragment, resources
from vqe import optimise, register_for

OUTPUT = Path(__file__).parent / "data" / "results.json"
FRAGMENTS = {"CO2": (3, 4), "NH3": (3, 4), "NH2COO-": (3, 4)}  # orbitals, electrons


def diatomic(symbols, distance):
    from pyscf import gto

    return gto.M(atom=[(symbols[0], (0, 0, 0)), (symbols[1], (0, 0, distance))], basis="sto-3g", verbose=0)


def curve(symbols, orbitals, distances, pulses, spacing, starts):
    rows = []
    for r in distances:
        f = fragment(diatomic(symbols, r), orbitals, 2, optimise_orbitals=False)
        row = {"distance": r, "hartree_fock": f.hartree_fock, "exact": f.exact}
        for name, local in (("global", False), ("local", True)):
            row[name] = min(optimise(f, register_for(f.qubits, spacing), pulses, starts, local)[1])
        rows.append(row)
        print(symbols, r, {k: round((v - f.exact) * 1e3, 3) for k, v in row.items() if k != "distance"}, flush=True)
    return rows


def main():
    results = {
        "H2": curve("HH", 2, [0.5, 0.6, 0.74, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5], 4, 9.0, 6),
        "LiH": curve(("Li", "H"), 3, [1.2, 1.4, 1.6, 1.9, 2.2, 2.6, 3.0, 3.4], 10, 9.0, 8),
        "fragments": {},
        "spacing": {},
    }
    for name, (orbitals, electrons) in FRAGMENTS.items():
        f = fragment(build(name, "6-31g*"), orbitals, electrons)
        pulses, energies = optimise(f, register_for(f.qubits), 10, starts=16)
        results["fragments"][name] = {
            "hartree_fock": f.hartree_fock, "exact": f.exact, "vqe": min(energies),
            "matrix": np.round(f.matrix, 10).tolist(), "pulses": np.round(pulses, 6).tolist()}
        results["spacing"][name] = [
            {"spacing": d, "errors": sorted(optimise(f, register_for(f.qubits, d), 10, starts=12)[1] - f.exact)}
            for d in (6.0, 7.0, 8.0, 9.0, 10.0, 12.0)]
        print(name, results["fragments"][name]["vqe"] - f.exact,
              [round(s["errors"][0] * 1e3, 2) for s in results["spacing"][name]], flush=True)
    f = fragment(build("CO2", "6-31g*"), 4, 4)
    _, energies = optimise(f, register_for(f.qubits, 10.0), 20, starts=8)
    results["six_atoms"] = {"start_error": f.start_error, "errors": sorted(energies - f.exact)}
    print("six atoms", f.start_error, results["six_atoms"]["errors"][:3])
    results["resources"] = {name: resources(name) for name in MOLECULES}
    OUTPUT.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
