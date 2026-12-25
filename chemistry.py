"""Molecules of the capture reaction, and their Hamiltonians written for qubits.

Geometries and DFT energies are stored in data/molecules.json (see optimise_geometries.py).
"""

import itertools
import json
from dataclasses import dataclass
from functools import reduce
from pathlib import Path

import numpy as np

HARTREE = 2625.4996  # kJ/mol
CHEMICAL_ACCURACY = 1.6e-3  # Hartree, 1 kcal/mol
MOLECULES = json.loads((Path(__file__).parent / "data" / "molecules.json").read_text())

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1, -1])}

# amine: (protonated amine, carbamate)
AMINES = {"NH3": ("NH4+", "NH2COO-"), "CH3NH2": ("CH3NH3+", "CH3NHCOO-"), "MEA": ("MEAH+", "MEACOO-")}


def reaction_energy(amine, medium="water"):
    """Electronic energy of CO2 + 2 amine -> carbamate + protonated amine, in kJ/mol."""
    acid, carbamate = AMINES[amine]
    e = {name: MOLECULES[name][f"energy_{medium}"] for name in ("CO2", amine, acid, carbamate)}
    return (e[acid] + e[carbamate] - e["CO2"] - 2 * e[amine]) * HARTREE


def build(name, basis):
    """PySCF molecule, from the stored geometry."""
    from pyscf import gto

    m = MOLECULES[name]
    return gto.M(atom=list(zip(m["symbols"], m["xyz"])), charge=m["charge"], basis=basis, verbose=0)


# ---------------------------------------------------------------- a few orbitals, exactly


@dataclass
class Fragment:
    """Energy operator of a few electrons in a few orbitals, as a real matrix on qubits.

    The labels of the qubits are chosen so that the Hartree-Fock state is |00...0>, which is
    how the atoms start.
    """

    matrix: np.ndarray
    hartree_fock: float

    @property
    def qubits(self):
        return int(np.log2(len(self.matrix)))

    @property
    def exact(self):
        return float(np.linalg.eigvalsh(self.matrix)[0])

    @property
    def start_error(self):
        """Error of the state in which the atoms start."""
        return float(self.matrix[0, 0]) - self.exact

    def pauli_terms(self, tolerance=1e-8):
        """{string: coefficient} of the matrix, without the identity."""
        terms = {}
        for letters in itertools.product("IXYZ", repeat=self.qubits):
            c = np.trace(reduce(np.kron, [PAULI[p] for p in letters]) @ self.matrix).real / len(self.matrix)
            if abs(c) > tolerance and set(letters) != {"I"}:
                terms["".join(letters)] = float(c)
        return terms


def fragment(molecule, orbitals, electrons, optimise_orbitals=True):
    """Active space of a PySCF molecule on 2 * orbitals - 2 qubits.

    The parities of the electrons with spin up and spin down are known, which saves two qubits.
    """
    from openfermion import (InteractionOperator, get_fermion_operator, get_sparse_operator,
                             symmetry_conserving_bravyi_kitaev)
    from openfermion.chem.molecular_data import spinorb_from_spatial
    from pyscf import ao2mo, mcscf, scf

    mean_field = scf.RHF(molecule).run()
    cas = (mcscf.CASSCF if optimise_orbitals else mcscf.CASCI)(mean_field, orbitals, electrons)
    cas.fix_spin_(ss=0)
    cas.kernel()
    one, constant = cas.get_h1eff()
    two = ao2mo.restore(1, cas.get_h2eff(), orbitals).transpose(0, 2, 3, 1)  # physicists' order
    one, two = spinorb_from_spatial(one, np.asarray(two, order="C"))
    fermions = get_fermion_operator(InteractionOperator(constant, one, two / 2))
    operator = symmetry_conserving_bravyi_kitaev(fermions, 2 * orbitals, electrons)
    qubits = 2 * orbitals - 2
    matrix = get_sparse_operator(operator, qubits).toarray().real

    start = int(np.argmin(np.diag(matrix)))  # Hartree-Fock state, or the closest one
    order = np.arange(2**qubits) ^ start
    return Fragment(matrix[np.ix_(order, order)], mean_field.e_tot)


# ---------------------------------------------------------- the whole molecule, counted


def pauli_cost(one, two, tolerance=1e-8):
    """Number of Pauli terms and their total weight (1-norm), without the identity.

    `one` and `two` are integrals over spatial orbitals (two in chemists' order). Every
    product of Majorana operators becomes one Pauli string, so counting integrals is enough:
    see Koridon et al., Phys. Rev. Research 3, 033127 (2021).
    """
    mixed = np.abs(one + np.einsum("pqrr->pq", two) - np.einsum("prrq->pq", two) / 2)
    n = len(one)
    p, r = np.triu_indices(n, 1)
    pair = two.transpose(0, 2, 1, 3)[p, r]  # g[p, q, r, s] as pair[(p, r), q, s]
    same = np.abs(pair[:, p, r] - pair[:, r, p])
    opposite = np.abs(two)
    terms = 2 * np.sum(mixed > tolerance) + 2 * np.sum(same > tolerance) + np.sum(opposite > tolerance)
    return int(terms), float(mixed.sum() + same.sum() / 2 + opposite.sum() / 4)


def resources(name_or_molecule, basis="sto-3g"):
    """Qubits, Pauli terms and 1-norm of a whole molecule with the Jordan-Wigner mapping."""
    from pyscf import ao2mo, scf

    molecule = build(name_or_molecule, basis) if isinstance(name_or_molecule, str) else name_or_molecule
    mean_field = scf.RHF(molecule).run()
    c = mean_field.mo_coeff
    one = c.T @ mean_field.get_hcore() @ c
    two = ao2mo.restore(1, ao2mo.kernel(molecule, c), c.shape[1])
    terms, norm = pauli_cost(one, two)
    return {"qubits": 2 * c.shape[1], "terms": terms, "norm": norm}


def runs_needed(norm, error=CHEMICAL_ACCURACY):
    """Upper bound of the measurements for a given standard error.

    Every Pauli term is measured on its own and has the largest possible variance, and the runs
    are shared in the best way among the terms: Huggins et al., npj Quantum Inf. 7, 23 (2021).
    """
    return (norm / error) ** 2
