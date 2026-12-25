import json
from functools import reduce
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto

from chemistry import (AMINES, CHEMICAL_ACCURACY, MOLECULES, PAULI, Fragment, build, fragment, pauli_cost,
                       reaction_energy, resources)
from vqe import energy, expectation, miscalibrated_energy, optimise, register_for, runs_for_accuracy
from rydberg import MAX_DETUNING, MAX_OMEGA, MAX_TIME

STORED = json.loads((Path(__file__).parents[1] / "data" / "results.json").read_text())


def hydrogen(distance):
    return gto.M(atom=[("H", (0, 0, 0)), ("H", (0, 0, distance))], basis="sto-3g", verbose=0)


def methane():
    s = 1.087 / np.sqrt(3)
    corners = [(s, s, s), (s, -s, -s), (-s, s, -s), (-s, -s, s)]
    return gto.M(atom=[("C", (0, 0, 0)), *(("H", c) for c in corners)], basis="sto-3g", verbose=0)


@pytest.fixture(scope="module")
def h2():
    return fragment(hydrogen(1.5), 2, 2, optimise_orbitals=False)


def test_fragment_energies(h2):
    assert h2.qubits == 2
    assert np.linalg.eigvalsh(h2.matrix)[0] == pytest.approx(h2.exact, abs=1e-9)
    assert h2.matrix[0, 0] == pytest.approx(h2.hartree_fock, abs=1e-9)


def test_pauli_terms_rebuild_the_matrix():
    f = fragment(build("CO2", "sto-3g"), 3, 4)
    terms = f.pauli_terms()
    rebuilt = sum(c * reduce(np.kron, [PAULI[p] for p in s]) for s, c in terms.items())
    rebuilt = rebuilt + np.eye(16) * np.trace(f.matrix) / 16
    np.testing.assert_allclose(rebuilt, f.matrix, atol=1e-10)
    psi = np.random.default_rng(0).normal(size=(2, 16)).T @ [1, 1j]
    psi /= np.linalg.norm(psi)
    total = sum(c * expectation(s, psi) for s, c in terms.items()) + np.trace(f.matrix) / 16
    assert total == pytest.approx(np.real(np.vdot(psi, f.matrix @ psi)))


def test_pulses_find_the_ground_state_of_hydrogen(h2):
    register = register_for(2)
    pulses, energies = optimise(h2, register, pulses=4, starts=4, local=False)
    assert min(energies) - h2.exact < CHEMICAL_ACCURACY / 100
    assert energy(h2, register, pulses) == pytest.approx(min(energies))
    assert pulses[:, 0].sum() <= MAX_TIME and pulses[:, 1].max() <= MAX_OMEGA
    assert np.abs(pulses[:, 3:]).max() <= MAX_DETUNING
    assert miscalibrated_energy(h2, register.positions, pulses) == pytest.approx(min(energies))
    assert miscalibrated_energy(h2, register.positions, pulses, omega_error=0.05) > min(energies)
    assert runs_for_accuracy(h2, register, pulses) > 1000


def test_cost_formula_agrees_with_openfermion():
    from openfermion import InteractionOperator, jordan_wigner
    from openfermion.chem.molecular_data import spinorb_from_spatial
    from pyscf import ao2mo, scf

    molecule = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587", basis="sto-3g", verbose=0)
    mean_field = scf.RHF(molecule).run()
    c = mean_field.mo_coeff
    one = c.T @ mean_field.get_hcore() @ c
    two = ao2mo.restore(1, ao2mo.kernel(molecule, c), 7)
    spin_one, spin_two = spinorb_from_spatial(one, np.asarray(two.transpose(0, 2, 3, 1), order="C"))
    terms = jordan_wigner(InteractionOperator(0, spin_one, spin_two / 2)).terms
    sizes = [abs(v) for k, v in terms.items() if k and abs(v) > 1e-8]
    count, norm = pauli_cost(one, two)
    assert count == len(sizes)
    assert norm == pytest.approx(sum(sizes))


def test_methane_numbers_of_the_proposal():
    cost = resources(methane())
    assert cost["qubits"] == 18
    assert cost["terms"] + 1 == 6892  # the proposal counts the identity


@pytest.mark.parametrize("amine", AMINES)
def test_reactions_are_balanced(amine):
    acid, carbamate = AMINES[amine]
    left = sorted(MOLECULES["CO2"]["symbols"] + 2 * MOLECULES[amine]["symbols"])
    right = sorted(MOLECULES[acid]["symbols"] + MOLECULES[carbamate]["symbols"])
    assert left == right
    assert MOLECULES[acid]["charge"] + MOLECULES[carbamate]["charge"] == 0
    assert reaction_energy(amine, "water") < 0 < reaction_energy(amine, "gas")


@pytest.mark.parametrize("name", STORED["fragments"])
def test_stored_pulses_give_the_stored_energy(name):
    stored = STORED["fragments"][name]
    f = Fragment(np.array(stored["matrix"]), stored["hartree_fock"])
    found = energy(f, register_for(4), stored["pulses"])
    assert found == pytest.approx(stored["vqe"], abs=1e-5)
    assert 0 <= found - f.exact < CHEMICAL_ACCURACY


def test_ammonia_fragment_can_be_recalculated():
    stored = STORED["fragments"]["NH3"]["exact"]
    assert fragment(build("NH3", "6-31g*"), 3, 4).exact == pytest.approx(stored, abs=1e-5)


def test_energies_are_above_the_exact_ones():
    for row in STORED["H2"] + STORED["LiH"]:
        assert row["exact"] - 1e-9 <= row["local"] <= row["hartree_fock"] + 1e-9
