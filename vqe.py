"""Variational eigensolver with analog pulses.

The atoms prepare a state with a pulse sequence, the energy of the molecule is measured on
it, and a classical optimiser changes the pulses. Here the atoms are simulated.
"""

import numpy as np
from scipy.optimize import minimize

from chemistry import CHEMICAL_ACCURACY
from rydberg import MAX_DETUNING, MAX_OMEGA, MAX_TIME, Register, ring


def optimise(fragment, register, pulses, starts=8, local=True, seed=0, iterations=1000):
    """Best pulse sequence found from several random starts.

    local=True lets the laser shift each atom by a different amount. local=False uses only
    global pulses (Omega, phi, delta, t), as in the original proposal. Returns the sequence
    and the energies reached by all the starts.
    """
    atoms = register.atoms
    shifts = atoms if local else 1
    bounds = pulses * [(0, MAX_TIME / pulses), (0, MAX_OMEGA), (-2 * np.pi, 2 * np.pi),
                       *[(-MAX_DETUNING, MAX_DETUNING)] * shifts]
    rng = np.random.default_rng(seed)

    def expand(x):
        x = x.reshape(pulses, -1)
        return x if local else np.hstack([x[:, :3], np.repeat(x[:, 3:], atoms, axis=1)])

    def cost(x):
        energy, gradient = register.energy_and_gradient(expand(x), fragment.matrix)
        if not local:
            gradient = np.hstack([gradient[:, :3], gradient[:, 3:].sum(axis=1, keepdims=True)])
        return energy, gradient.ravel()

    best, energies = None, []
    for _ in range(starts):
        x = np.hstack([rng.uniform(0.05, 0.25, (pulses, 1)), rng.uniform(1, 8, (pulses, 1)),
                       rng.uniform(-1, 1, (pulses, 1)), rng.uniform(-10, 10, (pulses, shifts))])
        result = minimize(cost, x.ravel(), jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": iterations, "maxfun": 2 * iterations})
        energies.append(result.fun)
        if best is None or result.fun < best.fun:
            best = result
    return expand(best.x), np.array(energies)


def energy(fragment, register, pulses):
    psi = register.evolve(pulses)
    return float(np.real(np.vdot(psi, fragment.matrix @ psi)))


def miscalibrated_energy(fragment, positions, pulses, omega_error=0.0, position_error=0.0, seed=0, samples=50):
    """Mean energy when Omega has a relative random error and the atoms are misplaced (um)."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        wrong = np.array(pulses, dtype=float)
        wrong[:, 1] *= 1 + omega_error * rng.normal()
        moved = positions + position_error * rng.normal(size=positions.shape)
        values.append(energy(fragment, Register(moved), wrong))
    return float(np.mean(values))


def runs_for_accuracy(fragment, register, pulses, error=CHEMICAL_ACCURACY):
    """Repetitions of the experiment for a given statistical error.

    Every Pauli term is measured on its own, with the best share of runs for this state.
    """
    psi = register.evolve(pulses)
    spread = 0.0
    for string, c in fragment.pauli_terms().items():
        spread += abs(c) * np.sqrt(max(0.0, 1 - expectation(string, psi) ** 2))
    return (spread / error) ** 2


def expectation(string, psi):
    """<psi| P |psi> for a Pauli string such as "XIZY"."""
    tensor = psi.reshape([2] * len(string))
    out = tensor
    for q, letter in enumerate(string):
        out = np.moveaxis(out, q, 0)
        if letter == "X":
            out = out[::-1]
        elif letter == "Y":
            out = np.stack([-1j * out[1], 1j * out[0]])
        elif letter == "Z":
            out = np.stack([out[0], -out[1]])
        out = np.moveaxis(out, 0, q)
    return float(np.real(np.vdot(tensor, out)))


def register_for(qubits, distance=9.0):
    """Atoms on a ring. 9 um keeps the interaction comparable to the laser."""
    return Register(ring(qubits, distance))
