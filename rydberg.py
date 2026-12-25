"""Neutral atoms driven by a laser: the analog quantum processor of the proposal.

Each atom is a qubit, ground state g = 0 and Rydberg state r = 1. Energies are in rad/us
(hbar = 1), distances in um and times in us:

    H = sum_i [ Omega/2 (cos(phi) X_i - sin(phi) Y_i) - delta_i n_i ] + sum_{i<j} C6 / r_ij^6 n_i n_j

A pulse keeps Omega, phi and the detunings constant for a time t. A pulse sequence is an
array with one row per pulse: [t, Omega, phi, delta_1, ..., delta_N].
"""

from dataclasses import dataclass

import numpy as np

C6 = 5_420_158.5  # rad/us um^6, rubidium, Rydberg level 70S
# limits of a pulse sequence, inside those of the machine Aquila (arXiv:2306.11727)
MAX_OMEGA = 2 * np.pi * 2.0  # rad/us
MAX_DETUNING = 2 * np.pi * 10.0  # rad/us
MAX_TIME = 4.0  # us, total length


def chain(atoms, distance):
    return np.stack([np.arange(atoms) * distance, np.zeros(atoms)], axis=1)


def ring(atoms, distance):
    radius = distance / (2 * np.sin(np.pi / atoms)) if atoms > 1 else 0.0
    angle = 2 * np.pi * np.arange(atoms) / atoms
    return radius * np.stack([np.cos(angle), np.sin(angle)], axis=1)


def _site(operator, i, atoms):
    return np.kron(np.kron(np.eye(2**i), operator), np.eye(2 ** (atoms - i - 1)))


@dataclass
class Register:
    """Atoms at fixed positions, with the operators that the laser can turn on."""

    positions: np.ndarray

    def __post_init__(self):
        atoms = self.atoms = len(self.positions)
        bits = np.arange(2**atoms)[:, None] >> np.arange(atoms)[::-1] & 1
        self.n = bits.astype(float)  # n[state, atom]
        x, y = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])
        self.sum_x = sum(_site(x, i, atoms) for i in range(atoms)).astype(complex)
        self.sum_y = sum(_site(y, i, atoms) for i in range(atoms))
        self.interaction = np.zeros(2**atoms)
        for i in range(atoms):
            for j in range(i):
                distance = np.linalg.norm(self.positions[i] - self.positions[j])
                self.interaction += C6 / distance**6 * self.n[:, i] * self.n[:, j]

    def hamiltonian(self, omega, phi, detunings):
        h = omega / 2 * (np.cos(phi) * self.sum_x - np.sin(phi) * self.sum_y)
        h[np.diag_indices(len(h))] += self.interaction - self.n @ np.broadcast_to(detunings, self.atoms)
        return h

    def ground_state(self):
        psi = np.zeros(2**self.atoms, dtype=complex)
        psi[0] = 1
        return psi

    def evolve(self, pulses, psi=None):
        """State after the pulses, starting with all atoms in g."""
        psi = self.ground_state() if psi is None else psi
        for t, omega, phi, *detunings in np.atleast_2d(pulses):
            energy, v = np.linalg.eigh(self.hamiltonian(omega, phi, detunings))
            psi = v @ (np.exp(-1j * energy * t) * (v.conj().T @ psi))
        return psi

    def energy_and_gradient(self, pulses, target):
        """<psi| target |psi> after the pulses, and its derivative with respect to each entry."""
        pulses = np.atleast_2d(pulses)
        states, solved = [self.ground_state()], []
        for t, omega, phi, *detunings in pulses:
            energy, v = np.linalg.eigh(self.hamiltonian(omega, phi, detunings))
            solved.append((energy, v))
            states.append(v @ (np.exp(-1j * energy * t) * (v.conj().T @ states[-1])))
        bra = target @ states[-1]
        value = float(np.real(np.vdot(states[-1], bra)))
        gradient = np.zeros_like(pulses)
        for k in range(len(pulses) - 1, -1, -1):
            t, omega, phi = pulses[k, :3]
            energy, v = solved[k]
            phase = np.exp(-1j * energy * t)
            gap = energy[:, None] - energy
            close = np.abs(gap) < 1e-9
            # derivative of exp(-iHt) in the eigenbasis (Daleckii-Krein)
            kernel = np.where(close, -1j * t * phase[:, None],
                              (phase[:, None] - phase) / np.where(close, 1, gap))
            left, right = v.conj().T @ bra, v.conj().T @ states[k]
            # d value = 2 Re sum(weight * dH)
            weight = v.conj() @ (kernel * np.outer(left.conj(), right)) @ v.T
            gradient[k, 0] = 2 * np.real(np.sum(left.conj() * -1j * energy * phase * right))
            along = np.cos(phi) * self.sum_x - np.sin(phi) * self.sum_y
            across = np.sin(phi) * self.sum_x + np.cos(phi) * self.sum_y
            gradient[k, 1] = np.real(np.sum(weight * along))
            gradient[k, 2] = -omega * np.real(np.sum(weight * across))
            gradient[k, 3:] = -2 * np.real(np.diag(weight)) @ self.n
            bra = v @ (phase.conj() * left)
        return value, gradient


def adiabatic_sweep(register, duration, omega, start, stop, steps=400):
    """Ramp Omega up and down while the detuning goes from `start` to `stop`. Returns the state."""
    psi = register.ground_state()
    for s in (np.arange(steps) + 0.5) / steps:
        ramp = np.clip(min(s, 1 - s) / 0.15, 0, 1)
        detuning = start + (stop - start) * np.clip((s - 0.15) / 0.7, 0, 1)
        psi = register.evolve([[duration / steps, omega * ramp, 0.0, *[detuning] * register.atoms]], psi)
    return psi
