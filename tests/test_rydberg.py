import numpy as np
import pytest

from rydberg import C6, Register, adiabatic_sweep, chain, ring


def test_one_atom_makes_rabi_oscillations():
    atom = Register(chain(1, 1.0))
    omega = 4.0
    for t in (0.1, 0.5, 1.2):
        psi = atom.evolve([[t, omega, 0.3, 0.0]])
        assert abs(psi[1]) ** 2 == pytest.approx(np.sin(omega * t / 2) ** 2)


def test_blockade():
    """Two close atoms cannot be excited together and oscillate sqrt(2) times faster."""
    pair = Register(chain(2, 5.0))
    omega = 4.0
    psi = pair.evolve([[np.pi / (np.sqrt(2) * omega), omega, 0.0, 0.0, 0.0]])
    assert abs(psi[1]) ** 2 == pytest.approx(0.5, abs=1e-3)
    assert abs(psi[3]) ** 2 < 1e-3


def test_interaction_energy():
    trio = Register(chain(3, 6.0))
    near, far = C6 / 6.0**6, C6 / 12.0**6
    assert trio.interaction[0b110] == pytest.approx(near)
    assert trio.interaction[0b101] == pytest.approx(far)
    assert trio.interaction[0b111] == pytest.approx(2 * near + far)


def test_gradient():
    register = Register(ring(3, 7.0))
    rng = np.random.default_rng(0)
    target = rng.normal(size=(8, 8))
    target = target + target.T
    pulses = np.array([[0.3, 5, 0.4, 1, 2, 3], [0.5, 8, 1.0, -3, 4, 0]])
    _, gradient = register.energy_and_gradient(pulses, target)
    for index in np.ndindex(pulses.shape):
        step = np.zeros_like(pulses)
        step[index] = 1e-6
        numeric = (register.energy_and_gradient(pulses + step, target)[0]
                   - register.energy_and_gradient(pulses - step, target)[0]) / 2e-6
        assert gradient[index] == pytest.approx(numeric, abs=1e-6)


def test_slow_sweeps_follow_the_ground_state():
    register = Register(chain(5, 6.5))
    success = [abs(adiabatic_sweep(register, t, 2 * np.pi, -16, 16, 150)[0b10101]) ** 2
               for t in (0.2, 2.0, 8.0)]
    assert success[0] < 0.05 < success[1] < success[2]
    assert success[2] > 0.95
