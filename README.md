# Qapture: CO₂ capture on a neutral-atom quantum computer

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Amines trap CO₂ from industrial gases, and a better amine would need less energy. Could a quantum computer made of neutral atoms calculate the energies that decide which one is better? [`Qapture.pdf`](Qapture.pdf) is a proposal written in October 2023 by Rodrigo Martínez Sanz and Pablo Rodenas Ruiz. This repository adds what the proposal did not have: simulations that test the idea, from the reaction to the laser pulses.

![Capture reaction and its energy for three amines](figures/reaction.png)

**Short answer.** With four simulated atoms and ideal pulses, small fragments of CO₂, ammonia and carbamate reach chemical accuracy. The whole molecules are far away, and the obstacle is the number of measurements and the precision of the machine, more than the number of qubits.

## Method

Each qubit is a rubidium atom in its ground state or in a Rydberg state. A laser drives the atoms and the atoms in the Rydberg state repel each other:

```math
H=\sum_i\left[\frac{\Omega}{2}\left(\cos\phi\,X_i-\sin\phi\,Y_i\right)-\delta_i n_i\right]+\sum_{i<j}\frac{C_6}{r_{ij}^6}\,n_i n_j
```

There are no gates. A sequence of pulses $(t,\Omega,\phi,\delta)$ prepares a state, the energy of the molecule is evaluated on it, and an optimiser changes the pulses. This is the variational quantum eigensolver in its analog version. Limits of the simulation: $\Omega/2\pi\le 2$ MHz, $|\delta|/2\pi\le 10$ MHz and 4 µs in total.

![Atoms and pulses for the ammonia fragment](figures/pulses.png)

*Ten pulses that prepare the ground state of the ammonia fragment.*

## Results

**Test molecules.** H₂ needs two atoms and global pulses. For LiH on four atoms, global pulses fail when the bond stretches. A separate detuning for each atom breaks the symmetry of the ring and solves it.

![Energy curves of hydrogen and lithium hydride](figures/curves.png)

**Fragments of the capture molecules.** Four electrons in three orbitals of each molecule fit in four atoms:

| Fragment | Error at the start | Error with pulses | Runs for one energy |
|---|---|---|---|
| CO₂ | 21 mHartree | 0.11 mHartree | 1.2 million |
| NH₃ | 19 mHartree | 0.03 mHartree | 1.4 million |
| NH₂COO⁻ | 20 mHartree | 0.10 mHartree | 1.1 million |
| CO₂, 6 atoms | 59 mHartree | 38 mHartree | |

Chemical accuracy is 1.6 mHartree. With six atoms the optimiser gets stuck in local minima. The distance between atoms decides the result: too close and the repulsion blocks most states, too far and there is little entanglement.

![Errors of the fragments and effect of the distance](figures/fragments.png)

## What stands in the way

**Precision.** To keep chemical accuracy, the laser drive has to be stable within about 1% and the atoms within about 5 nm from run to run. Noise models of current machines use a 2% fluctuation of the laser amplitude [6].

![Effect of random errors](figures/noise.png)

**Measurements.** Each run needs a fresh array of atoms, and current machines make fewer than 10 runs per second [5]. One energy of a fragment takes more than a day at that rate. For the whole molecules, in the smallest basis, it takes from years to millennia, and the optimisation needs many energies. Better grouping of terms and low-rank methods lower these numbers, but they do not close the gap alone.

![Size of the whole problem](figures/resources.png)

## Checks on the proposal

- Methane in the STO-3G basis has 18 qubits and 6892 Pauli terms, as the proposal says. The formula used here for large molecules agrees term by term with OpenFermion.
- The proposal uses global pulses. They are enough for H₂ and not for LiH.
- Preparing the state slowly (adiabatic theorem) works for states that the atoms prefer by themselves, and takes several microseconds for five atoms. Molecules need the variational method.

## Run it

```bash
pip install -r requirements.txt
jupyter lab                    # 01_the_reaction.ipynb, 02_pulses.ipynb
python make_figures.py         # figures, from the stored results
python run_vqe.py              # repeat the optimisations, about 10 minutes
python optimise_geometries.py  # repeat the geometries, about one hour

pip install -r requirements-dev.txt
pytest
```

| File | Content |
|---|---|
| `chemistry.py` | Reaction energies, fragments, qubits and Pauli terms of each molecule |
| `rydberg.py` | Simulator of the atoms, with exact gradients |
| `vqe.py` | Optimisation of the pulses, errors and number of runs |
| `data/` | Geometries, energies and optimised pulses |

PySCF does not run natively on Windows. Use WSL or a Linux container there.

## Limits

- The reaction energies use a continuous medium for water and leave out thermal effects. They reproduce the order of the amines and not the measured values: for MEA the experiment gives about −85 kJ/mol [4] and this calculation −37.
- Fragments have a few electrons in a few orbitals. Their energies are exact inside the fragment and are not reaction energies.
- The atoms are simulated without decay or dephasing, and with a detuning for each atom, which not every machine offers.

## References

1. A. Michel, S. Grijalva, L. Henriet, C. Domain and A. Browaeys, *Blueprint for a digital-analog variational quantum eigensolver using Rydberg atom arrays*, [Phys. Rev. A 107, 042602](https://doi.org/10.1103/PhysRevA.107.042602) (2023).
2. C. Hempel et al., *Quantum chemistry calculations on a trapped-ion quantum simulator*, [Phys. Rev. X 8, 031022](https://doi.org/10.1103/PhysRevX.8.031022) (2018).
3. E. Koridon et al., *Orbital transformations to reduce the 1-norm of the electronic structure Hamiltonian*, [Phys. Rev. Research 3, 033127](https://doi.org/10.1103/PhysRevResearch.3.033127) (2021).
4. J. Jung-Fittkau et al., *Measurement of the reaction enthalpy of CO₂ in aqueous solutions*, [Sci. Rep. 14, 10373](https://doi.org/10.1038/s41598-024-61242-9) (2024).
5. J. Wurtz et al., *Aquila: QuEra's 256-qubit neutral-atom quantum computer*, [arXiv:2306.11727](https://arxiv.org/abs/2306.11727) (2023).
6. H. Erbin et al., *Many-body Quantum Score: a scalable benchmark for digital and analog quantum processors*, [arXiv:2601.03461](https://arxiv.org/abs/2601.03461) (2026).
