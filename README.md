# Qapture: CO₂ capture on a neutral-atom quantum computer

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Amines trap CO₂ from industrial gases, and a better amine would need less energy. Could a quantum computer made of neutral atoms calculate the energies that decide which one is better? [`Qapture.pdf`](Qapture.pdf) is a proposal written in October 2023 by Rodrigo Martínez Sanz and Pablo Rodenas Ruiz. It describes a method and has no results. This repository adds simulations that test the idea, from the reaction to the laser pulses. Everything here runs on a normal computer: no quantum machine was used.

![Capture reaction and its energy for three amines](figures/reaction.png)

*Left: capture with ammonia. Right: calculated energy for ammonia, methylamine and MEA (monoethanolamine, the standard solvent of industry).*

**Short answer.** Not today. With four simulated atoms and ideal pulses, small fragments of CO₂, ammonia and carbamate reach chemical accuracy. Three problems remain:

1. In real machines the atoms move about 200 nm from run to run. The pulses found here tolerate about 5 nm.
2. The search for the pulses gets hard quickly. With six atoms it needs 15 times more steps and stops just above chemical accuracy.
3. The energy of a whole molecule needs too many measurements.

The number of qubits is not the obstacle.

## Method

Each qubit is a rubidium atom in its ground state or in a Rydberg state. A laser drives the atoms, and the atoms in the Rydberg state repel each other:

```math
H=\sum_i\left[\frac{\Omega}{2}\left(\cos\phi\,X_i-\sin\phi\,Y_i\right)-\delta_i n_i\right]+\sum_{i\lt j}\frac{C_6}{r_{ij}^6}\,n_i n_j
```

There are no gates. A sequence of pulses $(t,\Omega,\phi,\delta)$ prepares a state, the energy of the molecule is evaluated on it, and an optimiser changes the pulses. This is the variational quantum eigensolver in its analog version, and it follows the work of Michel et al. [1], as the proposal does. Limits of the simulation: $\Omega/2\pi\le 2$ MHz, $|\delta|/2\pi\le 10$ MHz and 4 µs in total. The machine Aquila allows this range [6].

![Atoms and pulses for the ammonia fragment](figures/pulses.png)

*Pulses that prepare the ground state of the ammonia fragment.*

## Results

**Test molecules.** H₂ needs two atoms and global pulses, which are the same for all the atoms. For LiH on a ring of four atoms, global pulses fail when the bond stretches, because the ring is symmetric and the molecule is not. There are two solutions: a separate detuning for each atom, or moving the atoms away from the ring. The best of 12 random layouts is shown.

![Energy curves of hydrogen and lithium hydride](figures/curves.png)

**Fragments of the capture molecules.** A fragment is an active space: four electrons in three orbitals of each molecule, in the 6-31G* basis. The numbers of electrons with spin up and spin down are known, and this saves two qubits, so each fragment fits in four atoms:

| Fragment | Error at the start | Error with pulses | Runs for one energy |
|---|---|---|---|
| CO₂ | 21 mHartree | 0.11 mHartree | 1.2 million |
| NH₃ | 19 mHartree | 0.03 mHartree | 1.4 million |
| NH₂COO⁻ | 20 mHartree | 0.10 mHartree | 1.1 million |
| CO₂, 6 atoms | 59 mHartree | 2.1 mHartree | |

The error is the distance to the exact energy of the fragment. Chemical accuracy is 1.6 mHartree. These pulses use a separate detuning for each atom. With global pulses and the best of 12 random layouts, the errors with four atoms are 0.7, 2.1 and 2.8 mHartree. The distance between atoms matters: too close and the repulsion blocks most states, too far and the atoms interact too slowly for 4 µs.

![Errors of the fragments and effect of the distance](figures/fragments.png)

## What stands in the way

**Precision.** To keep chemical accuracy, the laser drive has to be stable within about 1% and the atoms within about 5 nm from run to run. The laser is close: the drive changes by 0.8% in Aquila [6] and by 2% in the noise model of a Pasqal machine [7]. The atoms are not: they move by 200 nm and 180 nm in the same two sources. With that motion the energy is worse than without any pulse. A useful method needs colder atoms or pulses that do not depend on the exact distance.

![Effect of random errors](figures/noise.png)

**Measurements.** Each run needs a fresh array of atoms, and Aquila makes fewer than 10 runs per second [6]. One energy of a fragment takes more than a day at that rate if each Pauli term is measured alone. Grouping the terms, or placing several copies of the four atoms in one array, makes it shorter. For a whole molecule the usual upper bound [4] is

```math
\text{runs}\le\left(\frac{\sum_k|c_k|}{\varepsilon}\right)^2
```

where $c_k$ are the weights of the Pauli terms and $\varepsilon$ is the error, 1.6 mHartree. In the smallest basis it gives from years to millennia for one energy, and the optimisation needs many. For the fragments the bound is 6 to 10 times too high. The method of Huggins et al. [4] measures up to a thousand times faster than the bound, but it needs gates that this machine does not have, and MEA carbamate would still take years.

![Size of the whole problem](figures/resources.png)

## Checks on the proposal

- Methane in the STO-3G basis has 18 qubits and 6892 Pauli terms, as the proposal says. The formula used here for large molecules gives the same number of terms and the same total weight as OpenFermion, tested on water.
- CO₂ needs 30 qubits, ammonia 16 and its carbamate 44 in that basis. They fit in a machine with 100 atoms, as the proposal says.
- The proposal prepares the states with global pulses. They are enough for H₂. For LiH they also need a good choice of the positions of the atoms, as in [1].
- Preparing the state slowly (adiabatic theorem) works for states that the atoms prefer by themselves, and takes several microseconds for five atoms. Molecules need the variational method.

## Run it

```bash
pip install -r requirements.txt
jupyter lab                    # 01_the_reaction.ipynb, 02_pulses.ipynb
python make_figures.py         # figures, from the stored results
python run_vqe.py              # repeat the optimisations, about one hour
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

- The reaction energies come from density functional theory (B3LYP / 6-31+G**), with one shape for each molecule, water as a continuous medium and no thermal effects. Only the trend is useful: MEA binds CO₂ more strongly than ammonia.
- For MEA the calculation gives −37 kJ/mol and the measured enthalpy is about −85 kJ/mol [5]. They are not the same quantity. The experiment starts from CO₂ gas and includes the heat of dissolving it. The calculation starts from CO₂ in water. With CO₂ gas it gives −46, so most of the difference is still there.
- Fragments have a few electrons in a few orbitals and leave the water out. Their energies are not reaction energies. They are also easy cases: the starting state already has 98 to 99% of the weight in the exact state.
- The atoms are simulated without decay, dephasing or readout errors, and the pulses change instantly. Measuring a Pauli term also needs a rotation of each atom before the readout, which is taken as perfect.
- The best results use a different detuning for each atom, which not every machine offers.

## References

1. A. Michel, S. Grijalva, L. Henriet, C. Domain and A. Browaeys, *Blueprint for a digital-analog variational quantum eigensolver using Rydberg atom arrays*, [Phys. Rev. A 107, 042602](https://doi.org/10.1103/PhysRevA.107.042602) (2023).
2. M. T. Nguyen, Y.-L. Lee, D. Alfonso, Q. Shao and Y. Duan, *Description of reaction and vibrational energetics of CO₂–NH₃ interaction using quantum computing algorithms*, [AVS Quantum Sci. 5, 013801](https://doi.org/10.1116/5.0137750) (2023). Earlier simulations of this reaction for quantum computers with gates.
3. E. Koridon et al., *Orbital transformations to reduce the 1-norm of the electronic structure Hamiltonian for quantum computing applications*, [Phys. Rev. Research 3, 033127](https://doi.org/10.1103/PhysRevResearch.3.033127) (2021). Formula for the total weight of the Pauli terms.
4. W. J. Huggins et al., *Efficient and noise resilient measurements for quantum chemistry on near-term quantum computers*, [npj Quantum Inf. 7, 23](https://doi.org/10.1038/s41534-020-00341-7) (2021).
5. J. Jung-Fittkau et al., *Measurement of the reaction enthalpy of CO₂ in aqueous solutions with thermographic and gravimetric methods*, [Sci. Rep. 14, 10373](https://doi.org/10.1038/s41598-024-61242-9) (2024).
6. J. Wurtz et al., *Aquila: QuEra's 256-qubit neutral-atom quantum computer*, [arXiv:2306.11727](https://arxiv.org/abs/2306.11727) (2023).
7. H. Erbin et al., *Many-body Quantum Score: a scalable benchmark for digital and analog quantum processors and first test on a commercial neutral atom device*, [arXiv:2601.03461](https://arxiv.org/abs/2601.03461) (2026).
