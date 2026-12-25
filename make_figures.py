"""Draw the figures of the README from the stored results: python make_figures.py"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chemistry import AMINES, CHEMICAL_ACCURACY, MOLECULES, Fragment, reaction_energy, runs_needed
from rydberg import C6, ring
from style import CORAL, GREY, INK, MINT, MUSTARD, ROSE, SKY, SLATE, TEAL, dots, use_style
from vqe import miscalibrated_energy, register_for

HERE = Path(__file__).parent
FOLDER = HERE / "figures"
ATOM = {"H": ("#ffffff", 0.30), "C": ("#5a5a5a", 0.44), "N": (SLATE, 0.44), "O": (CORAL, 0.44)}
LABEL = {"CO2": r"CO$_2$", "NH3": r"NH$_3$", "NH4+": r"NH$_4^+$", "NH2COO-": r"NH$_2$COO$^-$",
         "CH3NH2": r"CH$_3$NH$_2$", "CH3NH3+": r"CH$_3$NH$_3^+$", "CH3NHCOO-": r"CH$_3$NHCOO$^-$",
         "MEA": "MEA", "MEAH+": r"MEAH$^+$", "MEACOO-": r"MEACOO$^-$"}


RESULTS = json.loads((HERE / "data" / "results.json").read_text())


def draw_molecule(ax, name, x0, y0=0.0, scale=1.0):
    """Ball-and-stick picture, turned so that it shows its largest side."""
    m = MOLECULES[name]
    xyz = np.array(m["xyz"]) - np.mean(m["xyz"], axis=0)
    xyz = xyz @ np.linalg.svd(xyz)[2].T
    tilt = 0.35
    x, y = xyz[:, 0], xyz[:, 1] * np.cos(tilt) - xyz[:, 2] * np.sin(tilt)
    depth = xyz[:, 1] * np.sin(tilt) + xyz[:, 2] * np.cos(tilt)
    x, y = x0 + scale * x, y0 + scale * y
    for i in range(len(xyz)):
        for j in range(i):
            limit = 1.25 if "H" in (m["symbols"][i], m["symbols"][j]) else 1.75
            if np.linalg.norm(xyz[i] - xyz[j]) < limit:
                z = min(depth[i], depth[j]) - 0.01
                for color, width in ((INK, 7), ("#d9d5cc", 4.2)):
                    ax.plot(x[[i, j]], y[[i, j]], color=color, lw=width * scale, solid_capstyle="round",
                            zorder=5 + z)
    for i, symbol in enumerate(m["symbols"]):
        color, radius = ATOM[symbol]
        ax.add_patch(plt.Circle((x[i], y[i]), radius * scale, fc=color, ec=INK, lw=1.3, zorder=5 + depth[i]))
    ax.text(x0, y0 - 2.25, LABEL[name], ha="center", fontsize=13)


def reaction():
    """The capture reaction with ammonia, and its energy for three amines."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), width_ratios=(2.3, 1))
    ax = axes[0]
    for name, x in (("CO2", 0), ("NH3", 4.8), ("NH2COO-", 11.2), ("NH4+", 15.6)):
        draw_molecule(ax, name, x)
    for x, text in ((2.7, "+  2"), (13.6, "+")):
        ax.text(x, 0, text, ha="center", va="center", fontsize=18)
    ax.annotate("", (9.0, 0), (6.5, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=20))
    ax.set(xlim=(-1.8, 17.2), ylim=(-2.8, 2.2), aspect="equal")
    ax.axis("off")
    values = [reaction_energy(a) for a in AMINES]
    names = ["ammonia", "methylamine", "MEA"]
    axes[1].barh(names, values, color=[SKY, MINT, CORAL], edgecolor=INK, height=0.6)
    for i, v in enumerate(values):
        axes[1].text(v - 1.5, i, f"−{abs(v):.0f}", ha="right", va="center")
    axes[1].axvline(0, color=INK, lw=1.2)
    axes[1].invert_yaxis()
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    axes[1].set(title="Reaction energy in water", xlabel="kJ / mol", xlim=(min(values) * 1.25, 1))
    return fig


def pulses(name="NH3"):
    """Atoms and laser pulses that prepare the ground state of a fragment."""
    result = RESULTS["fragments"][name]
    sequence = np.array(result["pulses"])
    sequence = sequence[sequence[:, 0] > 1e-3]  # the search can shrink a pulse to zero
    edges = np.concatenate([[0], np.cumsum(sequence[:, 0])])
    atoms = sequence.shape[1] - 3
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), width_ratios=(0.8, 1.2, 1.2))
    colors = (CORAL, TEAL, MUSTARD, SLATE)
    xy = ring(atoms, 9.0)
    for i in range(atoms):
        for j in range(i):
            strength = C6 / np.linalg.norm(xy[i] - xy[j]) ** 6
            axes[0].plot(*zip(xy[i], xy[j]), color=GREY, lw=0.35 * strength, zorder=1)
    for (x, y), color in zip(xy, colors):
        axes[0].add_patch(plt.Circle((x, y), 2.4, fc=color, alpha=0.18, ec="none"))
        axes[0].plot(x, y, zorder=3, **dots(color, ms=15))
    axes[0].plot([-4.5, 4.5], [-9.6, -9.6], color=INK, lw=1.5)
    axes[0].text(0, -10.2, "9 µm", ha="center", va="top")
    axes[0].set(aspect="equal", xlim=(-11, 11), ylim=(-12.5, 10), title="Four rubidium atoms")
    axes[0].axis("off")
    axes[1].stairs(sequence[:, 1] / (2 * np.pi), edges, fill=True, color=ROSE)
    axes[1].stairs(sequence[:, 1] / (2 * np.pi), edges, color=INK, lw=1.5)
    axes[1].set(title="Laser drive (Rabi frequency)", xlabel="time (µs)", ylabel=r"$\Omega/2\pi$ (MHz)",
                ylim=(0, 2.15))
    for i, color in enumerate(colors):
        axes[2].stairs(sequence[:, 3 + i] / (2 * np.pi), edges, color=color, lw=2)
    axes[2].axhline(0, color=INK, lw=0.7)
    axes[2].set(title="Detuning of each atom", xlabel="time (µs)", ylabel=r"$\delta/2\pi$ (MHz)")
    return fig


def curves():
    """Energy against bond length for the two test molecules."""
    results = RESULTS
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, name, title in ((axes[0], "H2", r"H$_2$, 2 atoms"),
                            (axes[1], "LiH", "LiH, 2 electrons in 3 orbitals, 4 atoms")):
        rows = results[name]
        r = np.array([row["distance"] for row in rows])
        ax.plot(r, [row["hartree_fock"] for row in rows], color=GREY, ls="--", label="Hartree-Fock")
        ax.plot(r, [row["exact"] for row in rows], color=INK, label="exact")
        ax.plot(r, [row["local"] for row in rows], ls="", label="pulses", **dots(CORAL))
        ax.set(title=title, xlabel="bond length (Å)", ylabel="energy (Hartree)")
        ax.legend(fontsize=9.5)
    rows = results["LiH"]
    r = [row["distance"] for row in rows]
    for key, color, label in (("hartree_fock", GREY, "Hartree-Fock"),
                              ("global", SLATE, "global pulses, ring"),
                              ("moved", MUSTARD, "global pulses, atoms moved"),
                              ("local", CORAL, "one detuning per atom, ring")):
        error = [(row[key] - row["exact"]) * 1e3 for row in rows]
        axes[2].semilogy(r, error, label=label, **dots(color, ms=6))
    accuracy_line(axes[2])
    axes[2].set(title="LiH, error", xlabel="bond length (Å)", ylabel="error (mHartree)", ylim=(None, 3e3))
    axes[2].legend(fontsize=9.5, loc="upper left")
    return fig


def accuracy_line(ax, x=0.98, side="right"):
    ax.axhline(CHEMICAL_ACCURACY * 1e3, color=INK, ls=":", lw=1.3)
    ax.text(x, CHEMICAL_ACCURACY * 1e3, "chemical accuracy", fontsize=9, transform=ax.get_yaxis_transform(),
            ha=side, va="center", zorder=6, bbox=dict(fc="white", ec="none", pad=1.5))


def fragments():
    """Fragments of the capture molecules, and why the distance between atoms matters."""
    names = list(RESULTS["fragments"])
    stored = [*RESULTS["fragments"].values(), RESULTS["six_atoms"]]
    x = np.arange(len(stored))
    start = [s["matrix"][0][0] - s["exact"] for s in stored]
    only_global = [min(RESULTS["global_pulses"][n].values()) for n in names]
    best = [s["vqe"] - s["exact"] for s in stored]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), width_ratios=(1.15, 1))
    for shift, errors, color, label in ((-0.27, start, SKY, "atoms in g (start)"),
                                        (0, only_global, MUSTARD, "global pulses"),
                                        (0.27, best, CORAL, "one detuning per atom")):
        axes[0].bar(x[:len(errors)] + shift, np.array(errors) * 1e3, 0.27, color=color, edgecolor=INK,
                    label=label)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, [*(f"{LABEL[n]}\n4 atoms" for n in names), LABEL["CO2"] + "\n6 atoms"])
    axes[0].axhline(CHEMICAL_ACCURACY * 1e3, color=INK, ls=":", lw=1.3, label="chemical accuracy", zorder=0)
    axes[0].set(title="Error in the energy of the fragment", ylabel="error (mHartree)", ylim=(1e-2, 1500))
    axes[0].legend(fontsize=9.5, loc="upper left", ncols=2)
    for n, color in zip(names, (CORAL, TEAL, SLATE)):
        rows = RESULTS["spacing"][n]
        axes[1].semilogy([row["spacing"] for row in rows], [row["errors"][0] * 1e3 for row in rows],
                         label=LABEL[n], **dots(color))
    accuracy_line(axes[1], 0.62, "center")
    axes[1].set(title="Four atoms, best of 12 searches", xlabel="distance between atoms (µm)",
                ylabel="error (mHartree)")
    axes[1].legend(fontsize=9.5)
    return fig


def noise():
    """Energy error when the laser and the atoms change a little from run to run."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    register = register_for(4)
    omega, position = np.array([0, 0.2, 0.5, 1, 2, 3, 5]), np.array([0, 3, 7, 10, 20, 30, 50, 100, 150, 200])
    axes[0].axvspan(0.8, 2, color=MINT, label="machines today")  # arXiv:2306.11727 and arXiv:2601.03461
    axes[1].axvspan(180, 200, color=MINT)
    for (name, stored), color in zip(RESULTS["fragments"].items(), (CORAL, TEAL, SLATE)):
        f = Fragment(np.array(stored["matrix"]), stored["hartree_fock"])

        def error(**kwargs):
            found = miscalibrated_energy(f, register.positions, stored["pulses"], samples=200, **kwargs)
            return (found - f.exact) * 1e3

        axes[0].semilogy(omega, [error(omega_error=x / 100) for x in omega], label=LABEL[name],
                         **dots(color, ms=6))
        axes[1].semilogy(position, [error(position_error=x / 1000) for x in position], **dots(color, ms=6))
    for ax in axes:
        accuracy_line(ax)
    axes[0].set(title="Laser drive", xlabel="random error of Ω (%)", ylabel="error (mHartree)")
    axes[0].legend(fontsize=9.5, loc="upper right")
    axes[1].set(title="Position of the atoms", xlabel="random displacement (nm)")
    return fig


def resources(rate=10.0):
    """Size of the full problem, and upper bound of the time for one energy at `rate` runs per second."""
    table = RESULTS["resources"]
    names = sorted(table, key=lambda n: table[n]["qubits"])
    qubits = np.array([table[n]["qubits"] for n in names])
    terms = np.array([table[n]["terms"] for n in names])
    years = np.array([runs_needed(table[n]["norm"]) for n in names]) / rate / 3.156e7
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    axes[0].loglog(qubits, terms, ls="", **dots(CORAL))
    fit = np.polyfit(np.log(qubits), np.log(terms), 1)
    line = np.array([14, 95])
    axes[0].loglog(line, np.exp(np.polyval(fit, np.log(line))), color=GREY, lw=1.2, ls="--", zorder=0)
    axes[0].text(20, 1.5e6, rf"grows as (qubits)$^{{{fit[0]:.1f}}}$", color=GREY)
    for n, q, t in zip(names, qubits, terms):
        if n in ("NH3", "CO2", "NH2COO-", "MEA", "MEACOO-"):
            axes[0].annotate(LABEL[n], (q, t), (8, -12), textcoords="offset points", fontsize=10)
    axes[0].set(title="Whole molecules, STO-3G", xlabel="qubits", ylabel="Pauli terms", xlim=(13, 130))
    axes[0].set_xticks([16, 32, 64, 100], ["16", "32", "64", "100"])
    axes[0].minorticks_off()
    axes[1].barh([LABEL[n] for n in names], years, color=SKY, edgecolor=INK, height=0.65)
    for i, y in enumerate(years):
        axes[1].text(y * 1.2, i, f"{float(f'{y:.2g}'):,.0f}", va="center", fontsize=9.5)
    axes[1].set(xscale="log", title="Time to measure one energy, upper bound",
                xlabel=f"years, at {rate:.0f} runs per second", xlim=(1, years.max() * 8))
    axes[1].invert_yaxis()
    return fig


def main():
    use_style()
    FOLDER.mkdir(exist_ok=True)
    for draw in (reaction, pulses, curves, fragments, noise, resources):
        fig = draw()
        fig.savefig(FOLDER / f"{draw.__name__}.png")
        plt.close(fig)
        print("saved", draw.__name__)


if __name__ == "__main__":
    main()
