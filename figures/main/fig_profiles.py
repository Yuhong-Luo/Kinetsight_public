"""Nine-image Gamma profiles."""
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator

from plots import layout, rows, save

styles = {"KinetSight ML-NEB": ("#2f86b7", "-", "o"),
          "Original ML-NEB": ("#d47c32", (0, (4, 2)), "s"),
          "CI-NEB": ("#3f3f3f", (0, (1.5, 1.5)), "D")}
titles = {"C-C coupling": "C–C coupling on Ni", "Cu migration": "Cu migration on Ni",
          "NiCu CH activation": "C–H activation on NiCu",
          "RhCu: CH + CH -> C2H2": r"C$_2$H$_2$ formation on RhCu"}

if __name__ == "__main__":
    data = rows("neb_plot_111_four_systems_source.csv")
    fig, axes = layout(profiles=True)
    for ax, (case, title) in zip(axes, titles.items()):
        ax.set_title(title, y=1.42, weight="bold", fontsize=11)
        ax.set(xlabel="Projected reaction coordinate", ylabel="Energy (eV)", xlim=(-.025, 1.025))
        if case == "NiCu CH activation":
            ax.set_ylim(-.05, 1.55)
        if case.startswith("RhCu"):
            ax.set_yticks([-1.5, -1, -.5, 0, .5])
        ax.set_xticks(np.arange(5)/4, ["0", "0.25", "0.5", "0.75", "1"])
        ax.text(-.11, 1.24, r"$\mathbf{E_a}$ (eV)", weight="bold", transform=ax.transAxes, va="center")
        handles = []
        for j, (method, (color, ls, marker)) in enumerate(styles.items()):
            points = [r for r in data if r["case"] == case and r["method"] == method]
            assert len(points) == 9
            x, y = np.array([(float(r["s_projected"]), float(r["relative_energy_eV"]))
                             for r in points]).T
            order = np.argsort(x)
            xs = np.linspace(min(x), max(x), 240)
            line = dict(color=color, ls=ls, lw=1.15)
            symbol = dict(marker=marker, mfc="white", mec=color, ms=3, mew=.8)
            ax.plot(xs, PchipInterpolator(x[order], y[order])(xs), **line)
            ax.plot(x, y, ls="none", **symbol)
            handles.append(Line2D([], [], label=method, **line, **symbol))
            u = .19 + j*.27
            ax.plot([u, u+.035, u+.07], [1.24]*3, transform=ax.transAxes,
                    clip_on=False, markevery=[1], **line, **symbol)
            ax.text(u+.083, 1.24, f"{float(points[0]['Ea_eV']):.3f}", transform=ax.transAxes,
                    va="center", fontsize=13, weight="bold")
    save(fig, "profiles", handles)
