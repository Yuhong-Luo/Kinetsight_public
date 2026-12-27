"""Run each fig_*.py with Python, matplotlib, numpy and scipy. Data are local snapshots."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 11, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .75, "mathtext.fontset": "stix"})

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def layout(profiles=False):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    fig.subplots_adjust(left=.084, right=.98, top=.86 if profiles else .94,
                        bottom=.18, hspace=.99 if profiles else .53, wspace=.24)
    for label, ax in zip("abcd", axes.flat):
        ax.text(-.158, 1.5 if profiles else 1.04, label, transform=ax.transAxes,
                weight="bold", fontsize=13, va="center", ha="center")
        ax.set_axisbelow(True)
        ax.grid(axis="both" if profiles else "y", color="#dddddd", lw=.45)
    return fig, axes.flat

def save(fig, name, handles):
    fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center",
               bbox_to_anchor=(.5, .035), handlelength=2.1)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(ROOT / f"fig_{name}.{ext}", dpi=600)
    plt.close(fig)

def bars(group):
    images = group == "images"
    ticks = [7, 9, 15, 23] if images else [111, 331, 771, 991]
    cases = {"C-C coupling": "#4f97b5", "Cu migration": "#76a776",
             "NiCu CH activation": "#c77f43", "RhCu coupling": "#9275aa"}
    methods = ["KinetSight", "CatLearn ML-NEB", "ASE CI-NEB"]
    calls = {(r["case"], int(r["x"]), r["method"]): int(r["dft_calls"])
             for r in rows("benchmark_calls_converged_source.csv")
             if r["group"] == group and r["converged"] == "True"}
    if images:
        # RhCu EW10×, job 23302472. Count training structures, including endpoints.
        key = ("RhCu coupling", 7, "KinetSight")
        ew = next(r for r in rows("source_data.csv") if r["setting"] == "10×")
        assert calls[key] == 22 and ew["converged"] == "True"
        calls[key] = int(ew["dft_training_structures"])
        assert calls[key] == 81

    fig, axes = layout()
    reductions = [[], []]
    for i, (ax, (case, color)) in enumerate(zip(axes, cases.items())):
        limit = max(n for (c, _, m), n in calls.items() if c == case and m != methods[2]) * 1.34 + 3
        ax.set(xlim=(-.42, 3.42), ylim=(0, limit), title=case,
               xlabel="Number of images" if images else "K-points")
        ax.set_xticks(range(4), ticks if images else [1, 3, 7, 9])
        ax.set_yticks([0, 25, 50, 75] if limit < 110 else [0, 50, 100])
        if i % 2 == 0:
            ax.set_ylabel("DFT calls")
        for y in (.85, .90):
            ax.plot([-.018, .008], [y, y+.04], transform=ax.transAxes,
                    color="#333333", lw=1, clip_on=False)
        for j, x in enumerate(ticks):
            base = calls[case, x, methods[0]]
            for k, method in enumerate(methods):
                pos = j + .24*(k-1)
                n = calls.get((case, x, method))
                if n is None:
                    if i == 2 and x == 771 and k == 1:
                        ax.bar(pos, limit*.76, .22, color="white", edgecolor=color,
                               ls="--", hatch="//", alpha=.75)
                        ax.text(pos, limit*.78, "160+\n(fail)", ha="center", color=color,
                                fontsize=10, linespacing=.86)
                    continue
                height = limit*.88 if k == 2 else n
                ax.bar(pos, height, .22, color=[color, "white", "#4a4a4a"][k],
                       edgecolor="#222222" if k == 2 else color, lw=1.1, alpha=.78 if k==0 else 1)
                ax.text(pos, height + limit*.022, str(n), color=color if k<2 else "#222222",
                        ha="center", fontsize=10.5)
                if k:
                    reductions[k-1].append(100*(1-base/n))
                    ink = color if k == 1 else "white"
                    ratio = f"{n/base:.1f}×" if k == 1 else f"{n/base:.0f}×"
                    ax.text(pos, height*.44, ratio, rotation=90, weight="bold",
                            color=ink, fontsize=9, ha="center", va="center")
                    ax.plot(pos, height*.79, "<", color=ink, ms=3)
    assert list(map(len, reductions)) == ([16, 16] if images else [15, 4])
    for method, values in zip(methods[1:], reductions):
        print(method, len(values), f"{min(values):.1f}–{max(values):.1f}%")
    fig.text(.5, .021, "Labels inside CatLearn and CI-NEB bars: DFT-call ratio relative to KinetSight",
             color="#555555", ha="center", fontsize=9)
    save(fig, group, [Patch(facecolor="#aaaaaa", edgecolor="#777777", label="KinetSight"),
                      Patch(facecolor="white", edgecolor="#555555", label="CatLearn ML-NEB"),
                      Patch(facecolor="#4a4a4a", edgecolor="#222222", label="CI-NEB (above axis range; exact values shown)")])
