#!/usr/bin/env python3
"""Compare KinetSight, CI-NEB, and 10x/3x EW-CI-NEB call counts."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parent
CASES = ["C-C coupling", "Cu migration", "NiCu CH activation", "RhCu coupling"]
COLORS = dict(zip(CASES, ["#7fb6cc", "#9fc59f", "#e2a269", "#b8a5cc"]))
METHODS = ["KinetSight", "EW-CI-NEB (3×)", "EW-CI-NEB (10×)"]
METHOD_LABELS = {
    "KinetSight": "KinetSight (CI)",
    "EW-CI-NEB (3×)": "KinetSight (EW-CI)",
    "EW-CI-NEB (10×)": "KinetSight (EW-CI-10×)",
}
STYLES = {
    "KinetSight": dict(ls=(0, (1, 1.5)), marker="D", ms=4),
    "EW-CI-NEB (3×)": dict(ls="-", marker="*", ms=7),
    "EW-CI-NEB (10×)": dict(ls=(0, (4, 2)), marker="s", ms=4.5),
    "CI-NEB": dict(ls="None", marker="o", ms=5),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def short(value):
    return f"{value / 1000:.1f}k" if value >= 1000 else f"{int(value)}"


def draw(data, column, stem):
    data = data[data.method.isin(METHODS)]
    fig, axes = plt.subplots(2, 4, figsize=(13.8, 4.35))
    for row, (group, ticks, xlabel) in enumerate((
        ("kpoints", [111, 331, 771, 991], "K-points"),
        ("images", [7, 9, 15, 23], "Number of images"),
    )):
        for col, case in enumerate(CASES):
            ax = axes[row, col]
            panel = data[(data.case == case) & (data.group == group)]
            learned = panel[(panel.method != "CI-NEB") & (panel.status == "finished")]
            ymax = learned[column].max()
            if column == "dft_calls":
                ymax = max(ymax * 1.35, 10)
            else:
                ymax = max(ymax * 1.22, 1)

            for method in METHODS:
                sub = panel[(panel.method == method) & (panel.status == "finished")]
                if sub.empty:
                    continue
                pos = [ticks.index(int(v)) for v in sub.value]
                raw = sub[column].astype(float).tolist()
                shown = [min(v, ymax * 0.91) if column == "dft_calls" and method == "CI-NEB" else v
                         for v in raw]
                color = "#222222" if method == "CI-NEB" else COLORS[case]
                style = STYLES[method]
                ax.plot(pos, shown, color=color, lw=1.3, markerfacecolor="white" if method != "CI-NEB" else color,
                        markeredgecolor=color, markeredgewidth=0.9, label=method, **style)

            offsets={(0,0,0,16):(-10,0),(0,0,1,14):(9,-6),(0,2,1,18):(-10,-5),(0,2,2,16):(11,9),(0,2,3,17):(10,0),(0,3,0,23):(-10,0),(1,0,0,16):(-10,0),(1,0,1,16):(-10,10),(1,0,2,16):(10,-6),(1,2,2,26):(-10,-7),(1,3,0,27):(-9,5),(1,3,1,23):(10,-5),(1,3,2,35):(-4,16),(1,3,2,27):(10,-4),(1,3,3,27):(10,-4)}
            for x,t in enumerate(ticks):
                vals=sorted(set(learned.loc[learned.value==t,column]))
                for i,v in enumerate(vals):
                    dx,dy=(0,8) if i==len(vals)-1 else (0,-8) if i==0 else (10,0)
                    dx,dy=offsets.get((row,col,x,v),(dx,dy))
                    ax.annotate(short(v),(x,v),xytext=(dx,dy),textcoords='offset points',fontsize=7.2,color=COLORS[case],ha='center',va='center',bbox=dict(fc='white',ec='none',pad=0.15))
            unfinished = panel[panel.status != "finished"]
            for _, item in unfinished.iterrows():
                label = "running" if item.status == "running" else "NC"
                ax.text(ticks.index(int(item.value)), ymax * 0.08, label, rotation=90,
                        fontsize=6.5, color="#888888", ha="center", va="bottom")

            ax.set_xticks(range(4), [str(t)[0] if group == "kpoints" else str(t) for t in ticks])
            ax.set_xlim(-0.35, 3.3)
            ax.set_ylim(0, ymax)
            ax.set_xlabel(xlabel, fontsize=10.5)
            if col == 0:
                ax.set_ylabel("DFT calls" if column == "dft_calls" else r"MLP calls ($\times 10^3$)", fontsize=10.5)
            if column == "mlp_calls":
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))
            if row == 0:
                ax.set_title(case, fontsize=12, pad=5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
            ax.grid(axis="y", color="#eeeeee", lw=0.55)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend([by_label[m] for m in METHODS if m in by_label],
               [METHOD_LABELS[m] for m in METHODS if m in by_label], loc="lower center", ncol=3,
               frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.055, right=0.995, top=0.89, bottom=0.23, wspace=0.29, hspace=0.84)
    for suffix, kwargs in {"png": {"dpi": 600}, "pdf": {}, "svg": {}}.items():
        fig.savefig(ROOT / f"{stem}.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


data=pd.read_csv(ROOT/'source_data/figures/dft_call_benchmarks/ci_ew10x_ew3x_calls_source.csv')
draw(data,'dft_calls','S_dft_calls_series')
