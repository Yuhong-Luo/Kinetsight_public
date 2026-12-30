"""Show four logged acquisition decisions from the nine-image NiCu run."""
import csv
import re

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from matplotlib.lines import Line2D

from plot_ch_diffusion_acquisition import HERE, ROOT, displacement, path_coordinate, project, smooth_ucb

RUN = ROOT / "III/EW10"
ROUNDS = {9: "Highest uncertainty", 10: "Highest UCB",
          14: "Repeated geometry", 15: "Highest UCB"}
PURPLE = "#842592"


def extract():
    log = (RUN / "run.log").read_text()
    chosen = dict((int(a), int(b)) for a, b in re.findall(
        r"BO iter (\d+): acquisition picked image (\d+)", log))
    assert "redirected structurally repeated image 4 -> 7" in log
    with (RUN / "path_history.csv").open() as f:
        history = list(csv.DictReader(f))
    frames = read(RUN / "path_history.traj", ":")
    train = read(RUN / "training_set.traj", ":")
    ci = read(HERE / "nicu9_cineb.traj", ":")
    path, arc = path_coordinate(ci)
    rows = []
    for n in ROUNDS:
        records = [r for r in history if int(r["path_id"]) == n-1]
        start = next(i-1 for i, a in enumerate(frames)
                     if a.info.get("iteration") == n-1 and a.info.get("label") == 1)
        band = frames[start:start+9]
        energies = np.array([float(r["energy_ev"]) for r in records])
        np.testing.assert_allclose(energies, [a.get_potential_energy() for a in band], rtol=0, atol=1e-8)
        pick = chosen[n]
        np.testing.assert_allclose(band[pick].positions, train[n+1].positions, rtol=0, atol=1e-8)
        u = np.array([float(r["uncertainty_ev"]) for r in records])
        gp = energies-energies[0]
        score = gp+u
        peak = 1 + score[1:-1].argmax()
        if n == 9:
            assert u.max() >= .05 and pick == u.argmax() and pick != peak
        elif n == 14:
            assert u.max() < .05 and (peak, pick) == (4, 7)
        else:
            assert u.max() < .05 and pick == peak
        coords = [project(displacement(a,ci[0]), path, arc) for a in band]
        assert np.all(np.diff(coords) > 0)
        for i, x in enumerate(coords):
            rows.append((n,i,x,gp[i],u[i],score[i] if 0<i<8 else "",int(i==peak),int(i==pick)))
    with (HERE / "nicu9_ucb_rounds.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["round","image","coordinate","gp_eV","unc_eV","ucb_eV","ucb_max","dft_query"])
        writer.writerows(rows)


def make_panel():
    data = np.genfromtxt(HERE / "nicu9_ucb_rounds.csv", names=True, delimiter=",")
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(6.1, 4.4))
    fig.subplots_adjust(left=.12, right=.975, top=.83, bottom=.15, wspace=.17, hspace=.51)
    for ax,(n,title) in zip(axes.flat, ROUNDS.items()):
        rr = data[data["round"]==n]
        x, s = rr["coordinate"], rr["ucb_eV"]
        smooth_ucb(ax, x, s[1:-1], linewidth=1.5, markersize=6)
        ax.scatter(x[[0,-1]],[0,0],s=22,facecolors="white",edgecolors="#1f77b4",linewidth=1.2,zorder=3)
        peak = rr[rr["ucb_max"]==1][0]
        q = rr[rr["dft_query"]==1][0]
        ax.scatter(q["coordinate"],q["ucb_eV"],s=165,facecolors="none",
                   edgecolors="#c73535",lw=1.7,zorder=6)
        ax.scatter(peak["coordinate"],peak["ucb_eV"],marker="*",s=95,
                   color="#f5cb59",edgecolor="#383838",lw=.65,zorder=5)
        ax.annotate(f'img {int(q["image"])}',(q["coordinate"],q["ucb_eV"]),
                    xytext=(6,-12) if n == 9 else (7,3),
                    textcoords="offset points",fontsize=8,color="#922626")
        ax.set_title(f"Round {n} · {title}",loc="left",fontsize=10,pad=3)
        ax.set(xlim=(-.025,1.045),ylim=(-.07,1.34),yticks=[0,.5,1],xticks=[0,.5,1],
               xticklabels=["0","0.5","1"])
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=9,length=3)
        ax.grid(axis="y",color="#e4e7e9",lw=.55)
    fig.text(.018,.48,"UCB (eV)",rotation=90,ha="center",va="center",fontsize=11)
    fig.text(.55,.024,"Normalized CI-NEB reaction coordinate",ha="center",fontsize=11)
    handles=[Line2D([],[],ls="",marker="*",ms=10,mfc="#f5cb59",mec="#383838",mew=.65,label="UCB maximum"),
             Line2D([],[],ls="",marker="o",ms=8,mfc="white",mec="#c73535",mew=1.35,label="DFT query")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.56,.958),ncol=2,
               fontsize=9,frameon=False,handlelength=1.1,columnspacing=1.5)
    return fig
