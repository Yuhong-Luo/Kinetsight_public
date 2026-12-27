"""Plot a recorded GP acquisition against an independent DFT CI-NEB path.
Use --model /path/to/mace-mpa-0-medium.model to rebuild the source CSV.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'data/ts_search'
CASES = {
    "ch_diffusion": ("CH diffusion", "I/sweeps/EW10/111_n15", "I/sweeps/direct/15", 15, 12, 8),
    "nicu9": ("C–H activation on NiCu", "III/EW10", "nicu9_cineb.traj", 9, 15, 4),
    "nicu": ("C–H activation on NiCu", "III/sweeps/EW10/111_n23", "III/sweeps/direct/23", 23, 19, 10),
}


def basename(case):
    return HERE / f"{case}_acquisition"


def displacement(image, origin):
    from ase.geometry import find_mic
    return find_mic(image.positions - origin.positions, origin.cell, origin.pbc)[0].ravel()


def path_coordinate(images):
    xyz = np.array([displacement(image, images[0]) for image in images])
    distances = np.r_[0., np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
    return xyz, distances / distances[-1]


def project(xyz, path, s):
    segments = np.diff(path, axis=0)
    t = np.clip(np.sum((xyz - path[:-1]) * segments, axis=1) /
                np.sum(segments**2, axis=1), 0., 1.)
    i = np.linalg.norm(xyz - (path[:-1] + t[:, None] * segments), axis=1).argmin()
    return s[i] + t[i] * (s[i+1] - s[i])


def extract(model, case):
    import torch
    from ase.io import read
    from mace.calculators import MACECalculator

    _, run_name, ref_name, nimages, iteration, selected = CASES[case]
    run = ROOT / run_name
    reference = ROOT / ref_name
    with (run / "path_history.csv").open() as f:
        records = [row for row in csv.DictReader(f) if int(row["path_id"]) == iteration - 1]
    snapshots = read(run / "path_history.traj", ":")
    # Endpoint frames lack iteration tags; locate the matching interior frame.
    first = next(i-1 for i, a in enumerate(snapshots)
                 if a.info.get("iteration") == iteration - 1 and a.info.get("label") == 1)
    images = snapshots[first:first + len(records)]
    path, s = path_coordinate(images)
    e = np.array([float(row["energy_ev"]) for row in records])
    u = np.array([float(row["uncertainty_ev"]) for row in records])
    np.testing.assert_allclose(e, [a.get_potential_energy() for a in images], atol=1e-8, rtol=0)
    d = np.array([float(row["path_distance_ang"]) for row in records])
    np.testing.assert_allclose(s, d/d[-1])
    log = (run / "run.log").read_text()
    assert f"BO iter {iteration}: acquisition picked image {selected} " in log
    assert max(u[1:-1]) < .05
    score = (e-e[0]+u)[1:-1]
    chosen = 1 + score.argmax()
    assert chosen == selected

    torch.set_num_threads(1)
    calc = MACECalculator(model_paths=str(model), device="cpu", default_dtype="float32")
    mace = []
    for image in images:
        a = image.copy()
        a.calc = calc
        mace.append(a.get_potential_energy())
    residual = [float(row["delta_residual_ev"]) for row in records[1:-1]]
    np.testing.assert_allclose(np.abs(np.array(mace[1:-1])-e[1:-1]), residual, atol=5e-4, rtol=0)
    # These runs append one new DFT structure per iteration after initialization.
    entry = iteration + 1
    assert f"BO iter {iteration}: START (n_train={entry})" in log
    train = read(run / "training_set.traj", ":")
    np.testing.assert_allclose(train[entry].positions, images[chosen].positions, atol=1e-8, rtol=0)
    if case == "nicu9":
        ci = read(HERE / ref_name, ":")
    else:
        ci = read(reference / "final_band.traj", ":")
    assert len(ci) == len(images) == nimages
    for i in (0, -1):
        np.testing.assert_allclose(ci[i].positions, images[i].positions)
    ci_path, ci_s = path_coordinate(ci)
    # Compare both paths on one coordinate without forcing their peaks to coincide.
    s = np.array([project(xyz, ci_path, ci_s) for xyz in path])
    assert np.all(np.diff(s) > 0)
    rows = [(f"bo{iteration}", i, s[i], e[i]-e[0], mace[i]-mace[0], u[i],
             score[i-1] if 0 < i < len(s)-1 else "", "") for i in range(len(s))]
    for i, a in enumerate(train[:entry+1]):
        chosen_or_prior = "selected_dft" if i == entry else "prior_dft"
        coord = s[chosen] if i == entry else project(displacement(a, ci[0]), ci_path, ci_s)
        rows.append((chosen_or_prior, i, coord, "", "", "", "", a.get_potential_energy()-e[0]))
    for i, (x, a) in enumerate(zip(ci_s, ci)):
        mace_ref = ""
        if case in ("nicu", "nicu9"):
            geometry = a.copy()
            geometry.calc = calc
            mace_ref = geometry.get_potential_energy() - mace[0]
        rows.append(("ci_neb", i, x, "", mace_ref, "", "", a.get_potential_energy()-e[0]))
    with basename(case).with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("series", "index", "coordinate", "gp_relative_eV", "mace_relative_eV",
                         "logged_uncertainty_eV", "relative_ucb_eV", "dft_relative_eV"))
        writer.writerows(rows)


def display_grid(x):
    return np.union1d(x, np.linspace(x[0], x[-1], 501))


def smooth_ucb(ax, x, interior, linewidth, markersize):
    # The fixed endpoints are plotted at zero and excluded from candidate scoring.
    grid = display_grid(x)
    curve = PchipInterpolator(x, np.r_[0., interior, 0.])(grid)
    ax.plot(grid, curve, "-", color="#842592", lw=linewidth)
    ax.plot(x[1:-1], interior, "o", color="#1f77b4", mec="white", mew=.8, ms=markersize, zorder=3)


def make_panel(case="ch_diffusion"):
    name, _, _, _, iteration, selected = CASES[case]
    data = np.genfromtxt(basename(case).with_suffix(".csv"), names=True, dtype=None, encoding="utf-8", delimiter=",")
    bo = data[data["series"] == f"bo{iteration}"]
    ref = data[data["series"] == "ci_neb"]
    prior = data[data["series"] == "prior_dft"]
    query = data[data["series"] == "selected_dft"][0]
    x, gp, u = bo["coordinate"], bo["gp_relative_eV"], bo["logged_uncertainty_eV"]
    fig, (ax, acq) = plt.subplots(2, 1, sharex=True, figsize=(6.1, 4.4),
                                  gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(left=.15, right=.98, top=.89, bottom=.14, hspace=.12)
    nine_images = case == "nicu9"
    band_color = "#42babc" if nine_images else "#9edae5"
    grid = display_grid(x) if nine_images else x
    mean = PchipInterpolator(x, gp)(grid) if nine_images else gp
    width = PchipInterpolator(x, u)(grid) if nine_images else u
    ax.fill_between(grid, mean-width, mean+width, color=band_color, alpha=.85 if nine_images else .7,
                    lw=0, label="GP uncertainty (±2σ)")
    if nine_images:
        logo_file = HERE / "botorch_logo.png"  # third-party logo, not distributed
        if logo_file.exists():
            logo = ax.inset_axes([.02, .84, .23, .11])
            logo.imshow(plt.imread(logo_file))
            logo.set_axis_off()
    ref_x, dft = ref["coordinate"], ref["dft_relative_eV"]
    ref_grid = display_grid(ref_x) if nine_images else ref_x
    dft_curve = PchipInterpolator(ref_x, dft)(ref_grid) if nine_images else dft
    ax.plot(ref_grid, dft_curve, color="#222222", lw=1.35,
            label="DFT CI-NEB")
    saddle = ref[ref["dft_relative_eV"].argmax()]
    ax.scatter(saddle["coordinate"], saddle["dft_relative_eV"], s=175 if nine_images else 92, facecolors="none",
               edgecolors="#222222", linewidths=1, zorder=7)
    ax.annotate("CI-NEB saddle", (saddle["coordinate"], saddle["dft_relative_eV"]),
                xytext=(12, 24) if nine_images else (4, 22), textcoords="offset points", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": .7,
                            "relpos": (0., 0.)})
    baseline = ref if case in ("nicu", "nicu9") else bo
    mace_x, mace = baseline["coordinate"], baseline["mace_relative_eV"]
    mace_grid = ref_grid if nine_images else mace_x
    mace_curve = PchipInterpolator(mace_x, mace)(mace_grid) if nine_images else mace
    ax.plot(mace_grid, mace_curve, "--", color="#e66101",
            lw=1.6, label="MACE on CI-NEB path" if case in ("nicu", "nicu9") else "MACE")
    ax.plot(grid, mean, "o-", markevery=np.searchsorted(grid, x).tolist(), ms=7 if nine_images else 3.4, lw=1.3 if nine_images else 1.7,
            color="#1f77b4", label="MACE + GP", **(dict(mec="white", mew=.8, zorder=5) if nine_images else {}))
    if nine_images:
        # Pair predictions at the same BO geometry for each correction arrow.
        for index, bend in [(2, -.14), (4, .14), (7, -.14)]:
            point = bo[bo["index"] == index][0]
            s = point["coordinate"]
            start = (s, point["mace_relative_eV"])
            end = (s, point["gp_relative_eV"])
            ax.plot(*start, marker="_", ms=5, color="#e66101", zorder=4)
            arrow = ax.annotate("", xy=end, xytext=start, zorder=5,
                                arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.8,
                                                mutation_scale=13, shrinkA=1,
                                                shrinkB=10 if index == selected else 6,
                                                connectionstyle=f"arc3,rad={bend}"))
            arrow.arrow_patch.set_gid(f"gp-correction-image-{index}")
    ax.scatter(prior["coordinate"], prior["dft_relative_eV"], marker="s", s=62 if nine_images else 29,
               facecolors="#ffd166" if nine_images else "#007481", edgecolors="#222222" if nine_images else "white",
               linewidths=1.1 if nine_images else .6, zorder=4, label="Prior DFT (projected)")
    ax.scatter(query["coordinate"], query["dft_relative_eV"], marker="D", s=62 if nine_images else 43,
               color="#d62728", edgecolors="white", linewidths=.8 if nine_images else .7, zorder=8 if nine_images else 6, label="Selected DFT")
    if case != "nicu9":
        # Compare pre-query predictions with the VASP label at the same geometry.
        evaluation = bo[bo["index"] == selected][0]
        errors = 1000 * np.abs(np.array([evaluation["mace_relative_eV"],
                                          evaluation["gp_relative_eV"]]) - query["dft_relative_eV"])
        error_ax = ax.inset_axes([.17, .77 if case == "nicu" else .08, .24, .14])
        error_ax.barh([1, 0], errors, color=["#e66101", "#1f77b4"], height=.32)
        error_ax.set(xlim=(0, max(errors)*1.32), ylim=(-.5, 1.5), xticks=[],
                     yticks=[1, 0], yticklabels=["MACE", "MACE + GP"])
        error_ax.tick_params(axis="y", labelsize=8, length=0, pad=4)
        error_ax.spines[:].set_visible(False)
        error_ax.set_title(f"Image {selected}  |  absolute error (meV)", loc="left", fontsize=8, pad=1)
        for y, error in zip([1, 0], errors):
            value = f"{error:.1f}" if error < 10 else f"{error:.0f}"
            error_ax.annotate(value, (error, y), xytext=(3, 0),
                              textcoords="offset points", va="center", fontsize=8)
    score = bo["relative_ucb_eV"][1:-1]
    if nine_images:
        smooth_ucb(acq, x, score, linewidth=1.6, markersize=7)
    else:
        acq.plot(x[1:-1], score, "o-", color="#842592", ms=3.5, lw=1.45)
        # Fixed endpoints are excluded from acquisition; zero is a display convention.
        acq.plot(x[:2], [0, score[0]], "--", color="#842592", lw=1)
        acq.plot(x[-2:], [score[-1], 0], "--", color="#842592", lw=1)
    acq.plot(x[[0, -1]], [0, 0], "o", mfc="white", mec="#1f77b4" if nine_images else "#842592", mew=1.3 if nine_images else 1, ms=5.5 if nine_images else 4, zorder=3,
             label="Fixed endpoints (set to 0)")
    if not nine_images:
        acq.legend(loc="upper left", fontsize=7.5, frameon=False, handlelength=1)
    acq.scatter(query["coordinate"], max(score), marker="*", s=170 if nine_images else 115, color="#f5cb59",
                edgecolors="#343434", linewidths=.65, zorder=4)
    acq.annotate(f"Image {selected}", (query["coordinate"], max(score)), xytext=(9, 0),
                 textcoords="offset points", va="center", fontsize=9)
    ax.set(ylabel="Relative energy (eV)", ylim=(-1.03, max(1.59, max(prior["dft_relative_eV"])+.14)))
    if nine_images:
        ax.set_ylim(bottom=min(baseline["mace_relative_eV"].min(), (gp-u).min(),
                               prior["dft_relative_eV"].min()) - .1)
    ax.set_title(f"{name}  ·  BO round {iteration}", loc="left", fontsize=11)
    acq.set(xlabel="Normalized CI-NEB reaction coordinate", ylabel="UCB (eV)", xticks=np.linspace(0,1,6),
            xlim=(-.025,1.025), ylim=(min(0,min(score))-.1, max(score)+.15), yticks=[0, .5, 1] if case in ("nicu", "nicu9") else [-.5, 0, .5])
    for axis in (ax, acq):
        axis.spines[["top","right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e4e7e9", lw=.55)
    return fig


def standalone(case="ch_diffusion"):
    plt.rcParams.update({"font.family":"Arial", "font.size":10, "pdf.fonttype":42, "svg.fonttype":"none"})
    fig = make_panel(case)
    ax = fig.axes[0]
    fig.set_size_inches(6.1, 4.9)
    fig.subplots_adjust(top=.79)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 3, 0, 4, 5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
               ncol=3, frameon=False, fontsize=9, columnspacing=1.2)
    for fmt in ("png", "pdf", "svg"):
        fig.savefig(basename(case).with_suffix(f".{fmt}"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--case", choices=CASES, default="nicu9")
    args = parser.parse_args()
    if args.model:
        extract(args.model, args.case)
    standalone(args.case)
