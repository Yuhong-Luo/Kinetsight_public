from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from ase.io import read


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "Liberation Sans",
]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


OUT = Path(__file__).resolve().parent
CINEB_DATA = OUT / "ch_diffusion_cineb_111_20260705"
KINETSIGHT_DATA = OUT / "ch_diffusion_kinetsight_111_residual_data"
N_IMAGES = 9


def flattened_positions(images) -> np.ndarray:
    return np.array([atoms.get_positions().reshape(-1) for atoms in images])


def fit_pca(train: np.ndarray):
    mean = train.mean(axis=0)
    centered = train - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return mean, vt[:2].T


def cumulative_distance(images) -> np.ndarray:
    coords = np.array([atoms.get_positions() for atoms in images])
    seg = np.linalg.norm(np.diff(coords, axis=0), axis=(1, 2))
    return np.concatenate([[0.0], np.cumsum(seg)])


def curved_path(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    x = 0.08 + 0.84 * t
    y = 0.23 * np.cos(np.pi * (t + 0.03)) - 0.025
    y += 0.045 * np.sin(2.65 * np.pi * t)
    return np.column_stack([x, y])


def path_normal(t: np.ndarray) -> np.ndarray:
    eps = 1e-4
    p1 = curved_path(np.clip(np.asarray(t, dtype=float) + eps, 0.0, 1.0))
    p0 = curved_path(np.clip(np.asarray(t, dtype=float) - eps, 0.0, 1.0))
    tangent = p1 - p0
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    norm = np.linalg.norm(normal, axis=1)
    norm[norm == 0.0] = 1.0
    return normal / norm[:, None]


def project_to_reference_path(points: np.ndarray, ref_path: np.ndarray, ref_t: np.ndarray):
    out_s = []
    out_y = []
    for p in points:
        best = None
        for i in range(len(ref_path) - 1):
            a = ref_path[i]
            b = ref_path[i + 1]
            ab = b - a
            denom = float(np.dot(ab, ab))
            t = 0.0 if denom == 0.0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
            q = a + t * ab
            d = p - q
            dist2 = float(np.dot(d, d))
            if best is None or dist2 < best[0]:
                normal = np.array([-ab[1], ab[0]], dtype=float)
                n_norm = float(np.linalg.norm(normal))
                sign = 1.0 if n_norm == 0.0 else np.sign(np.dot(d, normal) / n_norm)
                best = (dist2, ref_t[i] + t * (ref_t[i + 1] - ref_t[i]), sign)
        out_s.append(best[1])
        out_y.append(best[2] * np.sqrt(best[0]))
    return np.asarray(out_s), np.asarray(out_y)


@dataclass
class SchematicMapper:
    mean: np.ndarray
    basis: np.ndarray
    ref_pca: np.ndarray
    ref_t: np.ndarray
    y_scale: float

    @classmethod
    def fit(cls, reference_path, calibration_images):
        ref_flat = flattened_positions(reference_path)
        mean, basis = fit_pca(ref_flat)
        ref_pca = (ref_flat - mean) @ basis
        ref_t = cumulative_distance(reference_path)
        ref_t = ref_t / ref_t[-1]

        if calibration_images:
            cal_flat = flattened_positions(calibration_images)
            cal_pca = (cal_flat - mean) @ basis
            _, cal_y = project_to_reference_path(cal_pca, ref_pca, ref_t)
            y_scale = float(np.percentile(np.abs(cal_y), 94))
        else:
            y_scale = 1.0
        if y_scale == 0.0:
            y_scale = 1.0
        return cls(mean=mean, basis=basis, ref_pca=ref_pca, ref_t=ref_t, y_scale=y_scale)

    def map_images(self, images):
        flat = flattened_positions(images)
        pca = (flat - self.mean) @ self.basis
        s, y = project_to_reference_path(pca, self.ref_pca, self.ref_t)
        s = np.clip(s, 0.0, 1.0)
        offsets = np.clip(y / self.y_scale, -1.0, 1.0) * 0.23
        return curved_path(s) + path_normal(s) * offsets[:, None]

    def map_path(self):
        return curved_path(self.ref_t)


def soft_energy_cmap():
    return LinearSegmentedColormap.from_list(
        "soft_energy",
        [
            "#76a9d6",
            "#99cfc9",
            "#c9dfb2",
            "#f5efbd",
            "#f8d6a0",
            "#eba978",
            "#d47766",
            "#b84a5d",
        ],
        N=256,
    )


def force_cmap():
    return LinearSegmentedColormap.from_list(
        "force_residual",
        ["#f7fbff", "#d7ecf2", "#b7d9c4", "#f5efbd", "#f5c979", "#de785f", "#a5284c"],
        N=256,
    )


def energy_landscape(xx, yy, final_xy, final_energy):
    dense_t = np.linspace(0.0, 1.0, 280)
    dense_xy = curved_path(dense_t)
    dense_e = np.interp(dense_t, np.linspace(0.0, 1.0, len(final_energy)), final_energy)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    diff = points[:, None, :] - dense_xy[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    sigma2 = 0.055**2
    weights = np.exp(-dist2 / (2.0 * sigma2))
    weights_sum = np.sum(weights, axis=1) + 1e-12
    local_e = (weights @ dense_e) / weights_sum
    d2_soft = np.sum(weights * dist2, axis=1) / weights_sum
    z = local_e + 3.4 * d2_soft

    for center, amp, width in (
        (final_xy[0], -0.34, 0.018),
        (final_xy[-1], -0.36, 0.018),
        (final_xy[int(np.argmax(final_energy))], 0.36, 0.020),
        ((0.23, -0.31), -0.24, 0.035),
        ((0.72, 0.23), -0.18, 0.040),
        ((0.47, 0.34), 0.24, 0.050),
    ):
        center = np.asarray(center, dtype=float)
        dd = np.sum((points - center) ** 2, axis=1)
        z += amp * np.exp(-dd / width)
    return z.reshape(xx.shape)


def residual_landscape(xx, yy, sample_xy, sample_residual, path_xy):
    points = np.column_stack([xx.ravel(), yy.ravel()])
    samples = np.asarray(sample_xy, dtype=float)
    residual = np.asarray(sample_residual, dtype=float)
    diff = points[:, None, :] - samples[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    sigma2 = 0.075**2
    weights = np.exp(-dist2 / (2.0 * sigma2))
    weights += 0.018 / (dist2 + 0.026**2)
    weighted = (weights @ residual) / (np.sum(weights, axis=1) + 1e-12)

    path_diff = points[:, None, :] - path_xy[None, :, :]
    nearest_path = np.min(np.sum(path_diff * path_diff, axis=2), axis=1)
    trust = np.exp(-nearest_path / (2.0 * 0.28**2))
    background = float(np.median(residual))
    return (trust * weighted + (1.0 - trust) * background).reshape(xx.shape)


def grid_for(items):
    xy = np.vstack(items)
    return (
        -0.06,
        1.06,
        float(xy[:, 1].min()) - 0.13,
        float(xy[:, 1].max()) + 0.13,
    )


def history_surface(histories_xy, final_xy, final_energy, *, x_points=None, limits=None):
    if limits is None:
        xmin, xmax, ymin, ymax = grid_for(
            [final_xy, histories_xy.reshape(-1, 2)] + ([] if x_points is None else [x_points])
        )
    else:
        xmin, xmax, ymin, ymax = limits
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 390), np.linspace(ymin, ymax, 285))
    zz = energy_landscape(xx, yy, final_xy, final_energy)
    return xx, yy, zz


def energy_style_for(surfaces):
    z_all = np.concatenate([np.ravel(surface[2]) for surface in surfaces])
    z_center = float(np.nanmedian(z_all))
    z_scale = float(np.nanpercentile(np.abs(z_all - z_center), 66))
    if z_scale == 0.0:
        z_scale = 1.0
    transformed = [np.arcsinh((surface[2] - z_center) / z_scale) * 0.86 for surface in surfaces]
    return {
        "center": z_center,
        "scale": z_scale,
        "color_min": float(min(np.nanmin(z) for z in transformed)),
        "color_max": float(max(np.nanmax(z) for z in transformed)),
        "contour_min": float(min(np.nanpercentile(surface[2], 1) for surface in surfaces)),
        "contour_max": float(max(np.nanpercentile(surface[2], 99) for surface in surfaces)),
    }


def transform_energy_for_color(zz, energy_style):
    return np.arcsinh((zz - energy_style["center"]) / energy_style["scale"]) * 0.86


def draw_labels(ax, final_xy, final_energy, *, label_fs=True):
    barrier_idx = int(np.argmax(final_energy))
    ax.scatter(
        final_xy[barrier_idx, 0],
        final_xy[barrier_idx, 1],
        s=42,
        facecolor="white",
        edgecolor="#1f77b4",
        linewidth=0.95,
        zorder=12,
    )
    labels = [("IS", 0, 0.055), ("TS", barrier_idx, 0.058)]
    if label_fs:
        labels.append(("FS", -1, -0.052))
    for text, idx, dy in labels:
        ax.text(
            final_xy[idx, 0],
            final_xy[idx, 1] + dy,
            text,
            ha="center",
            va="center",
            fontsize=6,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec="0.25", lw=0.55),
            zorder=13,
        )


def draw_history_panel(
    ax,
    histories_xy,
    final_xy,
    final_energy,
    title,
    *,
    x_points=None,
    show_history_lines=True,
    surface=None,
    energy_style=None,
    limits=None,
):
    if surface is None:
        surface = history_surface(histories_xy, final_xy, final_energy, x_points=x_points, limits=limits)
    if energy_style is None:
        energy_style = energy_style_for([surface])

    xx, yy, zz = surface
    zz_color = transform_energy_for_color(zz, energy_style)
    color_levels = np.linspace(energy_style["color_min"], energy_style["color_max"], 260)
    contour_levels = np.linspace(energy_style["contour_min"], energy_style["contour_max"], 34)

    cf = ax.contourf(xx, yy, zz_color, levels=color_levels, cmap=soft_energy_cmap(), antialiased=True)
    ax.contour(xx, yy, zz, levels=contour_levels, colors="0.17", linewidths=0.30, alpha=0.58)

    if show_history_lines:
        for i, xy in enumerate(histories_xy[:-1]):
            progress = i / max(len(histories_xy) - 2, 1)
            ax.plot(
                xy[:, 0],
                xy[:, 1],
                "--",
                color="#3a464a",
                lw=0.42 + 0.16 * progress,
                alpha=1.0,
                dashes=(2.1, 2.5),
                zorder=4,
            )

    if x_points is None:
        x_points = histories_xy[:, 1:-1, :].reshape(-1, 2)
    ax.scatter(
        x_points[:, 0],
        x_points[:, 1],
        marker="x",
        s=14,
        color="#263238",
        linewidth=0.52,
        alpha=0.80,
        zorder=6,
    )

    ax.plot(final_xy[:, 0], final_xy[:, 1], "-", color="#d7191c", lw=1.10, zorder=10)
    ax.scatter(
        final_xy[:, 0],
        final_xy[:, 1],
        s=16,
        color="#d7191c",
        edgecolor="white",
        linewidth=0.30,
        zorder=11,
    )
    draw_labels(ax, final_xy, final_energy)
    ax.set_title(title, fontsize=7.5, pad=3)
    return cf


def draw_residual_panel(ax, path_xy, train_xy, residual_values, final_energy, endpoint, title, *, limits=None):
    if limits is None:
        xmin, xmax, ymin, ymax = grid_for([path_xy, train_xy])
    else:
        xmin, xmax, ymin, ymax = limits
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 390), np.linspace(ymin, ymax, 285))
    zz = residual_landscape(xx, yy, train_xy, residual_values, path_xy)
    vmax = max(float(np.percentile(residual_values, 96)), float(np.max(residual_values)), 0.1)
    norm = Normalize(vmin=0.0, vmax=vmax)
    levels = np.linspace(0.0, vmax, 170)
    contour_levels = np.linspace(0.0, vmax, 24)
    cf = ax.contourf(xx, yy, zz, levels=levels, cmap=force_cmap(), norm=norm, extend="max")
    ax.contour(xx, yy, zz, levels=contour_levels, colors="0.20", linewidths=0.30, alpha=0.56)

    ax.plot(path_xy[:, 0], path_xy[:, 1], "-", color="#d7191c", lw=1.10, zorder=8)
    ax.scatter(
        path_xy[:, 0],
        path_xy[:, 1],
        s=16,
        color="#d7191c",
        edgecolor="white",
        linewidth=0.30,
        zorder=9,
    )
    ax.scatter(
        train_xy[:, 0],
        train_xy[:, 1],
        marker="x",
        s=31,
        color="#263238",
        linewidth=0.88,
        zorder=10,
    )
    ax.scatter(
        train_xy[:, 0],
        train_xy[:, 1],
        c=residual_values,
        cmap=force_cmap(),
        norm=norm,
        marker="x",
        s=24,
        linewidth=0.58,
        zorder=11,
    )
    draw_labels(ax, path_xy, final_energy)
    ax.set_title(title, fontsize=7.5, pad=3)
    return cf


def clean_axis(ax, *, limits=None):
    ax.set_xticks([])
    ax.set_yticks([])
    if limits is not None:
        xmin, xmax, ymin, ymax = limits
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_box_aspect((ymax - ymin) / (xmax - xmin))
    for spine in ax.spines.values():
        spine.set_linewidth(0.95)
        spine.set_color("0.08")


def grouped(images, n_images=N_IMAGES):
    if len(images) % n_images != 0:
        raise ValueError(f"Expected {n_images}-image groups, got {len(images)} frames")
    return [images[i : i + n_images] for i in range(0, len(images), n_images)]


def main():
    cineb_frames = read(CINEB_DATA / "ase-cineb.traj", ":")
    cineb_paths = grouped(cineb_frames)
    cineb_final = cineb_paths[-1]
    cineb_mapper = SchematicMapper.fit(cineb_final, [atoms for path in cineb_paths for atoms in path])
    cineb_xy = np.asarray([cineb_mapper.map_images(path) for path in cineb_paths])
    cineb_final_xy = cineb_mapper.map_path()
    cineb_energy = np.array([atoms.get_potential_energy() for atoms in cineb_final], dtype=float)
    cineb_energy = cineb_energy - cineb_energy[0]

    mlneb_final = read(KINETSIGHT_DATA / "ML-NEB.traj", ":")
    mlneb_history = grouped(read(KINETSIGHT_DATA / "path_history.traj", ":"))
    training = read(KINETSIGHT_DATA / "training_set.traj", ":")
    calibration = [atoms for path in mlneb_history for atoms in path] + training
    mlneb_mapper = SchematicMapper.fit(mlneb_final, calibration)
    mlneb_xy = np.asarray([mlneb_mapper.map_images(path) for path in mlneb_history])
    mlneb_final_xy = mlneb_mapper.map_path()
    training_xy = mlneb_mapper.map_images(training)
    mlneb_energy = np.array([atoms.get_potential_energy() for atoms in mlneb_final], dtype=float)
    mlneb_energy = mlneb_energy - mlneb_energy[0]

    residual = pd.read_csv(KINETSIGHT_DATA / "training_mace_minus_dft.csv")
    residual_values = residual["F_residual_max_atom_eV_per_A"].to_numpy(dtype=float)
    endpoint = residual["is_endpoint"].to_numpy(dtype=bool)

    shared_limits = grid_for(
        [
            cineb_xy.reshape(-1, 2),
            cineb_final_xy,
            mlneb_xy.reshape(-1, 2),
            mlneb_final_xy,
            training_xy,
        ]
    )
    cineb_surface = history_surface(cineb_xy, cineb_final_xy, cineb_energy, limits=shared_limits)
    mlneb_surface = history_surface(
        mlneb_xy,
        mlneb_final_xy,
        mlneb_energy,
        x_points=training_xy,
        limits=shared_limits,
    )
    shared_energy_style = energy_style_for([cineb_surface, mlneb_surface])

    fig = plt.figure(figsize=(10.35, 2.72), constrained_layout=True)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.030, 1.0, 0.030], wspace=0.045)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 3])]
    energy_cax = fig.add_subplot(gs[0, 2])
    residual_cax = fig.add_subplot(gs[0, 4])

    cf_energy = draw_history_panel(
        axes[0],
        cineb_xy,
        cineb_final_xy,
        cineb_energy,
        "ASE CI-NEB",
        surface=cineb_surface,
        energy_style=shared_energy_style,
        limits=shared_limits,
    )
    draw_history_panel(
        axes[1],
        mlneb_xy,
        mlneb_final_xy,
        mlneb_energy,
        "KinetSight ML-NEB",
        x_points=training_xy,
        show_history_lines=False,
        surface=mlneb_surface,
        energy_style=shared_energy_style,
        limits=shared_limits,
    )
    cf = draw_residual_panel(
        axes[2],
        mlneb_final_xy,
        training_xy,
        residual_values,
        mlneb_energy,
        endpoint,
        "GP force residual",
        limits=shared_limits,
    )
    for ax in axes:
        clean_axis(ax, limits=shared_limits)

    cb_energy = fig.colorbar(cf_energy, cax=energy_cax)
    cb_energy.set_label("shared projected energy", fontsize=6.5)
    cb_energy.ax.tick_params(labelsize=5.7, length=2.0, width=0.5)

    cb = fig.colorbar(cf, cax=residual_cax)
    cb.set_label(r"max force residual (eV A$^{-1}$)", fontsize=6.5)
    cb.ax.tick_params(labelsize=5.7, length=2.0, width=0.5)

    stem = OUT / "ch_diffusion_111_cineb_mlneb_gp_force_residual"
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")


if __name__ == "__main__":
    main()
