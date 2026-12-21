import math
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from Run_MonteCarlo import WorldGenConfig
from BenchmarkRunner import generate_mc_world
from SimpleWorld import World


AIAA_RC_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,   # Embed TrueType fonts (required by AIAA PDF checks)
    "ps.fonttype": 42,
}


def _extract_circle(obs) -> tuple[np.ndarray, float]:
    """Safely read center and radius from CircularObstacle."""
    center = getattr(obs, "c", getattr(obs, "center", None))
    radius = getattr(obs, "r", getattr(obs, "radius", None))
    if center is None or radius is None:
        raise AttributeError(f"Unsupported obstacle attributes on {type(obs).__name__}")
    return np.asarray(center, dtype=np.float64), float(radius)


def plot_world_on_ax(
    ax: plt.Axes,
    world: World,
    world_cfg: Optional[WorldGenConfig] = None,
    title: Optional[str] = None,
    units: str = "ft",
    show_clearance: bool = False,
    show_obstacle_ids: bool = False,
    trajectories: Optional[dict[str, np.ndarray]] = None,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
) -> None:
    """Renders a single World onto an existing Matplotlib Axes."""
    (x_min, x_max), (y_min, y_max) = world.Bounds
    start = np.asarray(world.Start, dtype=np.float64)
    goal = np.asarray(world.Goal, dtype=np.float64)

    # Obstacles (grayscale-safe slate fill + dark outline)
    for idx, obs in enumerate(world.Obstacles or []):
        center, radius = _extract_circle(obs)
        ax.add_patch(
            Circle(
                (center[0], center[1]),
                radius,
                facecolor="#9aa5b1",
                edgecolor="#2f3640",
                linewidth=0.7,
                alpha=0.85,
                zorder=2,
            )
        )
        if show_obstacle_ids:
            ax.text(
                center[0],
                center[1],
                str(idx),
                ha="center",
                va="center",
                fontsize=6.5,
                color="#111111",
                zorder=5,
            )

    # Optional debug overlay: start/goal clearance zones
    if show_clearance and world_cfg is not None:
        for pt in (start, goal):
            ax.add_patch(
                Circle(
                    (pt[0], pt[1]),
                    world_cfg.start_goal_clearance,
                    facecolor="none",
                    edgecolor="#7f8c8d",
                    linestyle="--",
                    linewidth=0.7,
                    zorder=1,
                )
            )

    # Optional planner trajectories for debugging failed/interesting trials
    if trajectories:
        for label, traj in trajectories.items():
            pts = np.asarray(traj, dtype=np.float64)
            if pts.ndim == 2 and len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], linewidth=1.2, label=label, zorder=4)

    # Start and goal use distinct shapes + colors so they survive B&W printing
    ax.scatter(
        start[0], start[1],
        s=36, marker="o", facecolor="#1b9e77", edgecolor="black",
        linewidth=0.6, zorder=6,
    )
    ax.scatter(
        goal[0], goal[1],
        s=64, marker="*", facecolor="#d95f02", edgecolor="black",
        linewidth=0.5, zorder=6,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)

    unit_str = f" ({units})" if units else ""
    if show_xlabel:
        ax.set_xlabel(f"X Position{unit_str}")
    if show_ylabel:
        ax.set_ylabel(f"Y Position{unit_str}")
    if title:
        ax.set_title(title, pad=4)


def plot_mc_trials(
    world_cfg: WorldGenConfig,
    trial_indices: list[int],
    base_seed: int = 42,
    output_dir: Optional[Path] = None,
    prefix: str = "mc_worlds",
    mode: str = "grid",               # "grid" for paper panel, "individual" for one file per trial
    ncols: int = 3,
    units: str = "ft",
    debug: bool = False,              # turns on obstacle IDs, clearance rings, and seed in titles
    save_formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 300,
    show: bool = False,
) -> list[Path]:
    """
    Reconstructs and plots specific Monte Carlo trials outside the benchmark loop.
    Matches run_planner_benchmark's seed mapping: trial_seed = base_seed + trial_idx.
    """
    out_dir = Path(output_dir) if output_dir else (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b9e77",
               markeredgecolor="black", markeredgewidth=0.6, markersize=6, label="Start"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#d95f02",
               markeredgecolor="black", markeredgewidth=0.5, markersize=8, label="Goal"),
        Patch(facecolor="#9aa5b1", edgecolor="#2f3640", linewidth=0.7, label="Obstacle"),
    ]
    if debug:
        legend_handles.append(
            Line2D([0], [0], color="#7f8c8d", linestyle="--", linewidth=0.8, label="Clearance Zone")
        )

    with plt.rc_context(AIAA_RC_PARAMS):
        if mode == "individual":
            for trial_idx in trial_indices:
                seed = base_seed + trial_idx
                world = generate_mc_world(world_cfg, seed=seed)
                n_obs = len(world.Obstacles or [])

                fig, ax = plt.subplots(figsize=(3.25, 3.45))  # AIAA single-column width
                title = (
                    f"Trial {trial_idx} (Seed {seed}, N={n_obs})"
                    if debug
                    else f"Trial {trial_idx} ($N_{{\\mathrm{{obs}}}} = {n_obs}$)"
                )
                plot_world_on_ax(
                    ax, world, world_cfg=world_cfg, title=title, units=units,
                    show_clearance=debug, show_obstacle_ids=debug,
                )
                ax.legend(
                    handles=legend_handles,
                    loc="upper left",
                    frameon=True,
                    framealpha=0.92,
                    edgecolor="#cbd5e1",
                )
                fig.tight_layout()

                stem = f"{prefix}_trial_{trial_idx:04d}_seed_{seed}"
                for ext in save_formats:
                    path = out_dir / f"{stem}.{ext}"
                    fig.savefig(path, dpi=dpi, bbox_inches="tight")
                    saved_paths.append(path)

                if show:
                    plt.show()
                plt.close(fig)

        elif mode == "grid":
            n_trials = len(trial_indices)
            cols = min(ncols, n_trials)
            rows = math.ceil(n_trials / cols)

            # AIAA two-column width (~6.5 in) scaled proportionally by rows
            fig_width = 3.25 if cols == 1 else 6.5
            fig_height = (fig_width / cols) * rows + 0.55
            fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), squeeze=False)

            for idx, trial_idx in enumerate(trial_indices):
                r, c = divmod(idx, cols)
                ax = axes[r, c]
                seed = base_seed + trial_idx
                world = generate_mc_world(world_cfg, seed=seed)
                n_obs = len(world.Obstacles or [])

                panel_tag = f"({chr(97 + idx)}) " if n_trials > 1 else ""
                title = (
                    f"{panel_tag}Trial {trial_idx} | Seed {seed} | N={n_obs}"
                    if debug
                    else f"{panel_tag}Trial {trial_idx} ($N_{{\\mathrm{{obs}}}} = {n_obs}$)"
                )
                plot_world_on_ax(
                    ax,
                    world,
                    world_cfg=world_cfg,
                    title=title,
                    units=units,
                    show_clearance=debug,
                    show_obstacle_ids=debug,
                    show_xlabel=(r == rows - 1),
                    show_ylabel=(c == 0),
                )
                if r < rows - 1:
                    ax.tick_params(labelbottom=False)
                if c > 0:
                    ax.tick_params(labelleft=False)

            # Hide unused subplots if len(trial_indices) is not a multiple of cols
            for idx in range(n_trials, rows * cols):
                r, c = divmod(idx, cols)
                axes[r, c].axis("off")

            fig.legend(
                handles=legend_handles,
                loc="lower center",
                ncol=len(legend_handles),
                frameon=False,
                bbox_to_anchor=(0.5, -0.02),
            )
            fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))

            trial_tag = "_".join(str(t) for t in trial_indices[:6])
            stem = f"{prefix}_grid_trials_{trial_tag}"
            for ext in save_formats:
                path = out_dir / f"{stem}.{ext}"
                fig.savefig(path, dpi=dpi, bbox_inches="tight")
                saved_paths.append(path)

            if show:
                plt.show()
            plt.close(fig)

        else:
            raise ValueError(f"Unsupported mode: {mode!r}. Use 'grid' or 'individual'.")

    return saved_paths



if __name__ == "__main__":
    x_size, y_size = 6076, 6076
    world_cfg = WorldGenConfig(
        bounds=((0, x_size), (0, y_size)),
        start=np.array([10, 10], dtype=np.float64),
        goal=np.array([6000, 6000], dtype=np.float64),
        num_obstacles=(20, 50),
        radius_range=(100.0, 300.0),
        start_goal_clearance=250.0,
        min_obstacle_gap=50.0,
        allow_overlap=False,
    )

    # 1. Clean 1x3 multi-panel figure ready for the AIAA paper
    plot_mc_trials(
        world_cfg=world_cfg,
        trial_indices=[65, 69, 83],
        base_seed=1000,
        mode="grid",
        ncols=3,
        debug=False,
    )

    # 2. Individual debug plots (with obstacle IDs, seeds, and clearance zones)
    plot_mc_trials(
        world_cfg=world_cfg,
        trial_indices=[66, 70, 84],
        base_seed=1000,
        mode="individual",
        debug=True,
        show=True,
    )