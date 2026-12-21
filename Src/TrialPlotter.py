from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from Agent import HolonomicAgent
from BenchmarkRunner import (
    PlannerSpec,
    WorldGenConfig,
    compute_min_clearance,
    compute_path_geometry,
    generate_mc_world,
)
from HeadlessRunner import run_sim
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

# Colorblind-safe, print-distinguishable palette for multi-planner overlays
PLANNER_COLORS = [
    "#1f78b4",  # blue
    "#d95f02",  # orange
    "#7570b3",  # purple
    "#e7298a",  # magenta
    "#1b9e77",  # teal
    "#a6761d",  # ochre
    "#33a02c",  # green
    "#374151",  # charcoal
]

OVERLAY_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]


@dataclass
class IsolatedRunRecord:
    planner_name: str
    trial_seed: int
    planner_seed: int
    success: bool
    status_label: str
    plan_xy: np.ndarray            # shape (N, 2)
    track_xy: np.ndarray           # shape (M, 2)
    plan_time_s: Optional[float]
    planned_len: Optional[float]
    executed_len: Optional[float]
    min_clearance: Optional[float]
    final_dist_to_goal: Optional[float]


# ---------------------------------------------------------------------------
# Geometry & Isolated Execution Helpers
# ---------------------------------------------------------------------------

def _extract_circle(obs: Any) -> tuple[np.ndarray, float]:
    center = getattr(obs, "c", getattr(obs, "center", None))
    radius = getattr(obs, "r", getattr(obs, "radius", None))
    if center is None or radius is None:
        raise AttributeError(f"Unsupported obstacle attributes on {type(obs).__name__}")
    return np.asarray(center, dtype=np.float64), float(radius)


def _to_xy_array(points: Any) -> np.ndarray:
    """Safely extracts an (N, 2) float64 array from any list/array of >=2D points."""
    if points is None or len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray([p[:2] for p in points], dtype=np.float64)


def run_isolated_trial(
    world_cfg: WorldGenConfig,
    planners: list[PlannerSpec],
    base_seed: int = 42,
    trial_idx: int = 0,
    agent_speed: float = 40.0,
    max_time: float = 300.0,
) -> tuple[World, list[IsolatedRunRecord]]:
    """
    Runs a single paired trial across all PlannerSpecs using the exact seeding
    schedule of BenchmarkRunner.py (`trial_seed = base_seed + trial_idx`,
    `planner_seed = trial_seed + 10_000`).
    """
    trial_seed = base_seed + trial_idx
    planner_seed = trial_seed + 10_000
    base_world = generate_mc_world(world_cfg, seed=trial_seed)

    records: list[IsolatedRunRecord] = []

    for spec in planners:
        world = copy.deepcopy(base_world)
        agent = HolonomicAgent(
            position=world.Start.copy(),
            velocity=np.array([0.0, 0.0], dtype=np.float64),
            current_trgt=world.Goal.copy(),
            world=world,
            speed=agent_speed,
        )
        agent.planner = spec.build(world=world, planner_seed=planner_seed)
        agent.plan = None

        sim_log = run_sim(world=world, agent=agent, max_time=max_time)

        plan_xy = _to_xy_array(agent.plan)
        track_xy = _to_xy_array(sim_log.agent_trajectory)

        planner_log = sim_log.plannerLog or {}
        plan_time_s = (
            planner_log["Plan_Time"] / 1e9
            if isinstance(planner_log, dict) and "Plan_Time" in planner_log
            else None
        )

        planned_len = compute_path_geometry(plan_xy)["length"]
        executed_len = compute_path_geometry(track_xy)["length"]
        min_clearance = compute_min_clearance(track_xy, world)
        final_dist = (
            float(np.linalg.norm(track_xy[-1] - world.Goal[:2]))
            if len(track_xy) > 0
            else None
        )

        # Lightweight failure label (independent of SimLog clock units)
        if sim_log.success:
            status = "OK"
        elif len(plan_xy) == 0:
            status = "PLAN_FAIL"
        elif min_clearance is not None and min_clearance <= 0.0:
            status = "COLLISION"
        elif executed_len is not None and (executed_len / max(agent_speed, 1e-9)) >= max_time - 1e-2:
            status = "SIM_TIMEOUT"
        else:
            status = "EXEC_FAIL"

        records.append(
            IsolatedRunRecord(
                planner_name=spec.name,
                trial_seed=trial_seed,
                planner_seed=planner_seed,
                success=bool(sim_log.success),
                status_label=status,
                plan_xy=plan_xy,
                track_xy=track_xy,
                plan_time_s=plan_time_s,
                planned_len=planned_len,
                executed_len=executed_len,
                min_clearance=min_clearance,
                final_dist_to_goal=final_dist,
            )
        )

    return base_world, records


# ---------------------------------------------------------------------------
# Axes Rendering
# ---------------------------------------------------------------------------

def _draw_world_base(
    ax: plt.Axes,
    world: World,
    world_cfg: Optional[WorldGenConfig] = None,
    units: str = "ft",
    static_dclear: Optional[float] = None,
    safety_margin: Optional[float] = None,
    show_clearance: bool = False,
    show_obstacle_ids: bool = False,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    title: Optional[str] = None,
) -> None:
    """Renders world obstacles, optional risk halos/SM rings, start, goal, and AIAA axes styling."""
    (x_min, x_max), (y_min, y_max) = world.Bounds
    start = np.asarray(world.Start, dtype=np.float64)
    goal = np.asarray(world.Goal, dtype=np.float64)

    for idx, obs in enumerate(world.Obstacles or []):
        center, radius = _extract_circle(obs)

        # Optional static risk halo (r + static_dclear)
        if static_dclear is not None and static_dclear > 0.0:
            ax.add_patch(
                Circle(
                    (center[0], center[1]),
                    radius + static_dclear,
                    facecolor="#fde8e8",
                    edgecolor="#d6604d",
                    linestyle=":",
                    linewidth=0.55,
                    alpha=0.28,
                    zorder=1,
                )
            )

        # Optional hard safety margin ring (r + SM)
        if safety_margin is not None and safety_margin > 0.0:
            ax.add_patch(
                Circle(
                    (center[0], center[1]),
                    radius + safety_margin,
                    facecolor="none",
                    edgecolor="#475569",
                    linestyle="--",
                    linewidth=0.5,
                    alpha=0.75,
                    zorder=2,
                )
            )

        # Physical obstacle body (grayscale-safe slate fill + dark outline)
        ax.add_patch(
            Circle(
                (center[0], center[1]),
                radius,
                facecolor="#9aa5b1",
                edgecolor="#2f3640",
                linewidth=0.7,
                alpha=0.88,
                zorder=3,
            )
        )
        if show_obstacle_ids:
            ax.text(
                center[0],
                center[1],
                str(idx),
                ha="center",
                va="center",
                fontsize=6.0,
                color="#111111",
                zorder=6,
            )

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

    # Start and Goal markers (shape + color distinct for B&W print)
    ax.scatter(
        start[0], start[1],
        s=36, marker="o", facecolor="#1b9e77", edgecolor="black",
        linewidth=0.6, zorder=8,
    )
    ax.scatter(
        goal[0], goal[1],
        s=64, marker="*", facecolor="#d95f02", edgecolor="black",
        linewidth=0.5, zorder=8,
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


def plot_plan_and_track_on_ax(
    ax: plt.Axes,
    world: World,
    record: IsolatedRunRecord,
    world_cfg: Optional[WorldGenConfig] = None,
    units: str = "ft",
    static_dclear: Optional[float] = None,
    safety_margin: Optional[float] = None,
    show_plan: bool = True,
    show_waypoints: bool = False,
    show_metrics_box: bool = True,
    debug: bool = False,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    title: Optional[str] = None,
) -> None:
    """Renders a single planner's planned waypoints and executed agent track on an Axes."""
    _draw_world_base(
        ax=ax,
        world=world,
        world_cfg=world_cfg,
        units=units,
        static_dclear=static_dclear,
        safety_margin=safety_margin,
        show_clearance=debug,
        show_obstacle_ids=debug,
        show_xlabel=show_xlabel,
        show_ylabel=show_ylabel,
        title=title or record.planner_name,
    )

    # 1. Planned path (dashed)
    if show_plan and len(record.plan_xy) > 1:
        ax.plot(
            record.plan_xy[:, 0],
            record.plan_xy[:, 1],
            color="#d95f02",
            linestyle="--",
            linewidth=1.1,
            alpha=0.90,
            zorder=5,
        )
        if show_waypoints:
            ax.scatter(
                record.plan_xy[:, 0],
                record.plan_xy[:, 1],
                s=6,
                color="#d95f02",
                alpha=0.7,
                zorder=5,
            )

    # 2. Executed agent track (solid)
    if len(record.track_xy) > 1:
        ax.plot(
            record.track_xy[:, 0],
            record.track_xy[:, 1],
            color="#1f78b4",
            linestyle="-",
            linewidth=1.35,
            alpha=0.95,
            zorder=6,
        )

    # 3. Highlight terminal agent position if the run failed
    if not record.success and len(record.track_xy) > 0:
        end_pt = record.track_xy[-1]
        ax.scatter(
            end_pt[0], end_pt[1],
            s=48, marker="X", facecolor="#e31a1c", edgecolor="black",
            linewidth=0.6, zorder=9,
        )

    # 4. Compact telemetry box (placed in upper-left away from Start/Goal diagonal)
    if show_metrics_box:
        pt_s = f"{record.plan_time_s:.3f}s" if record.plan_time_s is not None else "---"
        pl_s = f"{record.planned_len:.0f}" if record.planned_len is not None else "---"
        ex_s = f"{record.executed_len:.0f}" if record.executed_len is not None else "---"
        cl_s = f"{record.min_clearance:.1f}" if record.min_clearance is not None else "---"
        box_text = (
            f"{record.status_label} | $T_c$={pt_s}\n"
            f"$L_p$={pl_s}, $L_e$={ex_s} {units}\n"
            f"$d_{{\\min}}$={cl_s} {units}"
        )
        ax.text(
            0.03,
            0.97,
            box_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.8,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor="#cbd5e1",
                alpha=0.90,
                linewidth=0.6,
            ),
            zorder=10,
        )


# ---------------------------------------------------------------------------
# Top-Level Public Function (Call Standalone or From Run_MonteCarlo.py)
# ---------------------------------------------------------------------------

def generate_trial_plot(
    world_cfg: WorldGenConfig,
    planners: list[PlannerSpec],
    base_seed: int = 42,
    trial_idx: int = 0,
    agent_speed: float = 40.0,
    max_time: float = 300.0,
    static_dclear: Optional[float] = 100.0,
    safety_margin: Optional[float] = 10.0,
    mode: str = "grid",               # "grid" (1 panel/planner) or "overlay" (all on 1 axes)
    ncols: int = 3,
    show_plan: bool = True,
    show_waypoints: bool = False,
    show_metrics_box: bool = True,
    debug: bool = True,
    units: str = "ft",
    output_dir: Optional[Path] = None,
    prefix: str = "trial_debug",
    save_formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 300,
    show: bool = True,
) -> tuple[list[IsolatedRunRecord], list[Path]]:
    """
    Executes one isolated paired trial across `planners` and generates an
    AIAA-formatted figure showing both the planned paths and executed tracks.
    """
    world, records = run_isolated_trial(
        world_cfg=world_cfg,
        planners=planners,
        base_seed=base_seed,
        trial_idx=trial_idx,
        agent_speed=agent_speed,
        max_time=max_time,
    )

    out_dir = Path(output_dir) if output_dir else (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    trial_seed = base_seed + trial_idx

    with plt.rc_context(AIAA_RC_PARAMS):
        if mode == "grid":
            n_planners = len(records)
            cols = min(ncols, max(1, n_planners))
            rows = math.ceil(n_planners / cols)

            fig_width = 3.25 if cols == 1 else 6.5
            fig_height = (fig_width / cols) * rows + 0.65
            fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), squeeze=False)

            for idx, rec in enumerate(records):
                r, c = divmod(idx, cols)
                ax = axes[r, c]
                panel_tag = f"({chr(97 + idx)}) " if n_planners > 1 else ""
                plot_plan_and_track_on_ax(
                    ax=ax,
                    world=world,
                    record=rec,
                    world_cfg=world_cfg,
                    units=units,
                    static_dclear=static_dclear,
                    safety_margin=safety_margin if debug else None,
                    show_plan=show_plan,
                    show_waypoints=show_waypoints,
                    show_metrics_box=show_metrics_box,
                    debug=debug,
                    show_xlabel=(r == rows - 1),
                    show_ylabel=(c == 0),
                    title=f"{panel_tag}{rec.planner_name}",
                )
                if r < rows - 1:
                    ax.tick_params(labelbottom=False)
                if c > 0:
                    ax.tick_params(labelleft=False)

            for idx in range(n_planners, rows * cols):
                r, c = divmod(idx, cols)
                axes[r, c].axis("off")

            legend_handles = [
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b9e77",
                       markeredgecolor="black", markeredgewidth=0.6, markersize=6, label="Start"),
                Line2D([0], [0], marker="*", color="none", markerfacecolor="#d95f02",
                       markeredgecolor="black", markeredgewidth=0.5, markersize=8, label="Goal"),
                Patch(facecolor="#9aa5b1", edgecolor="#2f3640", linewidth=0.7, label="Obstacle"),
                Line2D([0], [0], color="#1f78b4", linestyle="-", linewidth=1.35, label="Executed Track"),
            ]
            if show_plan:
                legend_handles.append(
                    Line2D([0], [0], color="#d95f02", linestyle="--", linewidth=1.1, label="Planned Path")
                )
            if static_dclear and static_dclear > 0:
                legend_handles.append(
                    Patch(facecolor="#fde8e8", edgecolor="#d6604d", linestyle=":",
                          linewidth=0.6, alpha=0.6, label=f"Risk Halo ($d_{{\\mathrm{{clear}}}}={static_dclear:g}$)")
                )
            if any(not rec.success for rec in records):
                legend_handles.append(
                    Line2D([0], [0], marker="X", color="none", markerfacecolor="#e31a1c",
                           markeredgecolor="black", markeredgewidth=0.6, markersize=6, label="End (Failed)")
                )

            if debug:
                fig.suptitle(
                    f"Seed {trial_seed} | $N_{{\\mathrm{{obs}}}} = {len(world.Obstacles or [])}$",
                    fontsize=9.5,
                    y=0.99,
                )

            fig.legend(
                handles=legend_handles,
                loc="lower center",
                ncol=min(4, len(legend_handles)),
                frameon=False,
                bbox_to_anchor=(0.5, -0.02),
            )
            top_pad = 0.94 if debug else 0.99
            fig.tight_layout(rect=(0.0, 0.06, 1.0, top_pad))

        elif mode == "overlay":
            fig, ax = plt.subplots(figsize=(4.6, 4.9))
            title = (
                f"Planner Comparison (Seed {trial_seed}, $N_{{\\mathrm{{obs}}}} = {len(world.Obstacles or [])}$)"
                if debug
                else f"Planner Path Comparison ($N_{{\\mathrm{{obs}}}} = {len(world.Obstacles or [])}$)"
            )
            _draw_world_base(
                ax=ax,
                world=world,
                world_cfg=world_cfg,
                units=units,
                static_dclear=static_dclear,
                safety_margin=safety_margin if debug else None,
                show_clearance=debug,
                show_obstacle_ids=debug,
                title=title,
            )

            legend_handles = [
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b9e77",
                       markeredgecolor="black", markeredgewidth=0.6, markersize=6, label="Start"),
                Line2D([0], [0], marker="*", color="none", markerfacecolor="#d95f02",
                       markeredgecolor="black", markeredgewidth=0.5, markersize=8, label="Goal"),
                Patch(facecolor="#9aa5b1", edgecolor="#2f3640", linewidth=0.7, label="Obstacle"),
            ]

            for idx, rec in enumerate(records):
                color = PLANNER_COLORS[idx % len(PLANNER_COLORS)]
                ls = OVERLAY_LINESTYLES[idx % len(OVERLAY_LINESTYLES)]

                if show_plan and len(rec.plan_xy) > 1:
                    ax.plot(
                        rec.plan_xy[:, 0],
                        rec.plan_xy[:, 1],
                        color=color,
                        linestyle=":",
                        linewidth=0.9,
                        alpha=0.55,
                        zorder=4,
                    )

                if len(rec.track_xy) > 1:
                    ax.plot(
                        rec.track_xy[:, 0],
                        rec.track_xy[:, 1],
                        color=color,
                        linestyle=ls,
                        linewidth=1.35,
                        alpha=0.95,
                        zorder=6,
                    )
                    suffix = "" if rec.success else f" [{rec.status_label}]"
                    legend_handles.append(
                        Line2D([0], [0], color=color, linestyle=ls, linewidth=1.35,
                               label=f"{rec.planner_name}{suffix}")
                    )

                if not rec.success and len(rec.track_xy) > 0:
                    ax.scatter(
                        rec.track_xy[-1, 0], rec.track_xy[-1, 1],
                        s=48, marker="X", facecolor=color, edgecolor="black",
                        linewidth=0.6, zorder=9,
                    )

            fig.legend(
                handles=legend_handles,
                loc="lower center",
                ncol=2,
                frameon=False,
                bbox_to_anchor=(0.5, -0.02),
            )
            fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))

        else:
            raise ValueError(f"Unsupported mode: {mode!r}. Use 'grid' or 'overlay'.")

        stem = f"{prefix}_{mode}_seed_{trial_seed}"
        for ext in save_formats:
            path = out_dir / f"{stem}.{ext}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            saved_paths.append(path)

        if show:
            plt.show()
        plt.close(fig)

    return records, saved_paths


# ---------------------------------------------------------------------------
# Standalone Isolated Single-Seed Execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from RiskAwareRRTStar import RiskAwareRRTStar_Planner
    from SimpleAStar import AStarGridPlanner
    from SimpleRRT import RRT_Planner
    from SimpleRRTStar import RRTStar_Planner

    AGENT_SPEED = 40.0
    MAX_SIM_TIME = 300.0
    STATIC_DCLEAR = 100.0
    HARD_SM = 10.0

    world_cfg = WorldGenConfig(
        bounds=((0.0, 6076.0), (0.0, 6076.0)),
        start=np.array([10.0, 10.0], dtype=np.float64),
        goal=np.array([6000.0, 6000.0], dtype=np.float64),
        num_obstacles=(20, 50),
        radius_range=(100.0, 300.0),
        start_goal_clearance=250.0,
        min_obstacle_gap=50.0,
        allow_overlap=False,
    )

    planners = [
        PlannerSpec("A* (res=10)", AStarGridPlanner, {"resolution": 10.0, "vehicle_radius": 0.0, "SM": HARD_SM}),
        PlannerSpec("RRT (step=50)", RRT_Planner, {"step_size": 50.0, "max_iter": 10000, "collision_step": 10.0, "SM": HARD_SM}),
        PlannerSpec("RRT* (step=50)", RRTStar_Planner, {"step_size": 50.0, "max_iter": 10000, "search_radius": 120.0, "collision_step": 10.0, "SM": HARD_SM}),
        PlannerSpec(
            "Risk-Aware RRT* (step=25)",
            RiskAwareRRTStar_Planner,
            {"step_size": 25.0, "max_iter": 10000, "search_radius": 80.0, "vehicle_speed": AGENT_SPEED, "static_dclear": STATIC_DCLEAR, "w_risk": 2.0, "collision_step": 10.0, "SM": HARD_SM},
        ),
        PlannerSpec(
            "Risk-Aware RRT* (step=50)",
            RiskAwareRRTStar_Planner,
            {"step_size": 50.0, "max_iter": 10000, "search_radius": 120.0, "vehicle_speed": AGENT_SPEED, "static_dclear": STATIC_DCLEAR, "w_risk": 2.0, "collision_step": 10.0, "SM": HARD_SM},
        ),
    ]

    # Inspect seed 1065 (where step=25 timed out in your hold-out benchmark)
    generate_trial_plot(
        world_cfg=world_cfg,
        planners=planners,
        base_seed=1065,
        agent_speed=AGENT_SPEED,
        max_time=MAX_SIM_TIME,
        static_dclear=STATIC_DCLEAR,
        safety_margin=HARD_SM,
        mode="overlay",
        ncols=1,
        show_plan=True,
        show_waypoints=False,
        debug=True,
        show=True,
    )