"""
Targeted Forensic Comparison on Campaign 3 Fixed-Wing Collision Seeds (5016, 5027, 5077).

Reproduces the exact K=3 cluttered multi-intruder environments from Campaign 3
(base_seed=5000, 6,076 x 6,076 ft, 20-50 static obstacles, 2 corridor + 1 ambient
Tier 2 maneuvering intruders) where Holonomic Risk-Aware RRT* (DWNA) suffered
post-replan static collisions on DubinsAgent, and tests whether
DubinsRiskAwareRRTStar_Planner eliminates those failures inside T_max = 0.50 s.

Run from Src/:
    python Verify_Dubins_C3_Seeds.py
    python Verify_Dubins_C3_Seeds.py --no-plot
    python Verify_Dubins_C3_Seeds.py --seeds 5016 5027 5077 --step-size 110 --search-radius 260
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

from Agent import VehicleConfig, build_agent
from BenchmarkRunner import WorldGenConfig, generate_mc_world
from DubinsPrimitives import NUMBA_AVAILABLE
from DubinsRiskAwareRRTStar import DubinsRiskAwareRRTStar_Planner
from HeadlessRunner import DynamicSimConfig, run_sim
from Risk_Eval import make_belief_builder, make_traffic_risk_monitor
from RiskAwareRRTStar import RiskAwareRRTStar_Planner
from TrialPlotter import AIAA_RC_PARAMS

try:
    from Run_DynamicsCampaign3 import build_multi_intruder_traffic
except ImportError:
    from Run_DynamicCampaign3 import build_multi_intruder_traffic

def _extract_circle(obs: Any) -> Optional[Tuple[np.ndarray, float]]:
    """Extracts (center_2d, radius) from CircularObstacle (c/r attrs or position()/radius() methods)."""
    if hasattr(obs, "c") and hasattr(obs, "r"):
        return np.asarray(obs.c[:2], dtype=np.float64), float(obs.r)
    if hasattr(obs, "center") and hasattr(obs, "radius"):
        c = obs.center() if callable(obs.center) else obs.center
        r = obs.radius() if callable(obs.radius) else obs.radius
        return np.asarray(c[:2], dtype=np.float64), float(r)
    if hasattr(obs, "position") and hasattr(obs, "radius"):
        c = obs.position() if callable(obs.position) else obs.position
        r = obs.radius() if callable(obs.radius) else obs.radius
        return np.asarray(c[:2], dtype=np.float64), float(r)
    return None

def _min_static_clearance(world: Any, traj_xy: np.ndarray) -> float:
    """Computes minimum ground-truth clearance [ft] from trajectory to all circular obstacles."""
    if len(traj_xy) == 0 or not getattr(world, "Obstacles", None):
        return float("inf")
    min_clr = float("inf")
    for obs in world.Obstacles:
        parsed = _extract_circle(obs)
        if parsed is None:
            continue
        c, r = parsed
        d = float(np.min(np.linalg.norm(traj_xy - c[None, :], axis=1))) - r
        if d < min_clr:
            min_clr = d
    return min_clr


def _run_single_seed(
    map_seed: int,
    base_seed: int,
    k_intruders: int,
    k_corridor: int,
    vcfg: VehicleConfig,
    dubins_step: float,
    dubins_radius: float,
    init_budget_s: float = 1.50,
    replan_budget_s: float = 0.50,
    commit_buffer_s: float = 0.55,
) -> Dict[str, Any]:
    trial_idx = map_seed - base_seed
    traffic_seed = base_seed + 10000 + trial_idx
    planner_seed = base_seed + 20000 + trial_idx
    sensor_seed = base_seed + 30000 + trial_idx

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

    own_speed = float(vcfg.cruise_speed_fps)
    d_min_eval = 50.0
    d_min_plan = 52.5
    monitor_horizon_s = 10.0
    plan_horizon_s = 16.0

    # Generate reference world and paired intruder scenario once per seed
    world_ref = generate_mc_world(world_cfg, seed=map_seed)
    intruders = build_multi_intruder_traffic(
        world_ref,
        k_intruders,
        k_corridor,
        traffic_seed,
        own_speed,
        d_min_eval=d_min_eval,
    )

    planners = [
        ("Holonomic Risk-Aware (DWNA)", False),
        ("Dubins Risk-Aware (DWNA)", True),
    ]

    seed_out: Dict[str, Any] = {
        "map_seed": map_seed,
        "trial_idx": trial_idx,
        "num_obstacles": len(world_ref.Obstacles),
        "world": world_ref,
        "runs": {},
    }

    for label, use_dubins in planners:
        world = generate_mc_world(world_cfg, seed=map_seed)
        agent = build_agent(
            world=world,
            vehicle_cfg=vcfg,
            start_heading=None,  # Auto-align to initial leg at t=0
        )

        if use_dubins:
            agent.planner = DubinsRiskAwareRRTStar_Planner(
                world=world,
                name=label,
                max_iter=10000,
                max_time=init_budget_s,
                step_size=dubins_step,
                search_radius=dubins_radius,
                vehicle_radius=vcfg.radius_ft,
                vehicle_speed=own_speed,
                planner_bank_limit_deg=vcfg.planner_bank_limit_deg,
                collision_step=10.0,
                predict_step=0.10,
                SM=10.0,
                static_dclear=100.0,
                traf_min_sep=d_min_plan,
                max_traffic_horizon=plan_horizon_s,
                deterministic_traffic=False,
                w_dis=1.0,
                w_risk=2.0,
                w_static=1.0,
                w_traf=1.0,
                seed=planner_seed,
            )
        else:
            agent.planner = RiskAwareRRTStar_Planner(
                world=world,
                name=label,
                max_iter=10000,
                max_time=init_budget_s,
                step_size=50.0,
                search_radius=120.0,
                vehicle_speed=own_speed,
                collision_step=10.0,
                predict_step=0.10,
                SM=10.0,
                static_dclear=100.0,
                traf_min_sep=d_min_plan,
                max_traffic_horizon=plan_horizon_s,
                deterministic_traffic=False,
                w_dis=1.0,
                w_risk=2.0,
                w_static=1.0,
                w_traf=1.0,
                seed=planner_seed,
            )

        dyn_cfg = DynamicSimConfig(
            intruders=intruders,
            adsb_rate_hz=2.0,
            obs_pos_std_ft=10.7,
            obs_vel_std_ft_s=3.28,
            sensor_seed=sensor_seed,
            enable_replanning=True,
            replan_budget_s=replan_budget_s,
            commit_buffer_s=commit_buffer_s,
            deadline_slack_s=0.045,
            monitor_horizon_s=monitor_horizon_s,
            tau_replan=0.10,
            min_sep_ft=d_min_eval,
            belief_builder=make_belief_builder(),
            risk_monitor_fn=make_traffic_risk_monitor(
                world=world,
                traf_min_sep=d_min_plan,
                max_traffic_horizon=monitor_horizon_s,
                deterministic_traffic=False,
            ),
        )

        log = run_sim(world=world, agent=agent, dt=0.05, max_time=320.0, dynamic_cfg=dyn_cfg)
        traj = np.asarray([s[:2] for s in log.agent_trajectory], dtype=np.float64)
        min_clr = _min_static_clearance(world, traj)

        cte_tail = log.cte_history_ft[1:] if len(log.cte_history_ft) > 1 else [0.0]
        mean_cte = float(np.mean(cte_tail))
        max_cte = float(np.max(cte_tail))
        sat_pct = (
            100.0 * float(np.mean(np.abs(log.omega_history_rad_s[1:]) >= 0.99 * log.omega_max_rad_s))
            if log.omega_max_rad_s and len(log.omega_history_rad_s) > 1
            else 0.0
        )

        p_info = log.plannerLog.get("Info", {}) if log.plannerLog else {}
        init_iters = p_info.get("iterations", -1) if isinstance(p_info, dict) else -1
        init_time_s = (
            float(log.plannerLog.get("Plan_Time", 0)) / 1e9 if log.plannerLog else float("nan")
        )

        accepted_rp = [e for e in log.replan_events if e.accepted]
        fb_rp = [e for e in log.replan_events if e.fallback_used]
        max_tc = max((e.compute_time_s for e in log.replan_events), default=0.0)
        status = (
            log.collision_type
            or ("TIMEOUT" if log.timeout else ("LOS_VIOL" if log.sep_violation else ("OK" if log.success else "FAIL")))
        )
        cpa = log.min_traffic_sep_ft if log.min_traffic_sep_ft is not None else float("nan")

        print(
            f"{map_seed:<6} | {label:<28} | {status:<8} | {log.sim_time:6.1f}s | "
            f"{cpa:7.1f} | {min_clr:7.1f} | {len(accepted_rp):>2}/{len(log.replan_events):<2} (FB={len(fb_rp)}) | "
            f"{max_tc:5.3f} | {mean_cte:5.2f}/{max_cte:5.1f} | {sat_pct:4.1f}% | {init_iters:>5} ({init_time_s:.2f}s)"
        )

        if log.replan_events:
            for ev in log.replan_events:
                print(
                    f"         -> t={ev.trigger_time_s:6.2f}s (commit={ev.commit_time_s:6.2f}s) | "
                    f"{ev.trigger_type:<11} | Tc={ev.compute_time_s:.3f}s | "
                    f"acc={ev.accepted} ({ev.reason or 'OK'})"
                )

        seed_out["runs"][label] = {
            "log": log,
            "traj": traj,
            "status": status,
            "min_cpa": cpa,
            "min_clr": min_clr,
            "mean_cte": mean_cte,
            "max_cte": max_cte,
            "sat_pct": sat_pct,
        }

    print("-" * 138)
    return seed_out


def save_forensic_figure(seed_results: List[Dict[str, Any]], out_dir: Path, show: bool) -> None:
    """
    2 x N forensic figure for Chapter 5:
      - Top row: Full 6,076 x 6,076 ft clutter sector comparing Holonomic vs. Dubins tracks
      - Bottom row: 900 x 900 ft zoomed inset around the Holonomic post-replan static collision
    """
    n_cols = len(seed_results)
    out_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(AIAA_RC_PARAMS):
        fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.2))
        if n_cols == 1:
            axes = np.asarray(axes).reshape(2, 1)

        for col, item in enumerate(seed_results):
            world = item["world"]
            hol = item["runs"]["Holonomic Risk-Aware (DWNA)"]
            dub = item["runs"]["Dubins Risk-Aware (DWNA)"]

            hol_traj = hol["traj"]
            dub_traj = dub["traj"]
            focus_pt = hol_traj[-1] if len(hol_traj) > 0 else np.array([3000.0, 3000.0])

            for row, is_zoom in enumerate((False, True)):
                ax = axes[row, col]

                # Draw static obstacles + 10 ft SM ring
                for obs in world.Obstacles:
                    parsed = _extract_circle(obs)
                    if parsed is None:
                        continue
                    c, r = parsed
                    ax.add_patch(
                        Circle((c[0], c[1]), r, facecolor="#cbd5e1", edgecolor="#475569", lw=0.6, zorder=1)
                    )
                    ax.add_patch(
                        Circle((c[0], c[1]), r + 10.0, facecolor="none", edgecolor="#94a3b8", ls=":", lw=0.5, zorder=1)
                    )

                if len(hol_traj) > 1:
                    ax.plot(hol_traj[:, 0], hol_traj[:, 1], color="#d95f02", ls="--", lw=1.3, zorder=4)
                if len(dub_traj) > 1:
                    ax.plot(dub_traj[:, 0], dub_traj[:, 1], color="#1f78b4", lw=1.5, zorder=5)

                # Mark accepted replan triggers
                for run_data, color, marker in ((hol, "#d95f02", "D"), (dub, "#1f78b4", "s")):
                    ts = np.asarray(run_data["log"].timestamps, dtype=np.float64)
                    tr = run_data["traj"]
                    acc = [e for e in run_data["log"].replan_events if e.accepted]
                    if acc and len(ts) == len(tr) and len(ts) > 0:
                        pts = np.asarray([tr[int(np.argmin(np.abs(ts - e.trigger_time_s)))] for e in acc])
                        ax.scatter(pts[:, 0], pts[:, 1], s=22, marker=marker, facecolor=color, edgecolor="black", lw=0.4, zorder=8)

                # Mark Holonomic terminal collision point
                if not hol["log"].success and len(hol_traj) > 0:
                    ax.scatter(
                        hol_traj[-1, 0], hol_traj[-1, 1],
                        s=55, marker="X", facecolor="#e31a1c", edgecolor="black", lw=0.6, zorder=9,
                    )

                ax.set_aspect("equal", adjustable="box")
                ax.grid(True, ls=":", lw=0.45, color="#cbd5e1", zorder=0)

                if not is_zoom:
                    ax.set_xlim(0.0, 6076.0)
                    ax.set_ylim(0.0, 6076.0)
                    ax.set_title(
                        f"Seed {item['map_seed']} ({item['num_obstacles']} obs)\n"
                        f"Hol: {hol['status']} | Dub: {dub['status']}",
                        pad=4,
                    )
                    if col == 0:
                        ax.set_ylabel("Full Sector Y (ft)")
                else:
                    half = 450.0
                    ax.set_xlim(focus_pt[0] - half, focus_pt[0] + half)
                    ax.set_ylim(focus_pt[1] - half, focus_pt[1] + half)
                    ax.set_xlabel("X Position (ft)")
                    if col == 0:
                        ax.set_ylabel("Collision Zoom Y (ft)")
                    box = (
                        f"Hol MaxCTE={hol['max_cte']:.1f} ft (Clr={hol['min_clr']:.1f})\n"
                        f"Dub MaxCTE={dub['max_cte']:.1f} ft (Clr={dub['min_clr']:.1f})"
                    )
                    ax.text(
                        0.03, 0.04, box, transform=ax.transAxes, va="bottom", ha="left", fontsize=6.5,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
                        zorder=10,
                    )

        handles = [
            Line2D([0], [0], color="#d95f02", ls="--", lw=1.3, label="Holonomic RRT* on DubinsAgent"),
            Line2D([0], [0], color="#1f78b4", lw=1.5, label="Dubins Risk-Aware RRT* on DubinsAgent"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#d95f02", markeredgecolor="black", markersize=5, label="Hol. Replan Trigger"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor="#1f78b4", markeredgecolor="black", markersize=5, label="Dub. Replan Trigger"),
            Line2D([0], [0], marker="X", color="none", markerfacecolor="#e31a1c", markeredgecolor="black", markersize=6.5, label="Static Collision"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))

        for ext in ("pdf", "png"):
            out_path = out_dir / f"Verify_Dubins_C3_Seeds.{ext}"
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
            print(f"Saved: {out_path}")

        if show:
            plt.show()
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forensic Dubins vs. Holonomic test on C3 collision seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[5016, 5027, 5077], help="Campaign 3 map seeds.")
    parser.add_argument("--step-size", type=float, default=90.0, help="Dubins planner step_size [ft].")
    parser.add_argument("--search-radius", type=float, default=240.0, help="Dubins planner search_radius [ft].")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving diagnostic figure.")
    args = parser.parse_args()

    vcfg = VehicleConfig(
        vehicle_type="fixed_wing",
        cruise_speed_fps=40.0,
        radius_ft=5.0,
        bank_limit_deg=30.0,
        planner_bank_limit_deg=25.0,
        l1_lookahead_ft=105.0,
        resample_ds_ft=5.0,
        roll_time_const_s=0.0,
    )

    print("=" * 138)
    print(
        f"Campaign 3 Forensic Seed Check (K=3, 2 corr + 1 amb) | Numba={NUMBA_AVAILABLE} | "
        f"Dubins step={args.step_size:.0f} ft, r_near={args.search_radius:.0f} ft | "
        f"Plant R={vcfg.r_min_plant:.1f} ft, Plan R={vcfg.r_min_plan:.1f} ft"
    )
    print("=" * 138)
    print(
        f"{'Seed':<6} | {'Planner':<28} | {'Status':<8} | {'Time':>7} | "
        f"{'MinCPA':>7} | {'MinClr':>7} | {'Replans':<12} | "
        f"{'MaxTc':>5} | {'Mean/MaxCTE':>11} | {'Sat%':>5} | {'InitIters (s)':>13}"
    )
    print("-" * 138)

    all_results = []
    for seed in args.seeds:
        res = _run_single_seed(
            map_seed=seed,
            base_seed=5000,
            k_intruders=3,
            k_corridor=2,
            vcfg=vcfg,
            dubins_step=args.step_size,
            dubins_radius=args.search_radius,
        )
        all_results.append(res)

    print("=" * 138)

    if not args.no_plot:
        out_dir = Path(__file__).resolve().parent / "figures"
        save_forensic_figure(all_results, out_dir=out_dir, show=False)


if __name__ == "__main__":
    main()
