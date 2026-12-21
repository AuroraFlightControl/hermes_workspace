from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from Agent import HolonomicAgent, DubinsAgent, VehicleConfig, build_agent

from HeadlessRunner import DynamicSimConfig, GroundTruthIntruder, run_sim
from Risk_Eval import make_belief_builder, make_traffic_risk_monitor
from RiskAwareRRTStar import RiskAwareRRTStar_Planner
from SimpleWorld import World
from TrialPlotter import AIAA_RC_PARAMS


def run_layer1_crossing(
    save_dir: Optional[Path] = None,
    show: bool = True,
    vehicle_cfg: Optional[VehicleConfig] = None,
) -> None:
    bounds = ((0.0, 2000.0), (0.0, 2000.0))
    start = np.array([200.0, 1000.0], dtype=np.float64)
    goal = np.array([1800.0, 1000.0], dtype=np.float64)
    own_speed = 40.0
    d_min = 50.0 + 2.5
    horizon_monitor_s = 10.0
    horizon_plan_s = 16.0
    t_max = 0.50

    # Nominal perpendicular crossing: exact collision at (1000, 1000) at t = 20.0 s
    intruder_template = GroundTruthIntruder(
        id="INTR_0",
        position=np.array([1000.0, 1800.0], dtype=np.float64),
        velocity=np.array([0.0, -40.0], dtype=np.float64),
        radius=5.0,
        accel_schedule=[],   # Tier 0: zero unmodeled acceleration
    )

    configs = [
        ("Static-Only RRT*", False, False, 0.0, 0.0),
        ("Deterministic Dynamic RRT*", True, True, 1.0, 0.0),
        ("Risk-Aware RRT* (DWNA)", True, False, 1.0, 2.0),
    ]

    results = []
    print("=" * 104)
    print(
        f"{'Planner':<28} | {'Succ':<5} | {'Status':<18} | {'MinCPA(ft)':>10} | "
        f"{'Replans':>7} | {'MaxTc(s)':>8} | {'PassSide':>10}"
    )
    print("-" * 104)

    for label, enable_replan, det_traf, w_traf, w_risk in configs:
        world = World(Bounds=bounds, Start=start.copy(), Goal=goal.copy(), Obstacles=[], Traffic=[])
        vehicle_cfg = VehicleConfig(
            vehicle_type="fixed_wing",
            cruise_speed_fps=own_speed,
            radius_ft=5.0,
            bank_limit_deg=30.0,
            planner_bank_limit_deg=25.0,
        )
        agent = build_agent(
            world=world,
            vehicle_cfg=vehicle_cfg,
            start_heading=0.0,
        )
        
        agent.planner = RiskAwareRRTStar_Planner(
            world=world,
            name=label,
            max_iter=4000,
            max_time=t_max,
            step_size=50.0,
            search_radius=120.0,
            vehicle_speed=own_speed,
            collision_step=10.0,
            predict_step=0.10,
            SM=10.0,
            static_dclear=100.0,
            traf_min_sep=d_min,
            max_traffic_horizon=horizon_plan_s,
            deterministic_traffic=det_traf,
            w_dis=1.0,
            w_risk=w_risk,
            w_static=0.0,
            w_traf=w_traf,
            seed=42,
        )

        dyn_cfg = DynamicSimConfig(
            intruders=[intruder_template],
            adsb_rate_hz=2.0,
            obs_pos_std_ft=0.0,      # Tier 0 nominal
            obs_vel_std_ft_s=0.0,
            sensor_seed=0,
            enable_replanning=enable_replan,
            replan_budget_s=t_max,
            commit_buffer_s=t_max,
            monitor_horizon_s=horizon_monitor_s,
            tau_replan=0.10,
            min_sep_ft=d_min,
            belief_builder=make_belief_builder(),
            risk_monitor_fn=make_traffic_risk_monitor(
                world=world,
                traf_min_sep=d_min,
                max_traffic_horizon=horizon_monitor_s,
                deterministic_traffic=det_traf,
            ),
        )

        log = run_sim(world=world, agent=agent, dt=0.05, max_time=80.0, dynamic_cfg=dyn_cfg)
        traj = np.asarray([s[:2] for s in log.agent_trajectory], dtype=np.float64)
        intr_traj = np.asarray(log.traffic_trajectories["INTR_0"], dtype=np.float64)

        # Determine whether ownship passed North (behind southbound intruder) or South (ahead)
        if len(traj) > 0:
            cross_idx = int(np.argmin(np.abs(traj[:, 0] - 1000.0)))
            y_cross = float(traj[cross_idx, 1])
            side = "NORTH" if y_cross > 1015.0 else ("SOUTH" if y_cross < 985.0 else "STRAIGHT")
        else:
            side = "NONE"

        accepted_rp = [e for e in log.replan_events if e.accepted]
        max_tc = max((e.compute_time_s for e in log.replan_events), default=0.0)
        status = log.collision_type or ("LOS_VIOLATION" if log.sep_violation else ("OK" if log.success else "FAIL"))
        cpa = log.min_traffic_sep_ft if log.min_traffic_sep_ft is not None else float("nan")

        max_cte = max(log.cte_history_ft, default=0.0)
        sat_pct = (
            100.0 * float(np.mean(np.abs(log.omega_history_rad_s[1:]) >= 0.99 * log.omega_max_rad_s))
            if log.omega_max_rad_s and len(log.omega_history_rad_s) > 1
            else 0.0
        )

        print(
            f"{label:<28} | {str(log.success):<5} | {status:<18} | {cpa:10.1f} | "
            f"{len(accepted_rp):>2}/{len(log.replan_events):<4} | {max_tc:8.3f} | {side:>10}"
            f" | MaxCTE={max_cte:6.1f} ft | SatOmega={sat_pct:5.1f}%"
        )

        if log.replan_events:
            print(f"  [{label}] Replan trace:")
            for ev in log.replan_events:
                print(
                    f"    t={ev.trigger_time_s:5.2f}s -> commit={ev.commit_time_s:5.2f}s | "
                    f"{ev.trigger_type:<11} | norm_risk={ev.remaining_risk_norm:.4f} | "
                    f"Tc={ev.compute_time_s:.3f}s | acc={ev.accepted} ({ev.reason})"
                )

        results.append((label, log, traj, intr_traj, side))

    print("=" * 104)

    # 1x3 AIAA verification plot
    out_dir = Path(save_dir) if save_dir else (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(AIAA_RC_PARAMS):
        fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.75), sharey=True)

        for idx, (ax, (label, log, traj, intr_traj, side)) in enumerate(zip(axes, results)):
            n_pts = min(len(traj), len(intr_traj))
            ts = np.asarray(log.timestamps, dtype=np.float64)

            if n_pts > 1:
                ax.plot(traj[:n_pts, 0], traj[:n_pts, 1], color="#1f78b4", lw=1.4, zorder=4)
                ax.plot(intr_traj[:n_pts, 0], intr_traj[:n_pts, 1], color="#d95f02", ls="--", lw=1.2, zorder=3)

            # Start, Goal, and Intruder Start markers
            ax.scatter(
                start[0], start[1], s=30, marker="o",
                facecolor="#1b9e77", edgecolor="black", lw=0.6, zorder=7,
            )
            ax.scatter(
                goal[0], goal[1], s=56, marker="*",
                facecolor="#d95f02", edgecolor="black", lw=0.5, zorder=7,
            )
            ax.scatter(
                intruder_template.position[0], intruder_template.position[1],
                s=30, marker="v", facecolor="#d95f02", edgecolor="black", lw=0.6, zorder=7,
            )

            # Mark exact CPA instant, d_min separation ring, and CPA connector
            t_cpa = float("nan")
            cpa_val = float("nan")
            if n_pts > 0:
                dists = np.linalg.norm(traj[:n_pts] - intr_traj[:n_pts], axis=1)
                cpa_i = int(np.argmin(dists))
                cpa_val = float(dists[cpa_i])
                t_cpa = float(ts[cpa_i]) if cpa_i < len(ts) else float("nan")

                ax.add_patch(
                    Circle(
                        (intr_traj[cpa_i, 0], intr_traj[cpa_i, 1]),
                        d_min,
                        facecolor="#fde8e8",
                        edgecolor="#d6604d",
                        linestyle=":",
                        linewidth=0.85,
                        alpha=0.50,
                        zorder=2,
                    )
                )
                ax.plot(
                    [traj[cpa_i, 0], intr_traj[cpa_i, 0]],
                    [traj[cpa_i, 1], intr_traj[cpa_i, 1]],
                    color="#475569",
                    ls=":",
                    lw=0.9,
                    zorder=5,
                )
                ax.scatter(
                    traj[cpa_i, 0], traj[cpa_i, 1],
                    color="#1f78b4", edgecolor="black", lw=0.5, s=24, zorder=8,
                )
                ax.scatter(
                    intr_traj[cpa_i, 0], intr_traj[cpa_i, 1],
                    color="#d95f02", edgecolor="black", lw=0.5, s=24, zorder=8,
                )

            # Mark accepted replan trigger locations along ownship trajectory
            accepted_rp = [e for e in log.replan_events if e.accepted]
            if accepted_rp and len(ts) == len(traj) and len(ts) > 0:
                rp_pts = []
                for ev in accepted_rp:
                    t_idx = int(np.argmin(np.abs(ts - ev.trigger_time_s)))
                    rp_pts.append(traj[t_idx])
                rp_arr = np.asarray(rp_pts, dtype=np.float64)
                ax.scatter(
                    rp_arr[:, 0], rp_arr[:, 1],
                    s=26, marker="D", facecolor="#7570b3", edgecolor="black",
                    lw=0.5, zorder=9,
                )

            # Highlight terminal collision / failure point
            if not log.success and len(traj) > 0:
                ax.scatter(
                    traj[-1, 0], traj[-1, 1],
                    s=46, marker="X", facecolor="#e31a1c", edgecolor="black",
                    lw=0.6, zorder=10,
                )

            # Compact per-panel telemetry box
            status = log.collision_type or ("OK" if log.success else "FAIL")
            box_text = (
                f"{status} | Side: {side}\n"
                f"CPA={cpa_val:.1f} ft ($t$={t_cpa:.1f} s)\n"
                f"Replans: {len(accepted_rp)}/{len(log.replan_events)}"
            )
            ax.text(
                0.03,
                0.04,
                box_text,
                transform=ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=6.5,
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor="white",
                    edgecolor="#cbd5e1",
                    alpha=0.92,
                    linewidth=0.6,
                ),
                zorder=11,
            )

            panel_tag = f"({chr(97 + idx)}) "
            ax.set_title(f"{panel_tag}{label}", pad=4)
            ax.set_xlim(bounds[0])
            ax.set_ylim(bounds[1])
            ax.set_aspect("equal", adjustable="box")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
            ax.set_xlabel("X Position (ft)")
            if idx == 0:
                ax.set_ylabel("Y Position (ft)")

        legend_handles = [
            Line2D([0], [0], color="#1f78b4", lw=1.4, label="Ownship Track"),
            Line2D([0], [0], color="#d95f02", ls="--", lw=1.2, label="Intruder Track"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b9e77",
                   markeredgecolor="black", markeredgewidth=0.6, markersize=5.5, label="Ownship Start"),
            Line2D([0], [0], marker="*", color="none", markerfacecolor="#d95f02",
                   markeredgecolor="black", markeredgewidth=0.5, markersize=7.5, label="Goal"),
            Line2D([0], [0], marker="v", color="none", markerfacecolor="#d95f02",
                   markeredgecolor="black", markeredgewidth=0.6, markersize=5.5, label="Intruder Start"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#7570b3",
                   markeredgecolor="black", markeredgewidth=0.5, markersize=5.0, label="Replan Trigger"),
            Patch(facecolor="#fde8e8", edgecolor="#d6604d", linestyle=":",
                  linewidth=0.8, alpha=0.65, label=f"$d_{{\\min}}={d_min:g}$ ft at CPA"),
            Line2D([0], [0], marker="X", color="none", markerfacecolor="#e31a1c",
                   markeredgecolor="black", markeredgewidth=0.6, markersize=6.0, label="Collision"),
        ]

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.5, -0.04),
        )
        fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0))

        for ext in ("pdf", "png"):
            out_path = out_dir / f"layer1_perpendicular_crossing.{ext}"
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
            print(f"Saved: {out_path}")

        if show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    run_layer1_crossing(save_dir=Path(__file__).resolve().parent / "figures")