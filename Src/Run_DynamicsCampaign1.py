from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from DubinsRiskAwareRRTStar import DubinsRiskAwareRRTStar_Planner
from ProgressBar import SimulationProgressBar

from Agent import HolonomicAgent, VehicleConfig, build_agent
from HeadlessRunner import DynamicSimConfig, GroundTruthIntruder, run_sim
from Risk_Eval import make_belief_builder, make_traffic_risk_monitor
from RiskAwareRRTStar import RiskAwareRRTStar_Planner
from SimpleWorld import World
from TrialPlotter import AIAA_RC_PARAMS

from BenchmarkRunner import evaluate_trackability_metrics


# ---------------------------------------------------------------------------
# Perturbation Tier Definitions (Imperial Units: ft, ft/s, ft/s^2)
# ---------------------------------------------------------------------------

TIERS = [
    {
        "tier_id": 0,
        "name": "Tier 0: Nominal",
        "short": "T0\nNominal",
        "obs_pos_std_ft": 0.0,
        "obs_vel_std_ft_s": 0.0,
        "accel_range": None,
        "dur_range": None,
        "lead_range": None,
    },
    {
        "tier_id": 1,
        "name": "Tier 1: ADS-B Noise",
        "short": "T1\nADS-B",
        "obs_pos_std_ft": 10.7,
        "obs_vel_std_ft_s": 3.28,
        "accel_range": None,
        "dur_range": None,
        "lead_range": None,
    },
    {
        "tier_id": 2,
        "name": "Tier 2: Moderate Maneuver",
        "short": "T2\nMod. Man.",
        "obs_pos_std_ft": 10.7,
        "obs_vel_std_ft_s": 3.28,
        "accel_range": (2.5, 5.0),    # ~5-15 ft/s delta-V (gentle turn or speed shift)
        "dur_range": (2.0, 3.0),
        "lead_range": (3.0, 5.0),     # Post-commit window before nominal CPA
    },
    {
        "tier_id": 3,
        "name": "Tier 3: Aggressive Maneuver",
        "short": "T3\nAgg. Man.",
        "obs_pos_std_ft": 10.7,
        "obs_vel_std_ft_s": 3.28,
        "accel_range": (6.0, 10.0),   # Crosses above belief sigma_a = 7.5 ft/s^2
        "dur_range": (2.0, 3.0),      # ~12-30 ft/s delta-V (steep turn / strong surge)
        "lead_range": (2.5, 4.5),     # Late post-commit maneuver
    },
]

PLANNERS = [
    # (label, enable_replan, det_traf, w_traf, w_risk)
    ("Static-Only RRT*", False, False, 0.0, 0.0),
    ("Deterministic Dynamic RRT*", True, True, 1.0, 0.0),
    ("Risk-Aware RRT* (DWNA)", True, False, 1.0, 2.0),
]


# ---------------------------------------------------------------------------
# Scenario Generation & Metric Helpers
# ---------------------------------------------------------------------------

def build_paired_crossing_scenario(
    tier_cfg: Dict[str, Any],
    trial_seed: int,
    own_start: np.ndarray,
    own_speed: float,
    intr_speed: float = 40.0,
) -> Tuple[GroundTruthIntruder, float, float, float]:
    """
    Constructs a paired perpendicular crossing encounter guaranteed to have an
    exact nominal collision at (x_cross, 1000) at t = t_cpa.
    Returns (intruder, x_cross, t_cpa, accel_mag).
    """
    rng = np.random.default_rng(trial_seed)
    t_cpa = float(rng.uniform(18.0, 22.0))
    x_cross = float(own_start[0] + own_speed * t_cpa)
    y_start = float(own_start[1] + intr_speed * t_cpa)

    accel_schedule: List[Tuple[float, float, float, float]] = []
    accel_mag = 0.0
    if tier_cfg["accel_range"] is not None:
        a_lo, a_hi = tier_cfg["accel_range"]
        d_lo, d_hi = tier_cfg["dur_range"]
        l_lo, l_hi = tier_cfg["lead_range"]

        accel_mag = float(rng.uniform(a_lo, a_hi))
        dur = float(rng.uniform(d_lo, d_hi))
        lead_before_cpa = float(rng.uniform(l_lo, l_hi))
        t_on = max(0.5, t_cpa - lead_before_cpa)
        t_off = t_on + dur

        # 70% lateral turn (East/West), 30% longitudinal speed surge/brake (never reverses heading)
        if rng.random() < 0.70:
            sign = 1.0 if rng.random() < 0.5 else -1.0
            ax, ay = sign * accel_mag, 0.0
        else:
            # Cap braking so intruder groundspeed never drops below 15 ft/s
            max_brake = (intr_speed - 15.0) / max(dur, 1e-6)
            if rng.random() < 0.5:
                ax, ay = 0.0, -accel_mag                      # Speed up southbound
            else:
                ax, ay = 0.0, min(accel_mag, max_brake)       # Slow down southbound

        accel_schedule.append((t_on, t_off, ax, ay))

    intruder = GroundTruthIntruder(
        id="INTR_0",
        position=np.array([x_cross, y_start], dtype=np.float64),
        velocity=np.array([0.0, -intr_speed], dtype=np.float64),
        radius=5.0,
        accel_schedule=accel_schedule,
    )
    return intruder, x_cross, t_cpa, accel_mag


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Returns (proportion_pct, lo_pct, hi_pct) using the Wilson score interval."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def safe_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value, returning NaN if degenerate."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 5 or np.allclose(diff, 0.0):
        return float("nan")
    try:
        _, p_val = wilcoxon(diff)
        return float(p_val)
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------------------
# Campaign 1 Execution Loop
# ---------------------------------------------------------------------------

def run_campaign1(
    n_trials: int = 100,
    base_seed: int = 2000,
    output_root: Optional[Path] = None,
    show_plot: bool = False,
    vehicle_cfg: Optional[VehicleConfig] = None,
    use_dubins: bool = False,
    dubins_step: float = 90.0,
    dubins_radius: float = 240.0,
) -> Path:
    bounds = ((0.0, 2000.0), (0.0, 2000.0))
    start = np.array([200.0, 1000.0], dtype=np.float64)
    goal = np.array([1800.0, 1000.0], dtype=np.float64)
    own_speed = float(vehicle_cfg.cruise_speed_fps) if vehicle_cfg is not None else 40.0
    dt = 0.05
    max_sim_time = 80.0

    # Locked dynamic parameters (from Layer 1 verification + strict t_buf > T_max)
    d_min_eval = 50.0            # Ground-truth separation requirement [ft]
    d_min_planner = 52.5         # Symmetric controller-tracking margin (d_min + 2.5 ft)
    monitor_horizon_s = 10.0     # Trigger lookahead H_mon [s]
    plan_horizon_s = 16.0        # Planning lookahead H_plan > H_mon [s]
    predict_step = 0.10          # Edge traffic sub-sampling [s]
    replan_budget_s = 0.50       # Wall-clock compute cap T_max [s]
    commit_buffer_s = 0.55       # Commit buffer t_buf > T_max [s]
    tau_replan = 0.10            # Soft-risk trigger threshold

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root = output_root or (Path(__file__).resolve().parent / "results")
    out_dir = root / f"{stamp}_DYNAMIC_CAMPAIGN1_CROSSING_n{n_trials}_seed{base_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "campaign": "DYNAMIC_CAMPAIGN1_PERPENDICULAR_CROSSING",
        "n_trials_per_tier": n_trials,
        "base_seed": base_seed,
        "vehicle_cfg": vehicle_cfg.to_dict() if vehicle_cfg is not None else None,
        "bounds": bounds,
        "own_speed_ft_s": own_speed,
        "dt_s": dt,
        "d_min_eval_ft": d_min_eval,
        "d_min_planner_ft": d_min_planner,
        "monitor_horizon_s": monitor_horizon_s,
        "plan_horizon_s": plan_horizon_s,
        "predict_step_s": predict_step,
        "replan_budget_s": replan_budget_s,
        "commit_buffer_s": commit_buffer_s,
        "tau_replan": tau_replan,
        "tiers": TIERS,
        "planners": [p[0] for p in PLANNERS],
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    total_runs = len(TIERS) * n_trials * len(PLANNERS)
    run_counter = 0
    t_campaign_0 = time.perf_counter()

    print(f"=== CAMPAIGN 1 STARTED: {len(TIERS)} tiers x {n_trials} trials x {len(PLANNERS)} planners = {total_runs} runs ===")
    pbar = SimulationProgressBar(total_steps=total_runs, description="Campaign 1")

    try:
        for tier in TIERS:
            tier_id = tier["tier_id"]
            t_tier_0 = time.perf_counter()

            for trial_idx in range(n_trials):
                trial_seed = base_seed + tier_id * 1000 + trial_idx
                planner_seed = trial_seed + 10_000
                sensor_seed = trial_seed + 20_000

                intr_template, x_cross, t_cpa, accel_mag = build_paired_crossing_scenario(
                    tier_cfg=tier,
                    trial_seed=trial_seed,
                    own_start=start,
                    own_speed=own_speed,
                )

                for label, enable_replan, det_traf, w_traf, w_risk in PLANNERS:
                    world = World(
                        Bounds=bounds,
                        Start=start.copy(),
                        Goal=goal.copy(),
                        Obstacles=[],
                        Traffic=[],
                    )
                    if vehicle_cfg is None:
                        agent = HolonomicAgent(
                            position=start.copy(),
                            velocity=np.zeros(2, dtype=np.float64),
                            current_trgt=goal.copy(),
                            world=world,
                            radius=5.0,
                            speed=own_speed,
                        )
                    else:
                        agent = build_agent(
                            world=world,
                            vehicle_cfg=vehicle_cfg,
                            start_heading=0.0,
                        )

                    if use_dubins:
                        agent.planner = DubinsRiskAwareRRTStar_Planner(
                            world=world,
                            name=label,
                            max_iter=4000,          # 4000 in C2, 10000 in C3
                            max_time=replan_budget_s,          # replan_budget_s in C2, init_plan_budget_s in C3
                            step_size=dubins_step,
                            search_radius=dubins_radius,
                            vehicle_radius=vehicle_cfg.radius_ft if vehicle_cfg else 5.0,
                            vehicle_speed=own_speed,
                            planner_bank_limit_deg=vehicle_cfg.planner_bank_limit_deg if vehicle_cfg else 25.0,
                            collision_step=10.0,
                            predict_step=predict_step,
                            SM=10.0,
                            static_dclear=100.0,
                            traf_min_sep=d_min_planner,
                            max_traffic_horizon=plan_horizon_s if enable_replan else 0.0,
                            deterministic_traffic=det_traf,
                            w_dis=1.0,
                            w_risk=w_risk,
                            w_static=0.0,
                            w_traf=w_traf,
                            seed=planner_seed,
                        )
                    else:
                        agent.planner = RiskAwareRRTStar_Planner(
                            world=world,
                            name=label,
                            max_iter=4000,
                            max_time=replan_budget_s,
                            step_size=50.0,
                            search_radius=120.0,
                            vehicle_speed=own_speed,
                            collision_step=10.0,
                            predict_step=predict_step,
                            SM=10.0,
                            static_dclear=100.0,
                            traf_min_sep=d_min_planner,
                            max_traffic_horizon=plan_horizon_s if enable_replan else 0.0,
                            deterministic_traffic=det_traf,
                            w_dis=1.0,
                            w_risk=w_risk,
                            w_static=0.0,
                            w_traf=w_traf,
                            seed=planner_seed,
                        )

                    dyn_cfg = DynamicSimConfig(
                        intruders=[intr_template],
                        adsb_rate_hz=2.0,
                        obs_pos_std_ft=tier["obs_pos_std_ft"],
                        obs_vel_std_ft_s=tier["obs_vel_std_ft_s"],
                        sensor_seed=sensor_seed,
                        enable_replanning=enable_replan,
                        replan_budget_s=replan_budget_s,
                        commit_buffer_s=commit_buffer_s,
                        deadline_slack_s=0.04,       # Strictly inside t_buf = 0.55 s
                        monitor_horizon_s=monitor_horizon_s,
                        tau_replan=tau_replan,
                        min_sep_ft=d_min_eval,
                        belief_builder=make_belief_builder(),
                        risk_monitor_fn=make_traffic_risk_monitor(
                            world=world,
                            traf_min_sep=d_min_planner,
                            max_traffic_horizon=plan_horizon_s,
                            deterministic_traffic=det_traf,
                        ),
                    )

                    log = run_sim(
                        world=world,
                        agent=agent,
                        dt=dt,
                        max_time=max_sim_time,
                        dynamic_cfg=dyn_cfg,
                    )

                    traj = np.asarray([s[:2] for s in log.agent_trajectory], dtype=np.float64)
                    exec_len = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))) if len(traj) > 1 else float("nan")
                    track = evaluate_trackability_metrics(sim_log=log, sm_ft=10.0, planned_path_len=None, executed_path_len=exec_len)


                    if len(traj) > 0:
                        cross_idx = int(np.argmin(np.abs(traj[:, 0] - x_cross)))
                        y_cross = float(traj[cross_idx, 1])
                        pass_side = "NORTH" if y_cross > 1015.0 else ("SOUTH" if y_cross < 985.0 else "STRAIGHT")
                    else:
                        pass_side = "NONE"

                    rp = log.replan_events
                    n_rp = len(rp)
                    n_acc = sum(1 for e in rp if e.accepted)
                    n_hard = sum(1 for e in rp if e.trigger_type == "HARD_BREACH")
                    n_soft = sum(1 for e in rp if e.trigger_type == "SOFT_RISK")
                    n_fallbacks = sum(1 for e in rp if e.fallback_used)
                    n_within_tbuf = sum(1 for e in rp if e.compute_time_s <= commit_buffer_s)
                    rp_times = [e.compute_time_s for e in rp]
                    mean_rp_tc = float(np.mean(rp_times)) if rp_times else 0.0
                    max_rp_tc = float(np.max(rp_times)) if rp_times else 0.0

                    collision_free_goal = bool(log.success)
                    safe_success = bool(log.success and (not log.sep_violation))
                    hull_collision = bool(log.collision_type == "TRAFFIC_COLLISION")

                    rows.append(
                        {
                            "tier_id": tier_id,
                            "tier_name": tier["name"],
                            "trial_idx": trial_idx,
                            "trial_seed": trial_seed,
                            "planner": label,
                            "t_cpa_nom": t_cpa,
                            "x_cross_nom": x_cross,
                            "gt_accel_mag": accel_mag,
                            "collision_free_goal": collision_free_goal,
                            "safe_success": safe_success,
                            "hull_collision": hull_collision,
                            "sep_violation": bool(log.sep_violation),
                            "sep_violation_time_s": float(log.sep_violation_time_s),
                            "min_cpa_ft": float(log.min_traffic_sep_ft) if log.min_traffic_sep_ft is not None else float("nan"),
                            "exec_path_len_ft": exec_len,
                            "sim_time_s": float(log.sim_time),
                            "pass_side": pass_side,
                            "replan_total": n_rp,
                            "replan_accepted": n_acc,
                            "replan_hard": n_hard,
                            "replan_soft": n_soft,
                            "replan_fallbacks": n_fallbacks,
                            "replan_within_tbuf": n_within_tbuf,
                            "mean_replan_tc_s": mean_rp_tc,
                            "max_replan_tc_s": max_rp_tc,
                            "collision_type": log.collision_type or "NONE",
                            **track,
                        }
                    )

                    run_counter += 1
                    pbar.pbar.set_postfix(
                        tier=f"T{tier_id}",
                        trial=f"{trial_idx + 1}/{n_trials}",
                        refresh=False,
                    )
                    pbar(time.perf_counter() - t_campaign_0)

                    dt_tier = time.perf_counter() - t_tier_0
                    # pbar.pbar.write(
                    #     f"  Completed {tier['name']} ({n_trials} paired trials) "
                    #     f"in {dt_tier:.1f} s [{run_counter}/{total_runs}]"
                    # )
    finally:
        pbar.close()

        


    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "trials.csv", index=False)

    summary_df = summarize_and_print(df, out_dir)
    plot_campaign1_results(df, summary_df, d_min_eval, out_dir, show=show_plot)

    print(f"=== CAMPAIGN 1 COMPLETE in {time.perf_counter() - t_campaign_0:.1f} s | Output: {out_dir} ===")
    return out_dir


# ---------------------------------------------------------------------------
# Statistical Summary & AIAA Figure Generation
# ---------------------------------------------------------------------------

def summarize_and_print(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    summary_rows = []
    print("\n" + "=" * 130)
    print(
        f"{'Tier':<26} | {'Planner':<26} | {'SafeSucc%':>9} | {'CollFree%':>9} | "
        f"{'MinCPA Mean/P05':>16} | {'PIF':>6} | {'PassN%':>6} | {'Replans(H/S)':>12} | {'Tc<=tbuf':>8}"
    )
    print("-" * 130)

    for tier in TIERS:
        tid = tier["tier_id"]
        tdf = df[df["tier_id"] == tid]

        det_df = tdf[tdf["planner"] == "Deterministic Dynamic RRT*"].set_index("trial_idx")

        for label, *_ in PLANNERS:
            pdf = tdf[tdf["planner"] == label].set_index("trial_idx")
            n = len(pdf)
            k_safe = int(pdf["safe_success"].sum())
            k_cf = int(pdf["collision_free_goal"].sum())
            safe_pct, safe_lo, safe_hi = wilson_ci(k_safe, n)
            cf_pct = 100.0 * k_cf / max(n, 1)

            cpa = pdf["min_cpa_ft"].dropna()
            cpa_mean = float(cpa.mean()) if len(cpa) else float("nan")
            cpa_sd = float(cpa.std()) if len(cpa) else float("nan")
            cpa_p05 = float(np.percentile(cpa, 5)) if len(cpa) else float("nan")

            # Path Inefficiency Factor (PIF) relative to Deterministic Dynamic RRT* on paired completed flights
            common = pdf.index.intersection(det_df.index)
            both_cf = [
                i for i in common
                if bool(pdf.loc[i, "collision_free_goal"]) and bool(det_df.loc[i, "collision_free_goal"])
            ]
            if both_cf:
                pif = float(
                    (pdf.loc[both_cf, "exec_path_len_ft"] / det_df.loc[both_cf, "exec_path_len_ft"]).mean()
                )
            else:
                pif = float("nan")

            # Paired Wilcoxon test on MinCPA vs. Deterministic Dynamic RRT*
            cpa_p = safe_wilcoxon_p(pdf.loc[common, "min_cpa_ft"], det_df.loc[common, "min_cpa_ft"]) if label != "Deterministic Dynamic RRT*" else float("nan")

            pass_n_pct = 100.0 * float((pdf["pass_side"] == "NORTH").mean())
            mean_rp = float(pdf["replan_accepted"].mean())
            mean_h = float(pdf["replan_hard"].mean())
            mean_s = float(pdf["replan_soft"].mean())
            tot_rp = int(pdf["replan_total"].sum())
            tot_ok = int(pdf["replan_within_tbuf"].sum())
            dl_pct = (100.0 * tot_ok / tot_rp) if tot_rp > 0 else 100.0
            p95_tc = float(np.percentile(pdf["max_replan_tc_s"], 95)) if tot_rp > 0 else 0.0

            cf_df = pdf[pdf["collision_free_goal"]]
            has_fw = "cte_mean_ft" in pdf.columns and pdf["cte_mean_ft"].notna().any()
            if has_fw and len(cf_df) > 0:
                cte_mean = float(cf_df["cte_mean_ft"].mean())
                cte_p95 = float(cf_df["cte_p95_ft"].mean())
                cte_max = float(cf_df["cte_max_ft"].max())
                cte_in_sm = float(cf_df["cte_within_sm_pct"].mean())
                sat_pct = float(100.0 * cf_df["turn_sat_frac"].mean())
                omega_rms = float(cf_df["omega_rms_rad_s"].mean())
            else:
                cte_mean = cte_p95 = cte_max = cte_in_sm = sat_pct = omega_rms = float("nan")

            print(
                f"{tier['name']:<26} | {label:<26} | {safe_pct:8.1f}% | {cf_pct:8.1f}% | "
                f"{cpa_mean:7.1f} / {cpa_p05:6.1f} | {pif:6.3f} | {pass_n_pct:5.1f}% | "
                f"{mean_rp:4.2f} ({mean_h:.1f}/{mean_s:.1f}) | {dl_pct:7.1f}%"
            )

            summary_rows.append(
                {
                    "tier_id": tid,
                    "tier_name": tier["name"],
                    "planner": label,
                    "n_trials": n,
                    "safe_succ_pct": safe_pct,
                    "safe_ci_lo": safe_lo,
                    "safe_ci_hi": safe_hi,
                    "coll_free_pct": cf_pct,
                    "cpa_mean_ft": cpa_mean,
                    "cpa_sd_ft": cpa_sd,
                    "cpa_p05_ft": cpa_p05,
                    "cpa_wilcoxon_p_vs_det": cpa_p,
                    "pif_vs_det": pif,
                    "pass_north_pct": pass_n_pct,
                    "mean_replan_acc": mean_rp,
                    "mean_replan_hard": mean_h,
                    "mean_replan_soft": mean_s,
                    "deadline_compliance_pct": dl_pct,
                    "p95_max_tc_s": p95_tc,
                    "cte_mean_ft": cte_mean,
                    "cte_p95_ft": cte_p95,
                    "cte_max_ft": cte_max,
                    "cte_within_sm_pct": cte_in_sm,
                    "turn_sat_pct": sat_pct,
                    "omega_rms_rad_s": omega_rms,
                }
            )
        print("-" * 130)

    print("=" * 130 + "\n")
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    return summary_df


def plot_campaign1_results(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    d_min: float,
    out_dir: Path,
    show: bool = False,
) -> None:
    """Generates AIAA two-column Campaign 1 sensitivity figure (Safe Success & Min CPA)."""
    styles = {
        "Static-Only RRT*": ("#64748b", ":", "s"),
        "Deterministic Dynamic RRT*": ("#d95f02", "--", "^"),
        "Risk-Aware RRT* (DWNA)": ("#1f78b4", "-", "o"),
    }
    x = np.arange(len(TIERS))
    x_labels = [t["short"] for t in TIERS]

    with plt.rc_context(AIAA_RC_PARAMS):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.75))

        # Panel (a): Safe Mission Success Rate (%) with 95% Wilson CI
        for label, *_ in PLANNERS:
            sub = summary_df[summary_df["planner"] == label].sort_values("tier_id")
            color, ls, marker = styles[label]
            y = sub["safe_succ_pct"].to_numpy()
            yerr_lo = np.maximum(y - sub["safe_ci_lo"].to_numpy(), 0.0)
            yerr_hi = np.maximum(sub["safe_ci_hi"].to_numpy() - y, 0.0)
            ax1.errorbar(
                x, y, yerr=[yerr_lo, yerr_hi],
                color=color, linestyle=ls, marker=marker, markersize=5,
                linewidth=1.3, capsize=2.5, elinewidth=0.9, label=label,
            )

        ax1.set_title("(a) Safe Mission Success ($\\min d \\geq d_{\\min}$)", pad=5)
        ax1.set_xticks(x)
        ax1.set_xticklabels(x_labels)
        ax1.set_ylabel("Safe Mission Success (%)")
        ax1.set_ylim(-5, 108)
        ax1.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1")

        # Panel (b): Ground-Truth Minimum CPA (Mean +/- IQR band + P05 marker)
        offsets = {"Static-Only RRT*": -0.18, "Deterministic Dynamic RRT*": 0.0, "Risk-Aware RRT* (DWNA)": 0.18}
        for label, *_ in PLANNERS:
            color, ls, marker = styles[label]
            means, q25s, q75s, p05s = [], [], [], []
            for t in TIERS:
                vals = df[(df["tier_id"] == t["tier_id"]) & (df["planner"] == label)]["min_cpa_ft"].dropna().to_numpy()
                means.append(float(np.mean(vals)))
                q25s.append(float(np.percentile(vals, 25)))
                q75s.append(float(np.percentile(vals, 75)))
                p05s.append(float(np.percentile(vals, 5)))
            xs = x + offsets[label]
            ax2.plot(xs, means, color=color, linestyle=ls, marker=marker, markersize=5, lw=1.3)
            ax2.vlines(xs, q25s, q75s, color=color, lw=2.2, alpha=0.35)
            ax2.scatter(xs, p05s, color=color, marker="_", s=36, lw=1.2)

        ax2.axhline(d_min, color="#e31a1c", linestyle="-.", lw=1.0, label=f"$d_{{\\min}} = {d_min:g}$ ft")
        ax2.set_title("(b) Ground-Truth Min. Separation (Mean, IQR, $P_{05}$)", pad=5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(x_labels)
        ax2.set_ylabel("Minimum Separation, CPA (ft)")
        ax2.set_ylim(bottom=0)
        ax2.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1")

        handles, labels = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(
            handles + h2, labels + l2,
            loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04),
        )
        fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))

        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"campaign1_uncertainty_sensitivity.{ext}", dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    # Run a fast 10-trial smoke test first, then switch to n_trials=100 for publication data
    run_campaign1(n_trials=100, base_seed=2000, show_plot=True)