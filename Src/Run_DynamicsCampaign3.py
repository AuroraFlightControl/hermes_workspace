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

from Agent import HolonomicAgent, VehicleConfig, build_agent
from BenchmarkRunner import WorldGenConfig, generate_mc_world
from HeadlessRunner import DynamicSimConfig, GroundTruthIntruder, run_sim
from ProgressBar import SimulationProgressBar
from Risk_Eval import make_belief_builder, make_traffic_risk_monitor
from RiskAwareRRTStar import RiskAwareRRTStar_Planner
from SimpleWorld import World
from TrialPlotter import AIAA_RC_PARAMS
from DubinsRiskAwareRRTStar import DubinsRiskAwareRRTStar_Planner

from BenchmarkRunner import evaluate_trackability_metrics


# ---------------------------------------------------------------------------
# Campaign 3 Traffic Density Levels & Planner Matrix
# ---------------------------------------------------------------------------

TRAFFIC_LEVELS = [
    {"k_id": 0, "k_intruders": 3, "k_corridor": 2, "name": "K = 3 (Low Density)",    "short": "K=3\nLow"},
    {"k_id": 1, "k_intruders": 5, "k_corridor": 3, "name": "K = 5 (Medium Density)", "short": "K=5\nMed"},
    {"k_id": 2, "k_intruders": 8, "k_corridor": 4, "name": "K = 8 (High Density)",   "short": "K=8\nHigh"},
]

PLANNERS = [
    # (label, enable_replan, det_traf, w_static, w_traf, w_risk)
    ("Static-Only RRT*",           False, False, 1.0, 0.0, 0.0),
    ("Deterministic Dynamic RRT*", True,  True,  1.0, 1.0, 0.0),
    ("Risk-Aware RRT* (DWNA)",     True,  False, 1.0, 1.0, 2.0),
]


# ---------------------------------------------------------------------------
# Multi-Intruder Corridor + Ambient Traffic Generator
# ---------------------------------------------------------------------------

def _sample_tier2_maneuver(
    rng: np.random.Generator,
    vel: np.ndarray,
    t_ref: float,
) -> List[Tuple[float, float, float, float]]:
    """
    Generates a kinematically realistic Tier 2 unmodeled maneuver (2.5-5.0 ft/s^2,
    2.0-3.0 s duration) initiated 3.0-5.0 s before nominal encounter time `t_ref`.
    70% lateral turn perpendicular to heading; 30% bounded longitudinal surge/brake.
    """
    speed = float(np.linalg.norm(vel))
    if speed <= 1e-6:
        return []

    u_hat = vel / speed
    n_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float64)

    accel_mag = float(rng.uniform(2.5, 5.0))
    dur = float(rng.uniform(2.0, 3.0))
    lead = float(rng.uniform(3.0, 5.0))
    t_on = max(1.0, t_ref - lead)
    t_off = t_on + dur

    if rng.random() < 0.70:
        sign = 1.0 if rng.random() < 0.5 else -1.0
        a_vec = sign * accel_mag * n_hat
    else:
        if rng.random() < 0.5:
            # Longitudinal speed-up (capped so speed stays <= 75 ft/s)
            max_surge = max(0.0, (75.0 - speed) / dur)
            a_vec = min(accel_mag, max_surge) * u_hat
        else:
            # Longitudinal braking (capped so speed never drops below 15 ft/s)
            max_brake = max(0.0, (speed - 15.0) / dur)
            a_vec = -min(accel_mag, max_brake) * u_hat

    return [(t_on, t_off, float(a_vec[0]), float(a_vec[1]))]


def build_multi_intruder_traffic(
    world: World,
    k_intruders: int,
    k_corridor: int,
    traffic_seed: int,
    own_speed: float = 40.0,
    start_clearance_ft: float = 400.0,
    goal_clearance_ft: float = 300.0,
    d_min_eval: float = 50.0,
) -> List[GroundTruthIntruder]:
    """
    Builds K Tier 2 non-cooperative intruders on the 6,076 x 6,076 ft cluttered domain:
      - `k_corridor` intruders aimed through static-free points near the nominal diagonal
        corridor at staggered encounter times (ensuring genuine multi-hazard encounters).
      - `k_intruders - k_corridor` ambient intruders crossing the central sector.
    All spawn positions at t = 0 satisfy feasibility clearance from Start/Goal and d_min.
    """
    rng = np.random.default_rng(traffic_seed)
    start = np.asarray(world.Start[:2], dtype=np.float64)
    goal = np.asarray(world.Goal[:2], dtype=np.float64)
    diag_vec = goal - start
    diag_len = float(np.linalg.norm(diag_vec))
    u_diag = diag_vec / max(diag_len, 1e-9)
    n_diag = np.array([-u_diag[1], u_diag[0]], dtype=np.float64)
    nom_flight_t = diag_len / own_speed  # ~211.8 s

    intruders: List[GroundTruthIntruder] = []
    spawn_positions: List[np.ndarray] = []

    def _spawn_is_valid(p0: np.ndarray) -> bool:
        if float(np.linalg.norm(p0 - start)) < start_clearance_ft:
            return False
        if float(np.linalg.norm(p0 - goal)) < goal_clearance_ft:
            return False
        for prev in spawn_positions:
            if float(np.linalg.norm(p0 - prev)) < 2.0 * d_min_eval:
                return False
        return True

    # 1. Staggered Corridor-Intersecting Intruders
    # Partition [35 s, nom_flight_t - 35 s] into k_corridor non-overlapping time windows
    t_lo_global = 35.0
    t_hi_global = max(t_lo_global + 30.0, nom_flight_t - 35.0)
    slot_edges = np.linspace(t_lo_global, t_hi_global, k_corridor + 1)

    for idx in range(k_corridor):
        placed = False
        for _ in range(80):
            t_enc = float(rng.uniform(slot_edges[idx] + 2.0, slot_edges[idx + 1] - 2.0))
            # Nominal ownship arrival along diagonal (~1.05x stretch accounts for clutter)
            s_along = float(np.clip((t_enc / 1.05) * own_speed, 600.0, diag_len - 600.0))
            lat_off = float(rng.uniform(-300.0, 300.0))
            p_enc = start + s_along * u_diag + lat_off * n_diag

            # Ensure encounter occurs in static free space (not buried inside an obstacle)
            if not world.is_collision_free(point=p_enc, inflate=40.0):
                continue

            intr_speed = float(rng.uniform(30.0, 55.0))
            # Crossing / converging angle relative to diagonal: +/- [45 deg, 150 deg]
            rel_angle = float(rng.uniform(math.radians(45.0), math.radians(150.0)))
            if rng.random() < 0.5:
                rel_angle = -rel_angle
            base_heading = math.atan2(u_diag[1], u_diag[0]) + rel_angle
            vel = intr_speed * np.array([math.cos(base_heading), math.sin(base_heading)], dtype=np.float64)

            p0 = p_enc - vel * t_enc
            if not _spawn_is_valid(p0):
                continue

            accel_sched = _sample_tier2_maneuver(rng, vel, t_ref=t_enc)
            intruders.append(
                GroundTruthIntruder(
                    id=f"CORR_{idx}",
                    position=p0,
                    velocity=vel,
                    radius=5.0,
                    accel_schedule=accel_sched,
                )
            )
            spawn_positions.append(p0)
            placed = True
            break

        if not placed:
            # Deterministic fallback crossing mid-slot if heavy clutter rejected all 80 samples
            t_enc = 0.5 * (slot_edges[idx] + slot_edges[idx + 1])
            p_enc = start + (t_enc / 1.05) * own_speed * u_diag
            vel = 40.0 * (n_diag if idx % 2 == 0 else -n_diag)
            p0 = p_enc - vel * t_enc
            intruders.append(
                GroundTruthIntruder(
                    id=f"CORR_{idx}",
                    position=p0,
                    velocity=vel,
                    radius=5.0,
                    accel_schedule=_sample_tier2_maneuver(rng, vel, t_ref=t_enc),
                )
            )
            spawn_positions.append(p0)

    # 2. Ambient Sector Traffic (Secondary / Detour Conflicts)
    (xmin, xmax), (ymin, ymax) = world.Bounds
    k_ambient = max(0, k_intruders - k_corridor)
    for j in range(k_ambient):
        for _ in range(80):
            # Spawn inside or near sector perimeter, heading toward central operating box
            p0 = np.array(
                [rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)],
                dtype=np.float64,
            )
            if not _spawn_is_valid(p0):
                continue
            aim = np.array(
                [rng.uniform(xmin + 1000.0, xmax - 1000.0), rng.uniform(ymin + 1000.0, ymax - 1000.0)],
                dtype=np.float64,
            )
            vec = aim - p0
            if np.linalg.norm(vec) < 500.0:
                continue
            intr_speed = float(rng.uniform(30.0, 55.0))
            vel = (vec / np.linalg.norm(vec)) * intr_speed
            t_man = float(rng.uniform(30.0, 165.0))
            intruders.append(
                GroundTruthIntruder(
                    id=f"AMB_{j}",
                    position=p0,
                    velocity=vel,
                    radius=5.0,
                    accel_schedule=_sample_tier2_maneuver(rng, vel, t_ref=t_man),
                )
            )
            spawn_positions.append(p0)
            break

    return intruders


# ---------------------------------------------------------------------------
# Post-Hoc Static Clutter & Statistical Helpers
# ---------------------------------------------------------------------------

def evaluate_static_metrics(
    traj_xy: np.ndarray,
    world: World,
    dt: float,
    static_dclear: float = 100.0,
) -> Tuple[float, float]:
    """
    Computes (static_risk_integral_s, min_static_clearance_ft) directly from the
    executed ground-truth trajectory at physical step `dt`.
    """
    if len(traj_xy) == 0 or not world.Obstacles:
        return 0.0, float("inf")

    # Vectorized fast path for circular obstacles exposing (center, r) or (x, y, r)
    centers, radii = [], []
    can_vectorize = True
    for obs in world.Obstacles:
        if hasattr(obs, "center") and hasattr(obs, "r"):
            centers.append(np.asarray(obs.c[:2], dtype=np.float64))
            radii.append(float(obs.r))
        elif hasattr(obs, "x") and hasattr(obs, "y") and hasattr(obs, "r"):
            centers.append(np.array([float(obs.x), float(obs.y)], dtype=np.float64))
            radii.append(float(obs.r))
        else:
            can_vectorize = False
            break

    if can_vectorize and centers:
        c_arr = np.asarray(centers, dtype=np.float64)            # (M, 2)
        r_arr = np.asarray(radii, dtype=np.float64)              # (M,)
        diff = traj_xy[:, None, :] - c_arr[None, :, :]           # (N, M, 2)
        clr = np.linalg.norm(diff, axis=2) - r_arr[None, :]      # (N, M)
        min_clr_per_pt = np.min(clr, axis=1)                     # (N,)
    else:
        min_clr_per_pt = np.array(
            [min(obs.distance(point=pt) for obs in world.Obstacles) for pt in traj_xy],
            dtype=np.float64,
        )

    min_static_clr = float(np.min(min_clr_per_pt))
    risk_vals = np.clip((static_dclear - min_clr_per_pt) / static_dclear, 0.0, 1.0)
    if len(risk_vals) > 1:
        # Trapezoidal integration over true physical flight time
        risk_integral = float(np.sum(0.5 * (risk_vals[:-1] + risk_vals[1:]) * dt))
    else:
        risk_integral = 0.0

    return risk_integral, min_static_clr


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def safe_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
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
# Main Campaign 3 Execution Loop
# ---------------------------------------------------------------------------

def run_campaign3(
    n_trials: int = 10,
    base_seed: int = 5000,
    output_root: Optional[Path] = None,
    show_plot: bool = False,
    vehicle_cfg: Optional[VehicleConfig] = None,
    use_dubins: bool = False,
    dubins_step: float = 90.0,
    dubins_radius: float = 240.0,
) -> Path:
    # Frozen 1-nmi static clutter specification (matching Campaign 1 hold-out benchmark)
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
    straight_dist_ft = float(np.linalg.norm(world_cfg.goal - world_cfg.start))

    own_speed = float(vehicle_cfg.cruise_speed_fps) if vehicle_cfg is not None else 40.0
    dt = 0.05
    max_sim_time = 320.0

    # Locked static + dynamic planner parameters
    step_size = 50.0
    search_radius = 120.0
    max_iter_init = 10000
    init_plan_budget_s = 1.50        # Pre-departure global route budget [s]
    replan_budget_s = 0.50           # Online in-flight replanning cap T_max [s]
    commit_buffer_s = 0.55           # Strictly > T_max [s]
    deadline_slack_s = 0.04          # Inside commit_buffer_s [s]

    sm_static = 10.0
    static_dclear = 100.0
    d_min_eval = 50.0                # Ground-truth LoS standard [ft]
    d_min_planner = 52.5             # Symmetric guidance tracking margin [ft]
    monitor_horizon_s = 10.0         # H_mon [s]
    plan_horizon_s = 16.0            # H_plan > H_mon [s]
    predict_step = 0.10              # Edge traffic sub-sampling [s]
    tau_replan = 0.10                # Soft-risk trigger threshold

    # Tier 2 surveillance noise (fixed physical belief remains sigma_p=10.7, sigma_v=3.28, sigma_a=7.5)
    obs_pos_std_ft = 10.7
    obs_vel_std_ft_s = 3.28

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root = output_root or (Path(__file__).resolve().parent / "results")
    out_dir = root / f"{stamp}_DYNAMIC_CAMPAIGN3_CLUTTER_MULTI_n{n_trials}_seed{base_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "campaign": "DYNAMIC_CAMPAIGN3_CLUTTER_MULTI_INTRUDER",
        "n_trials_per_k": n_trials,
        "base_seed": base_seed,
        "vehicle_cfg": vehicle_cfg.to_dict() if vehicle_cfg is not None else None,
        "bounds": world_cfg.bounds,
        "num_obstacles": world_cfg.num_obstacles,
        "own_speed_ft_s": own_speed,
        "dt_s": dt,
        "max_sim_time_s": max_sim_time,
        "step_size_ft": step_size,
        "search_radius_ft": search_radius,
        "max_iter_init": max_iter_init,
        "init_plan_budget_s": init_plan_budget_s,
        "replan_budget_s": replan_budget_s,
        "commit_buffer_s": commit_buffer_s,
        "sm_static_ft": sm_static,
        "static_dclear_ft": static_dclear,
        "d_min_eval_ft": d_min_eval,
        "d_min_planner_ft": d_min_planner,
        "monitor_horizon_s": monitor_horizon_s,
        "plan_horizon_s": plan_horizon_s,
        "predict_step_s": predict_step,
        "tau_replan": tau_replan,
        "obs_pos_std_ft": obs_pos_std_ft,
        "obs_vel_std_ft_s": obs_vel_std_ft_s,
        "weather_weight_w_wx": 0.0,
        "traffic_levels": TRAFFIC_LEVELS,
        "planners": [p[0] for p in PLANNERS],
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    total_runs = len(TRAFFIC_LEVELS) * n_trials * len(PLANNERS)
    run_counter = 0
    t_campaign_0 = time.perf_counter()

    print(
        f"=== CAMPAIGN 3 STARTED: {len(TRAFFIC_LEVELS)} densities x "
        f"{n_trials} trials x {len(PLANNERS)} planners = {total_runs} runs ==="
    )
    pbar = SimulationProgressBar(total_steps=total_runs, description="Campaign 3")

    try:
        for lvl in TRAFFIC_LEVELS:
            k_id = lvl["k_id"]
            k_intr = lvl["k_intruders"]
            k_corr = lvl["k_corridor"]
            t_lvl_0 = time.perf_counter()

            for trial_idx in range(n_trials):
                # Identical static map seed across K levels for paired density scaling,
                # paired traffic & sensor seeds across all 3 planners within each (K, trial).
                map_seed = base_seed + trial_idx
                traffic_seed = base_seed + (k_id + 1) * 10_000 + trial_idx
                planner_seed = base_seed + (k_id + 1) * 20_000 + trial_idx
                sensor_seed = base_seed + (k_id + 1) * 30_000 + trial_idx

                # Generate reference static world once to build static-free traffic tracks
                ref_world = generate_mc_world(world_cfg, seed=map_seed)
                n_obs = len(ref_world.Obstacles) if ref_world.Obstacles else 0
                intruder_templates = build_multi_intruder_traffic(
                    world=ref_world,
                    k_intruders=k_intr,
                    k_corridor=k_corr,
                    traffic_seed=traffic_seed,
                    own_speed=own_speed,
                    d_min_eval=d_min_eval,
                )

                for label, enable_replan, det_traf, w_static, w_traf, w_risk in PLANNERS:
                    # Fresh World instance per planner prevents any cross-planner Traffic state leak
                    world = generate_mc_world(world_cfg, seed=map_seed)
                    world.Traffic = []

                    if vehicle_cfg is None:
                        agent = HolonomicAgent(
                            position=world.Start.copy(),
                            velocity=np.zeros(2, dtype=np.float64),
                            current_trgt=world.Goal.copy(),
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
                            max_iter=max_iter_init,          # 4000 in C2, 10000 in C3
                            max_time=init_plan_budget_s,          # replan_budget_s in C2, init_plan_budget_s in C3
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
                            w_static=w_static,               # 0.0 in C2, 1.0 in C3
                            w_traf=w_traf,
                            seed=planner_seed,
                        )
                    else:
                        agent.planner = RiskAwareRRTStar_Planner(
                            world=world,
                            name=label,
                            max_iter=max_iter_init,
                            max_time=init_plan_budget_s,
                            step_size=step_size,
                            search_radius=search_radius,
                            vehicle_speed=own_speed,
                            collision_step=10.0,
                            predict_step=predict_step,
                            SM=sm_static,
                            static_dclear=static_dclear,
                            traf_min_sep=d_min_planner,
                            max_traffic_horizon=plan_horizon_s if enable_replan else 0.0,
                            deterministic_traffic=det_traf,
                            w_dis=1.0,
                            w_risk=w_risk,
                            w_static=w_static,
                            w_traf=w_traf,
                            seed=planner_seed,
                        )

                    dyn_cfg = DynamicSimConfig(
                        intruders=intruder_templates,
                        adsb_rate_hz=2.0,
                        obs_pos_std_ft=obs_pos_std_ft,
                        obs_vel_std_ft_s=obs_vel_std_ft_s,
                        sensor_seed=sensor_seed,
                        enable_replanning=enable_replan,
                        replan_budget_s=replan_budget_s,
                        commit_buffer_s=commit_buffer_s,
                        deadline_slack_s=deadline_slack_s,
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
                    exec_len = (
                        float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
                        if len(traj) > 1
                        else float("nan")
                    )

                    track = evaluate_trackability_metrics(sim_log=log, sm_ft=10.0, planned_path_len=None, executed_path_len=exec_len)

                    static_risk_s, min_static_clr = evaluate_static_metrics(
                        traj_xy=traj,
                        world=world,
                        dt=dt,
                        static_dclear=static_dclear,
                    )

                    init_plan_s = (
                        float(log.plannerLog["Plan_Time"]) / 1e9
                        if log.plannerLog and "Plan_Time" in log.plannerLog
                        else float("nan")
                    )
                    init_plan_ok = bool(log.plannerLog.get("Success", False)) if log.plannerLog else False

                    rp = log.replan_events
                    n_rp = len(rp)
                    n_acc = sum(1 for e in rp if e.accepted)
                    n_hard = sum(1 for e in rp if e.trigger_type == "HARD_BREACH")
                    n_soft = sum(1 for e in rp if e.trigger_type == "SOFT_RISK")
                    n_fb = sum(1 for e in rp if e.fallback_used)
                    n_no_path = sum(1 for e in rp if e.reason == "NO_FEASIBLE_PATH")
                    n_dl_miss = sum(1 for e in rp if e.reason == "DEADLINE_EXCEEDED")
                    n_hyst_rej = sum(1 for e in rp if e.reason == "HYSTERESIS_REJECTED")
                    n_within_tbuf = sum(1 for e in rp if e.compute_time_s <= commit_buffer_s)

                    rp_times = [e.compute_time_s for e in rp]
                    mean_rp_tc = float(np.mean(rp_times)) if rp_times else 0.0
                    max_rp_tc = float(np.max(rp_times)) if rp_times else 0.0
                    total_rp_tc = float(np.sum(rp_times)) if rp_times else 0.0

                    collision_free_goal = bool(log.success)
                    safe_success = bool(log.success and (not log.sep_violation))

                    rows.append(
                        {
                            "k_id": k_id,
                            "k_intruders": k_intr,
                            "k_name": lvl["name"],
                            "trial_idx": trial_idx,
                            "map_seed": map_seed,
                            "traffic_seed": traffic_seed,
                            "num_obstacles": n_obs,
                            "planner": label,
                            "init_plan_ok": init_plan_ok,
                            "init_plan_s": init_plan_s,
                            "collision_free_goal": collision_free_goal,
                            "safe_success": safe_success,
                            "static_collision": bool(log.collision_type == "STATIC"),
                            "traffic_collision": bool(log.collision_type == "TRAFFIC_COLLISION"),
                            "timeout": bool(log.timeout),
                            "sep_violation": bool(log.sep_violation),
                            "sep_violation_time_s": float(log.sep_violation_time_s),
                            "min_cpa_ft": float(log.min_traffic_sep_ft) if log.min_traffic_sep_ft is not None else float("nan"),
                            "static_risk_s": static_risk_s,
                            "min_static_clr_ft": min_static_clr,
                            "exec_path_len_ft": exec_len,
                            "stretch_ratio": exec_len / straight_dist_ft if np.isfinite(exec_len) else float("nan"),
                            "sim_time_s": float(log.sim_time),
                            "replan_total": n_rp,
                            "replan_accepted": n_acc,
                            "replan_hard": n_hard,
                            "replan_soft": n_soft,
                            "replan_fallbacks": n_fb,
                            "fb_no_path": n_no_path,
                            "fb_deadline": n_dl_miss,
                            "fb_hysteresis": n_hyst_rej,
                            "replan_within_tbuf": n_within_tbuf,
                            "mean_replan_tc_s": mean_rp_tc,
                            "max_replan_tc_s": max_rp_tc,
                            "total_replan_tc_s": total_rp_tc,
                            "collision_type": log.collision_type or ("TIMEOUT" if log.timeout else "NONE"),
                            **track,
                        }
                    )

                    run_counter += 1
                    pbar.pbar.set_postfix(
                        K=k_intr,
                        trial=f"{trial_idx + 1}/{n_trials}",
                        refresh=False,
                    )
                    pbar(time.perf_counter() - t_campaign_0)

            dt_lvl = time.perf_counter() - t_lvl_0
            pbar.pbar.write(
                f"  Completed {lvl['name']} ({n_trials} paired trials) "
                f"in {dt_lvl:.1f} s [{run_counter}/{total_runs}]"
            )
    finally:
        pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "trials.csv", index=False)

    summary_df = summarize_and_print(df, out_dir)
    plot_campaign3_results(df, summary_df, d_min_eval, out_dir, show=show_plot)

    print(f"=== CAMPAIGN 3 COMPLETE in {time.perf_counter() - t_campaign_0:.1f} s | Output: {out_dir} ===")
    return out_dir


# ---------------------------------------------------------------------------
# Statistical Summary & Diagnostics
# ---------------------------------------------------------------------------

def summarize_and_print(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    summary_rows = []
    print("\n" + "=" * 148)
    print(
        f"{'Density':<22} | {'Planner':<26} | {'SafeSucc%':>9} | {'CollFree%':>9} | "
        f"{'MinCPA Mean/P05':>16} | {'StaticRisk(s)':>13} | {'MinClr':>6} | {'PIF':>6} | "
        f"{'Replans(H/S)':>13} | {'FB':>4} | {'Tc<=tbuf':>8}"
    )
    print("-" * 148)

    for lvl in TRAFFIC_LEVELS:
        k_val = lvl["k_intruders"]
        kdf = df[df["k_intruders"] == k_val]
        det_df = kdf[kdf["planner"] == "Deterministic Dynamic RRT*"].set_index("trial_idx")

        for label, *_ in PLANNERS:
            pdf = kdf[kdf["planner"] == label].set_index("trial_idx")
            n = len(pdf)
            k_safe = int(pdf["safe_success"].sum())
            k_cf = int(pdf["collision_free_goal"].sum())
            safe_pct, safe_lo, safe_hi = wilson_ci(k_safe, n)
            cf_pct = 100.0 * k_cf / max(n, 1)

            cpa = pdf["min_cpa_ft"].dropna()
            cpa_mean = float(cpa.mean()) if len(cpa) else float("nan")
            cpa_sd = float(cpa.std()) if len(cpa) else float("nan")
            cpa_p05 = float(np.percentile(cpa, 5)) if len(cpa) else float("nan")

            # Static risk & clearance over collision-free completed missions
            cf_mask = pdf["collision_free_goal"]
            sr = pdf.loc[cf_mask, "static_risk_s"].dropna()
            sr_mean = float(sr.mean()) if len(sr) else float("nan")
            sr_sd = float(sr.std()) if len(sr) else float("nan")
            sc = pdf.loc[cf_mask, "min_static_clr_ft"].dropna()
            sc_mean = float(sc.mean()) if len(sc) else float("nan")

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

            is_det = (label == "Deterministic Dynamic RRT*")
            cpa_p = safe_wilcoxon_p(pdf.loc[common, "min_cpa_ft"], det_df.loc[common, "min_cpa_ft"]) if not is_det else float("nan")
            rp_p = safe_wilcoxon_p(pdf.loc[common, "replan_accepted"], det_df.loc[common, "replan_accepted"]) if not is_det else float("nan")
            sr_p = safe_wilcoxon_p(pdf.loc[both_cf, "static_risk_s"], det_df.loc[both_cf, "static_risk_s"]) if (not is_det and both_cf) else float("nan")

            mean_rp = float(pdf["replan_accepted"].mean())
            mean_h = float(pdf["replan_hard"].mean())
            mean_s = float(pdf["replan_soft"].mean())
            tot_rp = int(pdf["replan_total"].sum())
            tot_fb = int(pdf["replan_fallbacks"].sum())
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
                f"{lvl['name']:<22} | {label:<26} | {safe_pct:8.1f}% | {cf_pct:8.1f}% | "
                f"{cpa_mean:7.1f} / {cpa_p05:6.1f} | {sr_mean:5.2f} +/- {sr_sd:4.2f} | "
                f"{sc_mean:6.1f} | {pif:6.3f} | {mean_rp:5.2f} ({mean_h:3.1f}/{mean_s:3.1f}) | "
                f"{tot_fb:4d} | {dl_pct:7.1f}%"
            )

            summary_rows.append(
                {
                    "k_id": lvl["k_id"],
                    "k_intruders": k_val,
                    "k_name": lvl["name"],
                    "planner": label,
                    "n_trials": n,
                    "safe_succ_pct": safe_pct,
                    "safe_ci_lo": safe_lo,
                    "safe_ci_hi": safe_hi,
                    "coll_free_pct": cf_pct,
                    "static_collisions": int(pdf["static_collision"].sum()),
                    "traffic_collisions": int(pdf["traffic_collision"].sum()),
                    "timeouts": int(pdf["timeout"].sum()),
                    "cpa_mean_ft": cpa_mean,
                    "cpa_sd_ft": cpa_sd,
                    "cpa_p05_ft": cpa_p05,
                    "cpa_wilcoxon_p_vs_det": cpa_p,
                    "static_risk_mean_s": sr_mean,
                    "static_risk_sd_s": sr_sd,
                    "static_risk_wilcoxon_p_vs_det": sr_p,
                    "min_static_clr_mean_ft": sc_mean,
                    "pif_vs_det": pif,
                    "mean_replan_acc": mean_rp,
                    "mean_replan_hard": mean_h,
                    "mean_replan_soft": mean_s,
                    "replan_wilcoxon_p_vs_det": rp_p,
                    "total_replan_calls": tot_rp,
                    "total_fallbacks": tot_fb,
                    "fb_no_path": int(pdf["fb_no_path"].sum()),
                    "fb_deadline": int(pdf["fb_deadline"].sum()),
                    "fb_hysteresis": int(pdf["fb_hysteresis"].sum()),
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
        print("-" * 148)

    # Compact Failure & Fallback Diagnostic Breakdown
    print("Failure & Fallback Diagnostics:")
    for _, row in pd.DataFrame(summary_rows).iterrows():
        if row["static_collisions"] or row["traffic_collisions"] or row["timeouts"] or row["total_fallbacks"]:
            print(
                f"  [K={int(row['k_intruders'])}] {row['planner']:<26}: "
                f"StaticColl={int(row['static_collisions'])}, TrafColl={int(row['traffic_collisions'])}, "
                f"Timeout={int(row['timeouts'])} | Fallbacks={int(row['total_fallbacks'])} "
                f"(NoPath={int(row['fb_no_path'])}, Deadline={int(row['fb_deadline'])}, Hyst={int(row['fb_hysteresis'])})"
            )
    print("=" * 148 + "\n")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    return summary_df


# ---------------------------------------------------------------------------
# 2x2 AIAA Scaling Figure
# ---------------------------------------------------------------------------

def plot_campaign3_results(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    d_min: float,
    out_dir: Path,
    show: bool = False,
) -> None:
    styles = {
        "Static-Only RRT*":           ("#64748b", ":",  "s"),
        "Deterministic Dynamic RRT*": ("#d95f02", "--", "^"),
        "Risk-Aware RRT* (DWNA)":     ("#1f78b4", "-",  "o"),
    }
    offsets = {
        "Static-Only RRT*":           -0.18,
        "Deterministic Dynamic RRT*":  0.00,
        "Risk-Aware RRT* (DWNA)":      0.18,
    }
    x = np.arange(len(TRAFFIC_LEVELS))
    x_labels = [lvl["short"] for lvl in TRAFFIC_LEVELS]

    with plt.rc_context(AIAA_RC_PARAMS):
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.7))
        ax1, ax2, ax3, ax4 = axes.ravel()

        # (a) Safe Mission Success (%) with clamped 95% Wilson CI
        for label, *_ in PLANNERS:
            sub = summary_df[summary_df["planner"] == label].sort_values("k_id")
            color, ls, marker = styles[label]
            y = sub["safe_succ_pct"].to_numpy()
            yerr_lo = np.maximum(y - sub["safe_ci_lo"].to_numpy(), 0.0)
            yerr_hi = np.maximum(sub["safe_ci_hi"].to_numpy() - y, 0.0)
            ax1.errorbar(
                x, y, yerr=[yerr_lo, yerr_hi],
                color=color, linestyle=ls, marker=marker, markersize=5,
                linewidth=1.3, capsize=2.5, elinewidth=0.9, label=label,
            )
        ax1.set_title("(a) Safe Mission Success ($\\min d \\geq d_{\\min}$)", pad=4)
        ax1.set_xticks(x)
        ax1.set_xticklabels(x_labels)
        ax1.set_ylabel("Safe Mission Success (%)")
        ax1.set_ylim(-5, 108)
        ax1.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1")

        # (b) Ground-Truth Min. Traffic CPA (Mean, IQR, P05)
        for label, *_ in PLANNERS:
            color, ls, marker = styles[label]
            means, q25s, q75s, p05s = [], [], [], []
            for lvl in TRAFFIC_LEVELS:
                vals = df[
                    (df["k_intruders"] == lvl["k_intruders"]) & (df["planner"] == label)
                ]["min_cpa_ft"].dropna().to_numpy()
                means.append(float(np.mean(vals)) if len(vals) else float("nan"))
                q25s.append(float(np.percentile(vals, 25)) if len(vals) else float("nan"))
                q75s.append(float(np.percentile(vals, 75)) if len(vals) else float("nan"))
                p05s.append(float(np.percentile(vals, 5)) if len(vals) else float("nan"))
            xs = x + offsets[label]
            ax2.plot(xs, means, color=color, linestyle=ls, marker=marker, markersize=5, lw=1.3)
            ax2.vlines(xs, q25s, q75s, color=color, lw=2.2, alpha=0.35)
            ax2.scatter(xs, p05s, color=color, marker="_", s=36, lw=1.2)
        ax2.axhline(d_min, color="#e31a1c", linestyle="-.", lw=1.0, label=f"$d_{{\\min}}={d_min:g}$ ft")
        ax2.set_title("(b) Min. Traffic CPA (Mean, IQR, $P_{05}$)", pad=4)
        ax2.set_xticks(x)
        ax2.set_xticklabels(x_labels)
        ax2.set_ylabel("Minimum Separation (ft)")
        ax2.set_ylim(bottom=0)
        ax2.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1")

        # (c) Online Replanning Load (Accepted Replans per Flight)
        for label, enable_rp, *_ in PLANNERS:
            if not enable_rp:
                continue
            sub = summary_df[summary_df["planner"] == label].sort_values("k_id")
            color, ls, marker = styles[label]
            ax3.plot(
                x, sub["mean_replan_acc"].to_numpy(),
                color=color, linestyle=ls, marker=marker, markersize=5, lw=1.3,
            )
        ax3.set_title("(c) Online Replanning Load", pad=4)
        ax3.set_xticks(x)
        ax3.set_xticklabels(x_labels)
        ax3.set_ylabel("Mean Accepted Replans / Flight")
        ax3.set_ylim(bottom=0)
        ax3.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1")

        # (d) Static Clutter Risk Exposure R_obs(P) [s]
        for label, *_ in PLANNERS:
            sub = summary_df[summary_df["planner"] == label].sort_values("k_id")
            color, ls, marker = styles[label]
            ax4.errorbar(
                x + 0.5 * offsets[label],
                sub["static_risk_mean_s"].to_numpy(),
                yerr=sub["static_risk_sd_s"].to_numpy(),
                color=color, linestyle=ls, marker=marker, markersize=5,
                lw=1.3, capsize=2.5, elinewidth=0.9,
            )
        ax4.set_title("(d) Static Clutter Risk Exposure, $\\mathcal{R}_{\\mathrm{obs}}(\\mathcal{P})$", pad=4)
        ax4.set_xticks(x)
        ax4.set_xticklabels(x_labels)
        ax4.set_ylabel("Accumulated Static Risk (s)")
        ax4.set_ylim(bottom=0)
        ax4.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1")

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(
            h1 + h2, l1 + l2,
            loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
        )
        fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))

        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"campaign3_clutter_multi_intruder.{ext}", dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    # Start with a 10-trial smoke test (~5-7 min), then switch to n_trials=100 for publication data
    run_campaign3(n_trials=100, base_seed=5000, show_plot=True)