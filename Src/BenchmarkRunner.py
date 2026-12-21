from __future__ import annotations

import copy
import gc
import inspect
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from Agent import HolonomicAgent, VehicleConfig, DubinsAgent
from BenchmarkReporter import BenchmarkReporter, TrialResult
from HeadlessRunner import SimLog, run_sim
from ProgressBar import SimulationProgressBar
from Risk_Eval import RiskEvaluation
from SimpleLogger import log_simulation_end, log_simulation_start
from SimpleObstacles import CircularObstacle, Obstacle
from SimpleWorld import World


# ---------------------------------------------------------------------------
# Experiment Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PlannerSpec:
    name: str
    planner_cls: type
    kwargs: dict[str, Any] = field(default_factory=dict)

    def build(self, world: World, planner_seed: Optional[int] = None) -> Any:
        """
        Instantiates the planner on a fresh World copy.
        Injects a paired algorithmic seed if the planner accepts `seed`
        and it was not explicitly fixed in `kwargs`.
        """
        call_kwargs = dict(self.kwargs)
        if planner_seed is not None and "seed" not in call_kwargs:
            params = inspect.signature(self.planner_cls.__init__).parameters
            if "seed" in params:
                call_kwargs["seed"] = planner_seed
        return self.planner_cls(world=world, **call_kwargs)


@dataclass
class WorldGenConfig:
    bounds: tuple[tuple[float, float], tuple[float, float]]
    start: np.ndarray
    goal: np.ndarray
    num_obstacles: int | tuple[int, int] = (15, 40)  # fixed int or (min, max) inclusive
    radius_range: tuple[float, float] = (100.0, 350.0)
    start_goal_clearance: float = 250.0              # min gap from obstacle edge to start/goal
    min_obstacle_gap: float = 50.0                   # min gap between obstacle edges when allow_overlap=False
    allow_overlap: bool = False
    max_attempts_per_obstacle: int = 100


# ---------------------------------------------------------------------------
# World Generation
# ---------------------------------------------------------------------------

def generate_mc_world(cfg: WorldGenConfig, seed: Optional[int] = None) -> World:
    """Generates a deterministic, randomized World with guaranteed start/goal clearance."""
    rng = np.random.default_rng(seed)

    (x_min, x_max), (y_min, y_max) = cfg.bounds
    start = cfg.start.astype(np.float64)
    goal = cfg.goal.astype(np.float64)

    if isinstance(cfg.num_obstacles, tuple):
        target_count = int(rng.integers(cfg.num_obstacles[0], cfg.num_obstacles[1] + 1))
    else:
        target_count = cfg.num_obstacles

    obstacles: list[Obstacle] = []
    placed: list[tuple[np.ndarray, float]] = []

    for _ in range(target_count):
        for _ in range(cfg.max_attempts_per_obstacle):
            r = float(rng.uniform(cfg.radius_range[0], cfg.radius_range[1]))

            cx = float(rng.uniform(x_min + r, x_max - r))
            cy = float(rng.uniform(y_min + r, y_max - r))
            center = np.array([cx, cy], dtype=np.float64)

            if np.linalg.norm(center - start) < (r + cfg.start_goal_clearance):
                continue
            if np.linalg.norm(center - goal) < (r + cfg.start_goal_clearance):
                continue

            if not cfg.allow_overlap:
                overlaps = any(
                    np.linalg.norm(center - prev_c) < (r + prev_r + cfg.min_obstacle_gap)
                    for prev_c, prev_r in placed
                )
                if overlaps:
                    continue

            obstacles.append(CircularObstacle(c=center, r=r))
            placed.append((center, r))
            break

    return World(
        Bounds=cfg.bounds,
        Start=start.copy(),
        Goal=goal.copy(),
        Obstacles=obstacles,
    )


# ---------------------------------------------------------------------------
# Per-Trial Metric & Outcome Extraction
# ---------------------------------------------------------------------------

def compute_obstacle_density(world: World) -> float:
    (x_min, x_max), (y_min, y_max) = world.Bounds
    domain_area = (x_max - x_min) * (y_max - y_min)
    if domain_area <= 0:
        return 0.0
    obs_area = 0.0
    for obs in world.Obstacles or []:
        r = getattr(obs, "r", getattr(obs, "radius", 0.0))
        obs_area += float(np.pi * (r ** 2))
    return float(obs_area / domain_area)


def compute_path_geometry(points: Any) -> dict[str, Optional[float]]:
    """Computes path length and turning-angle smoothness from a 2D point sequence."""
    if points is None or len(points) < 2:
        return {"length": None, "total_turn_rad": None, "max_turn_rad": None}

    pts = np.asarray([p[:2] for p in points], dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(np.sum(seg_lens))

    valid = seg_lens > 1e-9
    valid_diffs = diffs[valid]
    valid_lens = seg_lens[valid]

    if len(valid_diffs) < 2:
        return {"length": total_len, "total_turn_rad": 0.0, "max_turn_rad": 0.0}

    unit_vecs = valid_diffs / valid_lens[:, None]
    dots = np.einsum("ij,ij->i", unit_vecs[:-1], unit_vecs[1:])
    angles = np.arccos(np.clip(dots, -1.0, 1.0))

    return {
        "length": total_len,
        "total_turn_rad": float(np.sum(angles)),
        "max_turn_rad": float(np.max(angles)),
    }


def compute_min_clearance(trajectory: Any, world: World) -> Optional[float]:
    """Minimum Euclidean clearance from trajectory points to nearest circular obstacle edge."""
    if trajectory is None or len(trajectory) == 0:
        return None
    obstacles = world.Obstacles or []
    if not obstacles:
        return None

    pts = np.asarray([p[:2] for p in trajectory], dtype=np.float64)
    centers = np.array(
        [getattr(o, "c", getattr(o, "c")) for o in obstacles],
        dtype=np.float64,
    )
    radii = np.array(
        [getattr(o, "r", getattr(o, "r", 0.0)) for o in obstacles],
        dtype=np.float64,
    )

    dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2) - radii[None, :]
    return float(np.min(dists))


def evaluate_trajectory_risk_full(
    trajectory: Any,
    risk_evaluator: RiskEvaluation,
    agent_speed: float,
    exposure_threshold: float = 0.0,
) -> dict[str, Optional[float]]:
    """
    Time-integrated post-hoc risk profile matching R(P) = sum(R * dt).
    Uses explicit timestamps when trajectory stores [x, y, t], else dt = ds / agent_speed.
    """
    empty: dict[str, Optional[float]] = {
        "risk_integral_s": None,
        "time_avg_risk": None,
        "max_risk": None,
        "p95_risk": None,
        "exposure_time_s": None,
        "exposed_pct": None,
        "risk_integral_dist": None,
    }
    if trajectory is None or len(trajectory) == 0:
        return empty

    arr = np.asarray(trajectory, dtype=np.float64)
    pts = arr[:, :2]
    risks = np.array(
        [risk_evaluator.evaluate_StaticRisk(point=pt) for pt in pts],
        dtype=np.float64,
    )

    if len(pts) > 1:
        seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        seg_risks = 0.5 * (risks[:-1] + risks[1:])
        # Always compute physical segment duration from arc length / speed
        # (unless an explicit monotonic simulation timestamp array is passed)
        seg_dt = seg_lengths / max(agent_speed, 1e-9)

        total_time = float(np.sum(seg_dt))
        risk_integral_s = float(np.sum(seg_risks * seg_dt))
        time_avg_risk = (risk_integral_s / total_time) if total_time > 0 else float(np.mean(risks))
        exposure_time_s = float(np.sum(seg_dt[seg_risks > exposure_threshold]))
        exposed_pct = (100.0 * exposure_time_s / total_time) if total_time > 0 else 0.0
        risk_integral_dist = float(np.sum(seg_risks * seg_lengths))
    # if len(pts) > 1:
    #     seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    #     seg_risks = 0.5 * (risks[:-1] + risks[1:])

    #     if arr.shape[1] >= 3:
    #         seg_dt = np.maximum(np.diff(arr[:, 2]), 0.0)
    #     else:
    #         seg_dt = seg_lengths / max(agent_speed, 1e-9)

    #     total_time = float(np.sum(seg_dt))
    #     risk_integral_s = float(np.sum(seg_risks * seg_dt))
    #     time_avg_risk = (risk_integral_s / total_time) if total_time > 0 else float(np.mean(risks))
    #     exposure_time_s = float(np.sum(seg_dt[seg_risks > exposure_threshold]))
    #     exposed_pct = (100.0 * exposure_time_s / total_time) if total_time > 0 else 0.0
    #     risk_integral_dist = float(np.sum(seg_risks * seg_lengths))
    else:
        risk_integral_s = 0.0
        time_avg_risk = float(risks[0])
        exposure_time_s = 0.0
        exposed_pct = 0.0
        risk_integral_dist = 0.0

    return {
        "risk_integral_s": risk_integral_s,
        "time_avg_risk": time_avg_risk,
        "max_risk": float(np.max(risks)),
        "p95_risk": float(np.percentile(risks, 95)),
        "exposure_time_s": exposure_time_s,
        "exposed_pct": exposed_pct,
        "risk_integral_dist": risk_integral_dist,
    }


def classify_trial_outcome(
    sim_log: SimLog,
    agent: HolonomicAgent,
    world: World,
    max_time: float,
    min_clearance: Optional[float],
    mission_time_s: Optional[float],
) -> tuple[bool, bool, str, str, Optional[str]]:
    """
    Returns (plan_success, exec_success, failure_stage, failure_reason, planner_info_reason).
    """
    planner_log = sim_log.plannerLog or {}
    info = planner_log.get("info", planner_log) if isinstance(planner_log, dict) else {}
    planner_reason = info.get("reason") if isinstance(info, dict) else None

    has_plan = agent.plan is not None and len(agent.plan) > 0
    plan_success = (
        bool(planner_log.get("success", has_plan))
        if isinstance(planner_log, dict)
        else has_plan
    )

    if sim_log.success:
        return True, True, "NONE", "NONE", planner_reason

    # 1. Planning-stage failure
    if not plan_success or not has_plan:
        if getattr(agent, "planner_timeout", False) or (
            planner_reason and "timeout" in str(planner_reason).lower()
        ):
            return False, False, "PLANNING", "PLAN_TIMEOUT", planner_reason
        if planner_reason and "iter" in str(planner_reason).lower():
            return False, False, "PLANNING", "MAX_ITER_EXCEEDED", planner_reason
        return False, False, "PLANNING", "PLAN_NO_PATH", planner_reason

    # 2. Execution-stage failure
    if getattr(sim_log, "collision", False) or (min_clearance is not None and min_clearance <= 0.0):
        return True, False, "EXECUTION", "COLLISION", planner_reason

    traj = sim_log.agent_trajectory
    if traj is not None and len(traj) > 0:
        last_pt = np.asarray(traj[-1][:2], dtype=np.float64)
        (x_min, x_max), (y_min, y_max) = world.Bounds
        if not (x_min <= last_pt[0] <= x_max and y_min <= last_pt[1] <= y_max):
            return True, False, "EXECUTION", "OUT_OF_BOUNDS", planner_reason

    if getattr(sim_log, "timeout", False) or (
        mission_time_s is not None and mission_time_s >= max_time - 1e-3
    ):
        return True, False, "EXECUTION", "SIM_TIMEOUT", planner_reason

    sim_reason = getattr(sim_log, "reason", getattr(sim_log, "termination_reason", None))
    if sim_reason:
        return True, False, "EXECUTION", str(sim_reason).upper(), planner_reason

    return True, False, "EXECUTION", "EXEC_UNKNOWN", planner_reason


def _extract_planner_iterations(planner_log: Any) -> Optional[int]:
    if not isinstance(planner_log, dict):
        return None
    if planner_log.get("iterations") is not None:
        return int(planner_log["iterations"])
    info = planner_log.get("info")
    if isinstance(info, dict) and info.get("iterations") is not None:
        return int(info["iterations"])
    return None

def evaluate_trackability_metrics(
    sim_log: Any,
    sm_ft: float = 10.0,
    planned_path_len: Optional[float] = None,
    executed_path_len: Optional[float] = None,
) -> dict[str, Optional[float]]:
    """
    Extracts fixed-wing tracking and turn-rate metrics from SimLog.
    Returns all-None dictionary for HolonomicAgent runs (empty telemetry arrays).
    """
    empty: dict[str, Optional[float]] = {
        "cte_mean_ft": None,
        "cte_p95_ft": None,
        "cte_max_ft": None,
        "cte_within_sm_pct": None,
        "turn_sat_frac": None,
        "omega_rms_rad_s": None,
        "exec_plan_len_ratio": None,
    }

    cte_raw = getattr(sim_log, "cte_history_ft", None)
    omega_raw = getattr(sim_log, "omega_history_rad_s", None)
    omega_max = getattr(sim_log, "omega_max_rad_s", None)

    if not cte_raw or len(cte_raw) <= 1:
        return empty

    cte = np.asarray(cte_raw[1:], dtype=np.float64)
    omega = np.asarray(omega_raw[1:], dtype=np.float64) if (omega_raw and len(omega_raw) > 1) else np.empty(0)

    out = dict(empty)
    out["cte_mean_ft"] = float(np.mean(cte))
    out["cte_p95_ft"] = float(np.percentile(cte, 95))
    out["cte_max_ft"] = float(np.max(cte))
    out["cte_within_sm_pct"] = float(100.0 * np.mean(cte <= float(sm_ft)))

    if omega.size > 0:
        out["omega_rms_rad_s"] = float(np.sqrt(np.mean(omega * omega)))
        if omega_max is not None and omega_max > 1e-9:
            out["turn_sat_frac"] = float(np.mean(np.abs(omega) >= 0.99 * float(omega_max)))

    if (
        planned_path_len is not None
        and executed_path_len is not None
        and planned_path_len > 1e-6
    ):
        out["exec_plan_len_ratio"] = float(executed_path_len / planned_path_len)

    return out


# ---------------------------------------------------------------------------
# Paired Monte Carlo Benchmark Runner
# ---------------------------------------------------------------------------

def run_planner_benchmark(
    world_cfg: WorldGenConfig,
    planners: list[PlannerSpec],
    num_iterations: int = 10,
    base_seed: int = 42,
    agent_speed: float = 40.0,
    max_time: float = 300.0,
    case_name: str = "BENCHMARK",
    risk_resolution: float = 1.0,
    static_dclear: float = 100.0,
    exposure_threshold: float = 0.0,
    baseline_planner: Optional[str] = None,
    generate_plots: bool = True,
    output_root: Optional[Path] = None,
    log_per_run: bool = False,
    vehicle_cfg: Optional[VehicleConfig] = None,
    sm_ft: float = 10.0,
) -> tuple[dict[str, list[TrialResult]], Path]:
    """
    Executes N paired Monte Carlo trials across all PlannerSpecs, logs a structured
    statistical summary, and exports a thesis-ready report bundle.
    """
    start_time = time.monotonic_ns()
    log_simulation_start(case_name)

    results: dict[str, list[TrialResult]] = {p.name: [] for p in planners}
    total_runs = num_iterations * len(planners)

    print("\n")
    progressbar = SimulationProgressBar(
        total_steps=total_runs,
        description="Planner Benchmark:",
    )

    step = 0
    for i in range(num_iterations):
        trial_seed = base_seed + i
        planner_seed = trial_seed + 10_000  # Isolate planner RNG from environment RNG
        base_world = generate_mc_world(world_cfg, seed=trial_seed)

        # Shared static-world metrics & Risk Oracle (identical across all planners for trial i)
        straight_line_dist = float(np.linalg.norm(base_world.Goal - base_world.Start))
        obstacle_density = compute_obstacle_density(base_world)
        num_obstacles = len(base_world.Obstacles or [])

        risk_evaluator = RiskEvaluation(
            world=base_world,
            resolution=risk_resolution,
            static_dclear=static_dclear,
        )

        for spec in planners:
            world = copy.deepcopy(base_world)

            if vehicle_cfg is not None and vehicle_cfg.vehicle_type == "fixed_wing":
                agent = DubinsAgent(
                    position=world.Start.copy(),
                    velocity=np.zeros(2, dtype=np.float64),
                    current_trgt=world.Goal.copy(),
                    world=world,
                    vehicle_cfg=vehicle_cfg,
                    heading=None,  # Auto-align to first leg of initial plan at t=0
                )
                eff_speed = float(vehicle_cfg.cruise_speed_fps)
            else:
                agent = HolonomicAgent(
                    position=world.Start.copy(),
                    velocity=np.zeros(2, dtype=np.float64),
                    current_trgt=world.Goal.copy(),
                    world=world,
                    speed=agent_speed,
                    vehicle_cfg=vehicle_cfg,
                )
                eff_speed = float(agent.speed)

            agent.planner = spec.build(world=world, planner_seed=planner_seed)
            agent.plan = None

            sim_log = run_sim(world=world, agent=agent, max_time=max_time)

            planner_log = sim_log.plannerLog or {}
            plan_time_s = (
                planner_log["Plan_Time"] / 1e9
                if isinstance(planner_log, dict) and "Plan_Time" in planner_log
                else None
            )
            planner_iters = _extract_planner_iterations(planner_log)

            planned_geom = compute_path_geometry(agent.plan)
            traj = sim_log.agent_trajectory
            exec_geom = compute_path_geometry(traj)
            min_clearance = compute_min_clearance(traj, world)

            final_dist_to_goal = (
                float(np.linalg.norm(np.asarray(traj[-1][:2], dtype=np.float64) - world.Goal))
                if traj is not None and len(traj) > 0
                else None
            )

            # mission_time_s = getattr(sim_log, "sim_time", getattr(sim_log, "time", None))
            # if mission_time_s is None and traj is not None and len(traj) > 0 and len(traj[0]) >= 3:
            #     mission_time_s = float(traj[-1][2] - traj[0][2])

            exec_len = exec_geom["length"]
            sim_flight_time_s = getattr(sim_log, "sim_time", None)
            if sim_flight_time_s is None and exec_len is not None and eff_speed > 0:
                sim_flight_time_s = exec_len / eff_speed

            plan_ok, exec_ok, fail_stage, fail_reason, planner_reason = classify_trial_outcome(
                sim_log=sim_log,
                agent=agent,
                world=world,
                max_time=max_time,
                min_clearance=min_clearance,
                mission_time_s=sim_flight_time_s
            )

            # Evaluate risk strictly on successful trials so crashed/partial paths do not bias averages
            if sim_log.success:
                risk_stats = evaluate_trajectory_risk_full(
                    trajectory=traj,
                    risk_evaluator=risk_evaluator,
                    agent_speed=eff_speed,
                    exposure_threshold=exposure_threshold,
                )
            else:
                risk_stats = {
                    "risk_integral_s": None,
                    "time_avg_risk": None,
                    "max_risk": None,
                    "p95_risk": None,
                    "exposure_time_s": None,
                    "exposed_pct": None,
                    "risk_integral_dist": None,
                }


            track_states = evaluate_trackability_metrics(
                sim_log=sim_log,
                sm_ft=sm_ft,
                planned_path_len=planned_geom["length"],
                executed_path_len=exec_geom["length"],
            )

            exec_len = exec_geom["length"]
            stretch_ratio = (
                (exec_len / straight_line_dist)
                if (sim_log.success and exec_len is not None and straight_line_dist > 0)
                else None
            )

            trial = TrialResult(
                trial_idx=i,
                seed=trial_seed,
                planner_name=spec.name,
                num_obstacles=num_obstacles,
                obstacle_density=obstacle_density,
                straight_line_dist=straight_line_dist,
                success=bool(sim_log.success),
                plan_success=plan_ok,
                exec_success=exec_ok,
                failure_stage=fail_stage,
                failure_reason=fail_reason,
                planner_info_reason=planner_reason,
                final_dist_to_goal=final_dist_to_goal,
                plan_time_s=plan_time_s,
                planner_iterations=planner_iters,
                num_waypoints=len(agent.plan) if agent.plan is not None else 0,
                planned_path_len=planned_geom["length"],
                mission_time_s=float(sim_flight_time_s) if sim_flight_time_s is not None else None,
                sim_steps=len(traj) if traj is not None else 0,
                executed_path_len=exec_len,
                path_stretch_ratio=stretch_ratio,
                total_turn_angle_rad=exec_geom["total_turn_rad"],
                max_turn_angle_rad=exec_geom["max_turn_rad"],
                min_clearance=min_clearance,
                **risk_stats,
                **track_states,
            )
            results[spec.name].append(trial)

            if log_per_run and trial.success and trial.risk_integral_s is not None:
                logging.info(
                    f"[Trial {i:03d} | Seed {trial_seed} | {spec.name}] "
                    f"R(P)={trial.risk_integral_s:.2f}s | "
                    f"TimeAvgRisk={trial.time_avg_risk:.4f} | "
                    f"ExpTime={trial.exposure_time_s:.2f}s"
                )

            del sim_log, agent, world
            step += 1
            progressbar(time_s=step)

        if (i + 1) % 25 == 0:
            gc.collect()

    progressbar.close()
    print("\n")
    log_simulation_end(start_time, total_runs)

    reporter = BenchmarkReporter(
        results=results,
        world_cfg=world_cfg,
        planners=planners,
        case_name=case_name,
        num_iterations=num_iterations,
        base_seed=base_seed,
        baseline_planner=baseline_planner or (planners[0].name if planners else None),
        extra_meta={
            "agent_speed": vehicle_cfg.cruise_speed_fps if vehicle_cfg else agent_speed,
            "vehicle_cfg": vehicle_cfg.to_dict() if vehicle_cfg is not None else None,
            "sm_ft": sm_ft,
            "max_time": max_time,
            "risk_resolution": risk_resolution,
            "static_dclear": static_dclear,
            "exposure_threshold": exposure_threshold,
        },
        output_root=output_root,
    )
    reporter.log_console_summary()
    run_dir = reporter.save_all(generate_plots=generate_plots)

    return results, run_dir