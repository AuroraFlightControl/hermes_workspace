# import math
# import numpy as np
# from typing import Optional, List

# class Node:
#     def __init__(self, point: np.ndarray):
#         self.point: np.ndarray = point
#         self.time: float = 0.0
#         self.parent: Optional["Node"] = None
#         self.children: List["Node"] = []
#         self.cost: float = 0.0

# def risk_along_path(self, to_node: Node, from_node: Node):
#     direction = to_node.point - from_node.point
#     distance = np.linalg.norm(direction)

#     dt = distance / self.vehicle_speed



#     steps = int(math.ceil(distance / self.collision_step))

#     for i in range(1, steps + 1):
#         intermediate_point = from_node.point + (direction / distance) * (i * self.collision_step)

        

# if __name__ == "__main__":

#     Node_1 = Node(point=np.array([0.0, 0.0], dtype=np.float64))

#     Node_2 = Node(point=np.array([10.0, 0.0], dtype=np.float64))

#     vehicle_speed = 1.0
#     dt_max = 0.15
#     ds_max = 5.0

#     direction = Node_2.point - Node_1.point
#     distance = np.linalg.norm(direction)

#     dt = distance / vehicle_speed

#     Num_Steps_Ceil = math.ceil(max(1, distance/ds_max, dt/dt_max))
#     Num_Steps = max(1, distance/ds_max, dt/dt_max)

#     print(f"\nDistance:\t\t {distance} ft")
#     print(f"Speed:\t\t\t {vehicle_speed} ft/s")
#     print(f"Time to Node:\t\t {dt} s\n\n")
#     print(f"Num Steps:\t\t {Num_Steps}, {Num_Steps_Ceil}")





# import numpy as np
# import matplotlib.pyplot as plt 
# from dataclasses import dataclass, field, asdict
# from typing import Optional, Any
# from datetime import datetime
# from random import Random
# import csv, json
# from pathlib import Path



# import logging, time, sys, copy

# from SimpleWorld import World
# from SimpleLogger import ColoredFormatter, log_simulation_start, log_simulation_end
# from HeadlessRunner import run_sim, SimLog
# from Agent import HolonomicAgent
# from ProgressBar import SimulationProgressBar
# from SimpleObstacles import CircularObstacle, Obstacle
# from SimpleAStar import AStarGridPlanner
# from SimpleRRT import RRT_Planner
# from SimpleRRTStar import RRTStar_Planner
# from SimplePlanner import Planner
# from RiskAwareRRTStar import RiskAwareRRTStar_Planner

# from Risk_Eval import RiskEvaluation


# # Logger configuration
# logger = logging.getLogger()
# logger.setLevel(logging.INFO)

# handler = logging.StreamHandler(sys.stdout)
# handler.setFormatter(ColoredFormatter())

# logger.handlers.clear()
# logger.addHandler(handler)

# ##########################

# @dataclass
# class PlannerSpec:
#     name: str
#     planner_cls: type
#     kwargs: dict[str, Any] = field(default_factory=dict)

#     def build(self, world: World):
#         return self.planner_cls(world=world, **self.kwargs)

# @dataclass
# class TrialResult:
#     # Identification & World Context
#     trial_idx: int
#     seed: int
#     planner_name: str
#     num_obstacles: int
#     obstacle_density: float          # fraction of domain area covered by obstacles
#     straight_line_dist: float

#     # Outcome & Failure Diagnostics
#     success: bool
#     plan_success: bool
#     exec_success: bool
#     failure_stage: str               # "NONE", "PLANNING", "EXECUTION"
#     failure_reason: str              # "NONE", "PLAN_NO_PATH", "PLAN_TIMEOUT", "COLLISION", "SIM_TIMEOUT", "OUT_OF_BOUNDS", "UNKNOWN"
#     planner_info_reason: Optional[str] = None
#     final_dist_to_goal: Optional[float] = None

#     # Planning Performance
#     plan_time_s: Optional[float] = None
#     planner_iterations: Optional[int] = None
#     num_waypoints: int = 0
#     planned_path_len: Optional[float] = None

#     # Execution & Path Quality
#     mission_time_s: Optional[float] = None
#     sim_steps: int = 0
#     executed_path_len: Optional[float] = None
#     path_stretch_ratio: Optional[float] = None   # executed_path_len / straight_line_dist
#     total_turn_angle_rad: Optional[float] = None
#     max_turn_angle_rad: Optional[float] = None

#     # Safety & Risk Profile
#     min_clearance: Optional[float] = None        # min distance from trajectory to nearest obstacle edge (<0 => collision)
#     avg_risk: Optional[float] = None
#     max_risk: Optional[float] = None
#     p95_risk: Optional[float] = None
#     agg_risk: Optional[float] = None
#     total_exposure: Optional[float] = None       # distance spent with risk > threshold
#     risk_integral: Optional[float] = None        # path-integrated risk: sum(avg_seg_risk * seg_len)
#     exposed_pct: Optional[float] = None          # % of executed path length with risk > threshold

# def compute_obstacle_density(world: World) -> float:
#     (x_min, x_max), (y_min, y_max) = world.Bounds
#     domain_area = (x_max - x_min) * (y_max - y_min)
#     if domain_area <= 0:
#         return 0.0
#     obs_area = 0.0
#     for obs in world.Obstacles or []:
#         r = getattr(obs, "r", getattr(obs, "radius", 0.0))
#         obs_area += float(np.pi * (r ** 2))
#     return float(obs_area / domain_area)


# def compute_path_geometry(points: Any) -> dict[str, Optional[float]]:
#     """Computes path length and turning-angle smoothness from a 2D point sequence."""
#     if points is None or len(points) < 2:
#         return {
#             "length": None,
#             "total_turn_rad": None,
#             "max_turn_rad": None,
#         }

#     pts = np.asarray([p[:2] for p in points], dtype=np.float64)
#     diffs = np.diff(pts, axis=0)
#     seg_lens = np.linalg.norm(diffs, axis=1)
#     total_len = float(np.sum(seg_lens))

#     # Filter out zero-length duplicate steps before computing turn angles
#     valid = seg_lens > 1e-9
#     valid_diffs = diffs[valid]
#     valid_lens = seg_lens[valid]

#     if len(valid_diffs) < 2:
#         return {"length": total_len, "total_turn_rad": 0.0, "max_turn_rad": 0.0}

#     unit_vecs = valid_diffs / valid_lens[:, None]
#     dots = np.einsum("ij,ij->i", unit_vecs[:-1], unit_vecs[1:])
#     angles = np.arccos(np.clip(dots, -1.0, 1.0))

#     return {
#         "length": total_len,
#         "total_turn_rad": float(np.sum(angles)),
#         "max_turn_rad": float(np.max(angles)),
#     }


# def compute_min_clearance(trajectory: Any, world: World) -> Optional[float]:
#     """Minimum Euclidean clearance from trajectory points to nearest circular obstacle edge."""
#     if trajectory is None or len(trajectory) == 0:
#         return None
#     obstacles = world.Obstacles or []
#     if not obstacles:
#         return float("inf")

#     pts = np.asarray([p[:2] for p in trajectory], dtype=np.float64)
#     centers = np.array(
#         [getattr(o, "c", getattr(o, "c")) for o in obstacles],
#         dtype=np.float64,
#     )
#     radii = np.array(
#         [getattr(o, "r", getattr(o, "r")) for o in obstacles],
#         dtype=np.float64,
#     )

#     # Vectorized (N_pts, N_obs) distance matrix
#     dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2) - radii[None, :]
#     return float(np.min(dists))


# def evaluate_trajectory_risk_full(
#     trajectory: Any,
#     risk_evaluator: RiskEvaluation,
#     exposure_threshold: float = 0.0,
# ) -> dict[str, Optional[float]]:
#     empty: dict[str, Optional[float]] = {
#         "avg_risk": None,
#         "max_risk": None,
#         "p95_risk": None,
#         "agg_risk": None,
#         "total_exposure": None,
#         "risk_integral": None,
#         "exposed_pct": None,
#     }
#     if trajectory is None or len(trajectory) == 0:
#         return empty

#     pts = np.asarray([p[:2] for p in trajectory], dtype=np.float64)
#     risks = np.array(
#         [
#             risk_evaluator.evaluate_StaticRisk(
#                 point=np.asarray(pt, dtype=np.float64).reshape(2)
#             )
#             for pt in pts
#         ],
#         dtype=np.float64,
#     )

#     if len(pts) > 1:
#         seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
#         seg_risks = 0.5 * (risks[:-1] + risks[1:])
#         total_len = float(np.sum(seg_lengths))
#         total_exposure = float(np.sum(seg_lengths[seg_risks > exposure_threshold]))
#         risk_integral = float(np.sum(seg_risks * seg_lengths))
#         exposed_pct = (100.0 * total_exposure / total_len) if total_len > 0 else 0.0
#     else:
#         total_exposure = 0.0
#         risk_integral = 0.0
#         exposed_pct = 0.0

#     return {
#         "avg_risk": float(np.mean(risks)),
#         "max_risk": float(np.max(risks)),
#         "p95_risk": float(np.percentile(risks, 95)),
#         "agg_risk": float(np.sum(risks)),
#         "total_exposure": total_exposure,
#         "risk_integral": risk_integral,
#         "exposed_pct": exposed_pct,
#     }

# def classify_trial_outcome(
#     sim_log: SimLog,
#     agent: HolonomicAgent,
#     world: World,
#     max_time: float,
#     min_clearance: Optional[float],
# ) -> tuple[bool, bool, str, str, Optional[str]]:
#     """
#     Returns (plan_success, exec_success, failure_stage, failure_reason, planner_info_reason).
#     """
#     planner_log = sim_log.plannerLog or {}
#     info = planner_log.get("info", planner_log) if isinstance(planner_log, dict) else {}
#     planner_reason = info.get("reason") if isinstance(info, dict) else None

#     has_plan = agent.plan is not None and len(agent.plan) > 0
#     plan_success = bool(planner_log.get("success", has_plan)) if isinstance(planner_log, dict) else has_plan

#     if sim_log.success:
#         return True, True, "NONE", "NONE", planner_reason

#     # 1. Planning-stage failure
#     if not plan_success or not has_plan:
#         if getattr(agent, "planner_timeout", False) or (
#             planner_reason and "timeout" in str(planner_reason).lower()
#         ):
#             return False, False, "PLANNING", "PLAN_TIMEOUT", planner_reason
#         if planner_reason and "iter" in str(planner_reason).lower():
#             return False, False, "PLANNING", "MAX_ITER_EXCEEDED", planner_reason
#         return False, False, "PLANNING", "PLAN_NO_PATH", planner_reason

#     # 2. Execution-stage failure (a plan existed, but simulation failed)
#     # Check explicit SimLog flags first if your HeadlessRunner sets them
#     if getattr(sim_log, "collision", False) or (min_clearance is not None and min_clearance <= 0.0):
#         return True, False, "EXECUTION", "COLLISION", planner_reason

#     traj = sim_log.agent_trajectory
#     if traj is not None and len(traj) > 0:
#         last_pt = np.asarray(traj[-1][:2], dtype=np.float64)
#         (x_min, x_max), (y_min, y_max) = world.Bounds
#         if not (x_min <= last_pt[0] <= x_max and y_min <= last_pt[1] <= y_max):
#             return True, False, "EXECUTION", "OUT_OF_BOUNDS", planner_reason

#     sim_time = getattr(sim_log, "sim_time", getattr(sim_log, "time", None))
#     if getattr(sim_log, "timeout", False) or (sim_time is not None and sim_time >= max_time - 1e-6):
#         return True, False, "EXECUTION", "SIM_TIMEOUT", planner_reason

#     # Fallback if SimLog stores a termination reason string
#     sim_reason = getattr(sim_log, "reason", getattr(sim_log, "termination_reason", None))
#     if sim_reason:
#         return True, False, "EXECUTION", str(sim_reason).upper(), planner_reason

#     return True, False, "EXECUTION", "EXEC_UNKNOWN", planner_reason


# def evaluate_trajectory_risk(
#     trajectory: Any,
#     risk_evaluator: RiskEvaluation,
#     exposure_threshold: float = 0.0,
# ) -> tuple[Optional[float], Optional[float], Optional[float]]:
#     """
#     Returns (avg_risk, agg_risk, total_exposure) for a single trajectory.
#     - avg_risk: mean instantaneous static risk across sampled points
#     - agg_risk: cumulative (summed) static risk across sampled points
#     - total_exposure: path distance spent where static risk > exposure_threshold
#     """
#     if trajectory is None or len(trajectory) == 0:
#         return None, None, None

#     pts = np.asarray([p[:2] for p in trajectory], dtype=np.float64)
#     risks = np.array(
#         [
#             risk_evaluator.evaluate_StaticRisk(
#                 point=np.asarray(pt, dtype=np.float64).reshape(2)
#             )
#             for pt in pts
#         ],
#         dtype=np.float64,
#     )

#     avg_risk = float(np.mean(risks))
#     agg_risk = float(np.sum(risks))

#     if len(pts) > 1:
#         seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
#         seg_risks = 0.5 * (risks[:-1] + risks[1:])
#         total_exposure = float(np.sum(seg_lengths[seg_risks > exposure_threshold]))
#     else:
#         total_exposure = 0.0

#     return avg_risk, agg_risk, total_exposure

# def log_comparison_summary(results: dict[str, list[TrialResult]]) -> None:
#     header = (
#         f"{'Planner':<22} | {'Success':>14} | {'MeanPlan(s)':>11} | "
#         f"{'AvgRisk':>10} | {'AggRisk':>10} | {'Exposure':>10}"
#     )
#     logging.info("-" * len(header))
#     logging.info(header)
#     logging.info("-" * len(header))

#     def _mean_valid(values: list[Optional[float]]) -> float:
#         valid = [v for v in values if v is not None]
#         return float(np.mean(valid)) if valid else float("nan")

#     for name, trials in results.items():
#         n = len(trials)
#         wins = sum(t.success for t in trials)
#         rate = (100.0 * wins / n) if n > 0 else 0.0

#         mean_plan = _mean_valid([t.plan_time_s for t in trials])
#         mean_avg_risk = _mean_valid([t.avg_risk for t in trials])
#         mean_agg_risk = _mean_valid([t.agg_risk for t in trials])
#         mean_exposure = _mean_valid([t.total_exposure for t in trials])

#         logging.info(
#             f"{name:<22} | {wins:>4}/{n:<4} ({rate:4.1f}%) | "
#             f"{mean_plan:>11.4f} | {mean_avg_risk:>10.4f} | "
#             f"{mean_agg_risk:>10.2f} | {mean_exposure:>10.2f}"
#         )

#     logging.info("-" * len(header))

# from collections import Counter

# def log_failure_breakdown(results: dict[str, list[TrialResult]]) -> None:
#     logging.info("Failure Breakdown by Planner:")
#     for name, trials in results.items():
#         fails = [t for t in trials if not t.success]
#         if not fails:
#             logging.info(f"  {name:<26}: 0 failures")
#             continue
#         counts = Counter(f"{t.failure_stage}:{t.failure_reason}" for t in fails)
#         breakdown = ", ".join(f"{k}={v}" for k, v in counts.most_common())
#         logging.info(f"  {name:<26}: {len(fails):>3} failures -> {breakdown}")

# def save_results_csv(results: dict[str, list[TrialResult]], filepath: str) -> None:
#     rows = [asdict(trial) for trials in results.values() for trial in trials]
#     if not rows:
#         return
#     with open(filepath, "w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#         writer.writeheader()
#         writer.writerows(rows)



# @dataclass
# class WorldGenConfig:
#     bounds: tuple[tuple[float, float], tuple[float, float]]
#     start: np.ndarray
#     goal: np.ndarray
#     num_obstacles: int | tuple[int, int] = (15, 40)   # fixed int or (min, max) range
#     radius_range: tuple[float, float] = (100.0, 350.0)
#     start_goal_clearance: float = 250.0               # min gap from obstacle edge to start/goal
#     min_obstacle_gap: float = 50.0                    # min gap between obstacle edges (when allow_overlap=False)
#     allow_overlap: bool = False
#     max_attempts_per_obstacle: int = 100


# def generate_mc_world(cfg: WorldGenConfig, seed: Optional[int] = None) -> World:
#     """Generates a randomized World with guaranteed start/goal clearance."""
#     rng = np.random.default_rng(seed)

#     (x_min, x_max), (y_min, y_max) = cfg.bounds
#     start = cfg.start.astype(np.float64)
#     goal = cfg.goal.astype(np.float64)

#     if isinstance(cfg.num_obstacles, tuple):
#         target_count = int(rng.integers(cfg.num_obstacles[0], cfg.num_obstacles[1] + 1))
#     else:
#         target_count = cfg.num_obstacles

#     obstacles: list[Obstacle] = []
#     placed: list[tuple[np.ndarray, float]] = []  # local cache avoids assuming CircularObstacle attribute names

#     for _ in range(target_count):
#         for _ in range(cfg.max_attempts_per_obstacle):
#             r = float(rng.uniform(cfg.radius_range[0], cfg.radius_range[1]))

#             # Keep full obstacle inside world bounds
#             cx = float(rng.uniform(x_min + r, x_max - r))
#             cy = float(rng.uniform(y_min + r, y_max - r))
#             center = np.array([cx, cy], dtype=np.float64)

#             # Enforce clearance around start and goal
#             if np.linalg.norm(center - start) < (r + cfg.start_goal_clearance):
#                 continue
#             if np.linalg.norm(center - goal) < (r + cfg.start_goal_clearance):
#                 continue

#             # Enforce non-overlapping obstacles if requested
#             if not cfg.allow_overlap:
#                 overlaps = any(
#                     np.linalg.norm(center - prev_c) < (r + prev_r + cfg.min_obstacle_gap)
#                     for prev_c, prev_r in placed
#                 )
#                 if overlaps:
#                     continue

#             obstacles.append(CircularObstacle(c=center, r=r))
#             placed.append((center, r))
#             break

#     return World(
#         Bounds=cfg.bounds,
#         Start=start.copy(),
#         Goal=goal.copy(),
#         Obstacles=obstacles,
#     )




# def _json_default(obj: Any) -> Any:
#     """Makes NumPy arrays, scalars, and Path objects JSON-serializable."""
#     if isinstance(obj, np.ndarray):
#         return obj.tolist()
#     if isinstance(obj, np.generic):
#         return obj.item()
#     if isinstance(obj, Path):
#         return str(obj)
#     return str(obj)


# def save_benchmark_run(
#     results: dict[str, list[TrialResult]],
#     world_cfg: WorldGenConfig,
#     planners: list[PlannerSpec],
#     case_name: str,
#     num_iterations: int,
#     base_seed: int,
#     extra_meta: Optional[dict[str, Any]] = None,
#     output_root: Optional[Path] = None,
# ) -> Path:
#     root = output_root or (Path(__file__).resolve().parent / "results")
#     timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#     safe_case = "".join(c if c.isalnum() or c in "-_" else "_" for c in case_name)

#     run_dir = root / f"{timestamp}_{safe_case}_n{num_iterations}_seed{base_seed}"
#     run_dir.mkdir(parents=True, exist_ok=True)

#     # 1. Save per-trial data to CSV
#     rows = [asdict(trial) for trials in results.values() for trial in trials]
#     csv_path = run_dir / "trials.csv"
#     if rows:
#         with csv_path.open("w", newline="", encoding="utf-8") as f:
#             writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#             writer.writeheader()
#             writer.writerows(rows)

#     # 2. Save run configuration for reproducibility
#     metadata = {
#         "timestamp": timestamp,
#         "case_name": case_name,
#         "num_iterations": num_iterations,
#         "base_seed": base_seed,
#         "world_cfg": asdict(world_cfg),
#         "planners": [
#             {
#                 "name": p.name,
#                 "class": p.planner_cls.__name__,
#                 "kwargs": p.kwargs,
#             }
#             for p in planners
#         ],
#         "extra": extra_meta or {},
#     }
#     config_path = run_dir / "config.json"
#     with config_path.open("w", encoding="utf-8") as f:
#         json.dump(metadata, f, indent=2, default=_json_default)

#     logging.info(f"Saved benchmark outputs to: {run_dir}")
#     return run_dir


# def run_planner_benchmark(
#     world_cfg: WorldGenConfig,
#     planners: list[PlannerSpec],
#     num_iterations: int = 10,
#     base_seed: int = 42,
#     agent_speed: float = 40.0,
#     max_time: float = 300.0,
#     case_name: str = "BENCHMARK",
#     risk_resolution: float = 1.0,
#     static_dclear: float = 10.0,
#     exposure_threshold: float = 0.0,
#     log_per_run: bool = False,
# ) -> dict[str, list[TrialResult]]:
#     start_time = time.monotonic_ns()
#     log_simulation_start(case_name)

#     results: dict[str, list[TrialResult]] = {p.name: [] for p in planners}
#     total_runs = num_iterations * len(planners)

#     print("\n")
#     progressbar = SimulationProgressBar(
#         total_steps=total_runs,
#         description="Planner Benchmark:",
#     )

#     step = 0
#     for i in range(num_iterations):
#         trial_seed = base_seed + i
#         base_world = generate_mc_world(world_cfg, seed=trial_seed)

#         # Build once per world (all planners share identical static obstacles)
#         risk_evaluator = RiskEvaluation(
#             world=base_world,
#             resolution=risk_resolution,
#             static_dclear=static_dclear,
#         )

#         for spec in planners:
#             world = copy.deepcopy(base_world)

#             agent = HolonomicAgent(
#                 position=world.Start.copy(),
#                 velocity=np.array([0.0, 0.0], dtype=np.float64),
#                 current_trgt=world.Goal.copy(),
#                 world=world,
#                 speed=agent_speed,
#             )
#             agent.planner = spec.build(world)
#             agent.plan = None

#             sim_log = run_sim(world=world, agent=agent, max_time=max_time)

#             plan_time_s = None
#             if sim_log.plannerLog is not None and "Plan_Time" in sim_log.plannerLog:
#                 plan_time_s = sim_log.plannerLog["Plan_Time"] / 1e9

#             avg_risk = agg_risk = total_exposure = None
#             if sim_log.success:
#                 avg_risk, agg_risk, total_exposure = evaluate_trajectory_risk(
#                     trajectory=sim_log.agent_trajectory,
#                     risk_evaluator=risk_evaluator,
#                     exposure_threshold=exposure_threshold,
#                 )

#             straight_line_dist = float(np.linalg.norm(world.Goal - world.Start))
#             obstacle_density = compute_obstacle_density(world)

#             planner_log = sim_log.plannerLog or {}
#             plan_time_s = (
#                 planner_log["Plan_Time"] / 1e9
#                 if isinstance(planner_log, dict) and "Plan_Time" in planner_log
#                 else None
#             )
#             planner_iters = (
#                 planner_log.get("iterations")
#                 or (planner_log.get("info", {}).get("iterations") if isinstance(planner_log.get("info"), dict) else None)
#                 if isinstance(planner_log, dict)
#                 else None
#             )

#             planned_geom = compute_path_geometry(agent.plan)
#             traj = sim_log.agent_trajectory
#             exec_geom = compute_path_geometry(traj)
#             min_clearance = compute_min_clearance(traj, world)

#             final_dist_to_goal = (
#                 float(np.linalg.norm(np.asarray(traj[-1][:2], dtype=np.float64) - world.Goal))
#                 if traj is not None and len(traj) > 0
#                 else None
#             )

#             mission_time_s = getattr(sim_log, "sim_time", getattr(sim_log, "time", None))
#             if mission_time_s is None and traj is not None and len(traj) > 0 and len(traj[0]) >= 3:
#                 # If trajectory stores [x, y, t]
#                 mission_time_s = float(traj[-1][2] - traj[0][2])

#             plan_ok, exec_ok, fail_stage, fail_reason, planner_reason = classify_trial_outcome(
#                 sim_log=sim_log,
#                 agent=agent,
#                 world=world,
#                 max_time=max_time,
#                 min_clearance=min_clearance,
#             )

#             # Only compute risk stats on successful runs so partial/crashed paths do not bias averages
#             risk_stats = (
#                 evaluate_trajectory_risk_full(
#                     trajectory=traj,
#                     risk_evaluator=risk_evaluator,
#                     exposure_threshold=exposure_threshold,
#                 )
#                 if sim_log.success
#                 else {
#                     "avg_risk": None, "max_risk": None, "p95_risk": None,
#                     "agg_risk": None, "total_exposure": None,
#                     "risk_integral": None, "exposed_pct": None,
#                 }
#             )

#             exec_len = exec_geom["length"]
#             stretch_ratio = (
#                 (exec_len / straight_line_dist)
#                 if (sim_log.success and exec_len is not None and straight_line_dist > 0)
#                 else None
#             )

#             trial = TrialResult(
#                 trial_idx=i,
#                 seed=trial_seed,
#                 planner_name=spec.name,
#                 num_obstacles=len(world.Obstacles or []),
#                 obstacle_density=obstacle_density,
#                 straight_line_dist=straight_line_dist,
#                 success=bool(sim_log.success),
#                 plan_success=plan_ok,
#                 exec_success=exec_ok,
#                 failure_stage=fail_stage,
#                 failure_reason=fail_reason,
#                 planner_info_reason=planner_reason,
#                 final_dist_to_goal=final_dist_to_goal,
#                 plan_time_s=plan_time_s,
#                 planner_iterations=planner_iters,
#                 num_waypoints=len(agent.plan) if agent.plan is not None else 0,
#                 planned_path_len=planned_geom["length"],
#                 mission_time_s=float(mission_time_s) if mission_time_s is not None else None,
#                 sim_steps=len(traj) if traj is not None else 0,
#                 executed_path_len=exec_len,
#                 path_stretch_ratio=stretch_ratio,
#                 total_turn_angle_rad=exec_geom["total_turn_rad"],
#                 max_turn_angle_rad=exec_geom["max_turn_rad"],
#                 min_clearance=min_clearance,
#                 **risk_stats,
#             )
#             results[spec.name].append(trial)

#             if log_per_run and trial.success and trial.avg_risk is not None:
#                 logging.info(
#                     f"[Trial {i:03d} | Seed {trial_seed} | {spec.name}] "
#                     f"AvgRisk={trial.avg_risk:.4f} | "
#                     f"AggRisk={trial.agg_risk:.2f} | "
#                     f"Exposure={trial.total_exposure:.2f}"
#                 )

#             step += 1
#             progressbar(time_s=step)

#     progressbar.close()
#     print("\n")
#     log_simulation_end(start_time, total_runs)

#     log_comparison_summary(results)

#     log_failure_breakdown(results)


#     save_benchmark_run(
#         results=results,
#         world_cfg=world_cfg,
#         planners=planners,
#         case_name=case_name,
#         num_iterations=num_iterations,
#         base_seed=base_seed,
#         extra_meta={
#             "agent_speed": agent_speed,
#             "max_time": max_time,
#             "risk_resolution": risk_resolution,
#             "static_dclear": static_dclear,
#             "exposure_threshold": exposure_threshold,
#         },
#     )

#     return results


# def Monte_Carlo_Case2(
#     world_cfg: WorldGenConfig,
#     num_iterations: int = 10,
#     base_seed: int = 42,
#     agent_speed: float = 40.0,
#     grid_resolution: float = 10.0,
# ):
#     start_time = time.monotonic_ns()
#     log_simulation_start("CASE 01")

#     print("\n")
#     progressbar = SimulationProgressBar(total_steps=num_iterations, description='Monte Carlo Trial:')

#     completed = 0
#     plan_times = 0
#     plan_count = 0
#     failed_seeds: list[int] = []

#     for i in range(num_iterations):
#         trial_seed = base_seed + i
#         world = generate_mc_world(world_cfg, seed=trial_seed)

#         agent = HolonomicAgent(
#             position=world.Start.copy(),
#             velocity=np.array([0.0, 0.0], dtype=np.float64),
#             current_trgt=world.Goal.copy(),
#             world=world,
#             speed=agent_speed,
#         )

#         agent.planner = RRT_Planner(world=world, step_size = 10.0, max_iter=10000)
#         #agent.planner = AStarGridPlanner(world=world, resolution=grid_resolution)
#         #agent.planner_timeout = False
#         agent.plan = None

#         sim_log = run_sim(world=world, agent=agent, max_time=300.0)

#         if sim_log.plannerLog is not None:
#             plan_times += sim_log.plannerLog["Plan_Time"]
#             plan_count += 1

#         if sim_log.success:
#             completed += 1
#         else:
#             failed_seeds.append(trial_seed)

#         progressbar(time_s=i)

#     progressbar.close()
#     print("\n")
#     log_simulation_end(start_time, num_iterations)

#     avg_plan_s = (plan_times / plan_count / 1e9) if plan_count > 0 else 0.0
#     logging.info(f"Successful Missions: {completed}/{num_iterations} ({100.0 * completed / num_iterations:.1f}%)")
#     logging.info(f"Average Plan Time: {avg_plan_s:.4f} seconds")
#     if failed_seeds:
#         logging.info(f"First 10 Failed Seeds: {failed_seeds[:10]}")


# # if __name__ == "__main__":
# #     x_size = 6076
# #     y_size = 6076

# #     world_cfg = WorldGenConfig(
# #         bounds=((0, x_size), (0, y_size)),
# #         start=np.array([10, 10], dtype=np.float64),
# #         goal=np.array([6000, 6000], dtype=np.float64),
# #         num_obstacles=(20, 50),
# #         radius_range=(100.0, 300.0),
# #         start_goal_clearance=250.0,
# #         min_obstacle_gap=50.0,
# #         allow_overlap=False,
# #     )

# #     Monte_Carlo_Case2(world_cfg=world_cfg, num_iterations=5, base_seed=42)

# if __name__ == "__main__":
#     x_size = 6076
#     y_size = 6076

#     world_cfg = WorldGenConfig(
#         bounds=((0, x_size), (0, y_size)),
#         start=np.array([10, 10], dtype=np.float64),
#         goal=np.array([6000, 6000], dtype=np.float64),
#         num_obstacles=(20, 50),
#         radius_range=(100.0, 300.0),
#         start_goal_clearance=250.0,
#         min_obstacle_gap=50.0,
#         allow_overlap=False,
#     )

#     planners = [
#         #PlannerSpec("AStar (res=10)", AStarGridPlanner, {"resolution": 10.0}),
#         #PlannerSpec("AStar (res=25)", AStarGridPlanner, {"resolution": 25.0}),
#         #PlannerSpec("RRT (step=10)", RRT_Planner, {"step_size": 10.0, "max_iter": 10000}),
#         #PlannerSpec("RRT (step=50)", RRT_Planner, {"step_size": 50.0, "max_iter": 10000}),
#         PlannerSpec("RRT* (Step=10)", RRTStar_Planner, {"step_size": 10.0, "max_iter": 10000, "search_radius": 50.0}),
#         PlannerSpec("RRT* (Step=50)", RRTStar_Planner, {"step_size": 50.0, "max_iter": 10000, "search_radius": 100.0}),
#         PlannerSpec("Risk Aware RRT* (Step=50, w_risk=1.0)", RiskAwareRRTStar_Planner, {"step_size": 50.0, "max_iter": 10000, "search_radius": 100.0, "vehicle_speed": 40.0}),
#         PlannerSpec("Risk Aware RRT* (Step=50, w_risk=2.0)", RiskAwareRRTStar_Planner, {"step_size": 50.0, "max_iter": 10000, "search_radius": 100.0, "w_risk": 2.0, "vehicle_speed": 40.0}),

#     ]

#     results = run_planner_benchmark(
#         world_cfg=world_cfg,
#         planners=planners,
#         num_iterations=10,
#         base_seed=42,
#     )




import pandas as pd; df=pd.read_csv(r'Scitech_Things\Simplify\results\2026-12-02_17-32-19_DYNAMIC_CAMPAIGN3_CLUTTER_MULTI_n10_seed5000\trials.csv'); print('--- Non-safe Dynamic Trials ---'); print(df[(df['planner']!='Static-Only RRT*')&(~df['safe_success'])][['k_intruders','trial_idx','map_seed','planner','init_plan_ok','collision_type','sim_time_s','exec_path_len_ft','min_cpa_ft','replan_total','fb_no_path']]); print('\n--- Mean Stretch Ratio by K & Planner (CollFree) ---'); print(df[df['collision_free_goal']].groupby(['k_intruders','planner'])['stretch_ratio'].agg(['count','mean','max']))