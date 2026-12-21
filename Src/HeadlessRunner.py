from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from Agent import HolonomicAgent
from SimpleWorld import World


# ---------------------------------------------------------------------------
# Dynamic Traffic & Replanning Configuration Structures
# ---------------------------------------------------------------------------

@dataclass
class GroundTruthIntruder:
    """
    Ground-truth non-cooperative traffic intruder propagated at simulation step dt.
    `accel_schedule` holds tuples of (t_start_s, t_end_s, ax_ft_s2, ay_ft_s2)
    for Tier 2/3 unmodeled intent deviations (invisible to the planner).
    """
    id: str
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 5.0
    accel_schedule: List[Tuple[float, float, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position[:2], dtype=np.float64).copy()
        self.velocity = np.asarray(self.velocity[:2], dtype=np.float64).copy()

    def current_accel(self, t: float) -> np.ndarray:
        ax, ay = 0.0, 0.0
        for t_on, t_off, a_x, a_y in self.accel_schedule:
            if t_on <= t < t_off:
                ax += a_x
                ay += a_y
        return np.array([ax, ay], dtype=np.float64)

    def step(self, t: float, dt: float) -> None:
        acc = self.current_accel(t)
        self.position = self.position + self.velocity * dt + 0.5 * acc * (dt * dt)
        self.velocity = self.velocity + acc * dt


@dataclass
class TrafficBeliefSnapshot:
    """
    Noisy ADS-B state estimate passed to the planner at each surveillance tick.
    Compatible with DWNA covariance propagation anchored at `t0`.
    """
    id: str
    position: np.ndarray
    velocity: np.ndarray
    t0: float
    radius: float = 5.0
    sigma_p: float = 10.7
    sigma_v: float = 3.28
    sigma_a: float = 7.5


@dataclass
class ReplanEvent:
    trigger_time_s: float
    commit_time_s: float
    trigger_type: str                 # "HARD_BREACH" or "SOFT_RISK"
    remaining_risk_norm: float
    compute_time_s: float
    budget_s: float
    deadline_met: bool
    plan_success: bool
    accepted: bool
    fallback_used: bool
    reason: str = ""


@dataclass
class DynamicSimConfig:
    """Controls ground-truth traffic, ADS-B belief updates, and closed-loop replanning."""
    intruders: List[GroundTruthIntruder] = field(default_factory=list)

    # Surveillance (ADS-B) model
    adsb_rate_hz: float = 2.0
    obs_pos_std_ft: float = 0.0          # 0.0 for Tier 0; 10.7 for Tiers 1-3
    obs_vel_std_ft_s: float = 0.0        # 0.0 for Tier 0; 3.28 for Tiers 1-3
    sensor_seed: int = 0                 # Paired CRN seed across planners

    # Fixed physical belief parameters passed to planner (never tuned to ground truth)
    belief_sigma_p: float = 10.7
    belief_sigma_v: float = 3.28
    belief_sigma_a: float = 7.5

    # Closed-loop replanning monitor & compute budget
    enable_replanning: bool = True
    replan_budget_s: float = 0.50        # T_max wall-clock budget per replan [s]
    commit_buffer_s: float = 0.50        # t_buf >= T_max [s]
    deadline_slack_s: float = 0.02       # Loop-exit tolerance above T_max [s]
    enforce_strict_deadline: bool = True
    monitor_horizon_s: float = 15.0      # Lookahead window for trigger evaluation [s]
    monitor_ds_ft: float = 20.0          # Spatial sample spacing along remaining_plan [ft]
    tau_replan: float = 0.15             # Time-normalized remaining-risk threshold
    replan_cooldown_s: float = 1.0       # Minimum interval between soft-risk replans [s]
    hysteresis_margin: float = 0.05      # Require >=5% risk reduction for soft-risk swap

    # Safety evaluation thresholds (evaluated against ground truth)
    min_sep_ft: float = 50.0             # Well-clear / loss-of-separation threshold d_min
    terminate_on_sep_violation: bool = False  # True = abort on LoS; False = abort on hull collision only

    # Optional adapter hooks for your specific Risk_Eval.py / planner classes
    belief_builder: Optional[Callable[[GroundTruthIntruder, np.ndarray, np.ndarray, float], Any]] = None
    # Signature: (pts_Nx2, times_N, beliefs) -> (hard_breach: bool, time_norm_risk: float)
    risk_monitor_fn: Optional[Callable[[np.ndarray, np.ndarray, List[Any]], Tuple[bool, float]]] = None


@dataclass
class SimLog:
    success: bool
    details: str
    time: int                            # Wall-clock runtime [ns] (kept for legacy callers)
    agent_trajectory: List[np.ndarray] = field(default_factory=list)
    plannerLog: Optional[dict] = None
    # Extended fields (safe defaults for static compatibility)
    sim_time: float = 0.0                # Physical simulated flight duration [s]
    timestamps: List[float] = field(default_factory=list)
    timeout: bool = False
    collision_type: Optional[str] = None # None, "STATIC", "TRAFFIC_COLLISION", "TRAFFIC_LOS"
    traffic_trajectories: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    replan_events: List[ReplanEvent] = field(default_factory=list)
    min_traffic_sep_ft: Optional[float] = None
    sep_violation: bool = False
    sep_violation_time_s: float = 0.0

    # Phase 2 fixed-wing / trackability telemetry (empty for HolonomicAgent)
    cte_history_ft: List[float] = field(default_factory=list)
    omega_history_rad_s: List[float] = field(default_factory=list)
    heading_history_rad: List[float] = field(default_factory=list)
    omega_max_rad_s: Optional[float] = None


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _get_plan_result(agent: HolonomicAgent) -> Any:
    res = getattr(agent, "PlanResult", None)
    if res is None:
        res = getattr(agent, "Plan_Result", None)
    return res


def _call_planner(
    planner: Any,
    start: np.ndarray,
    t_start: float = 0.0,
    max_time: Optional[float] = None,
    start_heading: Optional[float] = None,
) -> Any:
    """Calls planner.plan() cleanly whether or not it accepts `t_start`, `start_heading`, or `max_time`."""
    sig = inspect.signature(planner.plan)
    kwargs: Dict[str, Any] = {"start": start.copy()}
    if "t_start" in sig.parameters:
        kwargs["t_start"] = float(t_start)
    if start_heading is not None and "start_heading" in sig.parameters:
        kwargs["start_heading"] = float(start_heading)

    had_max_time = hasattr(planner, "max_time")
    prev_max_time = getattr(planner, "max_time", None) if had_max_time else None
    if max_time is not None and had_max_time:
        planner.max_time = float(max_time)

    try:
        return planner.plan(**kwargs)
    finally:
        if max_time is not None and had_max_time:
            planner.max_time = prev_max_time


def _build_belief_snapshots(
    intruders: List[GroundTruthIntruder],
    t_now: float,
    cfg: DynamicSimConfig,
    rng: np.random.Generator,
) -> List[Any]:
    beliefs: List[Any] = []
    for intr in intruders:
        pos_meas = intr.position.copy()
        vel_meas = intr.velocity.copy()
        if cfg.obs_pos_std_ft > 0.0:
            pos_meas = pos_meas + rng.normal(0.0, cfg.obs_pos_std_ft, size=2)
        if cfg.obs_vel_std_ft_s > 0.0:
            vel_meas = vel_meas + rng.normal(0.0, cfg.obs_vel_std_ft_s, size=2)

        if cfg.belief_builder is not None:
            beliefs.append(cfg.belief_builder(intr, pos_meas, vel_meas, t_now))
        else:
            beliefs.append(
                TrafficBeliefSnapshot(
                    id=intr.id,
                    position=pos_meas,
                    velocity=vel_meas,
                    t0=t_now,
                    radius=intr.radius,
                    sigma_p=cfg.belief_sigma_p,
                    sigma_v=cfg.belief_sigma_v,
                    sigma_a=cfg.belief_sigma_a,
                )
            )
    return beliefs


def _sample_path_for_monitor(
    start_pos: np.ndarray,
    waypoints: List[np.ndarray],
    t_start: float,
    speed: float,
    ds: float,
    horizon_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Discretizes the remaining path into (pts, times) over [t_start, t_start + horizon_s]."""
    if not waypoints or speed <= 1e-9:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)

    poly = [np.asarray(start_pos[:2], dtype=np.float64)]
    for wp in waypoints:
        pt = np.asarray(wp[:2], dtype=np.float64)
        if np.linalg.norm(pt - poly[-1]) > 1e-6:
            poly.append(pt)

    if len(poly) < 2:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)

    max_dist = speed * horizon_s
    pts_out = [poly[0]]
    times_out = [t_start]
    dist_accum = 0.0

    for i in range(len(poly) - 1):
        p0, p1 = poly[i], poly[i + 1]
        seg_vec = p1 - p0
        seg_len = float(np.linalg.norm(seg_vec))
        if seg_len <= 1e-9:
            continue

        remaining_budget = max_dist - dist_accum
        if remaining_budget <= 0.0:
            break

        eff_len = min(seg_len, remaining_budget)
        n_steps = max(1, int(np.ceil(eff_len / max(ds, 1e-3))))
        for s_idx in range(1, n_steps + 1):
            frac = (s_idx / n_steps) * (eff_len / seg_len)
            pt = p0 + frac * seg_vec
            d_now = dist_accum + frac * seg_len
            pts_out.append(pt)
            times_out.append(t_start + d_now / speed)

        dist_accum += eff_len
        if dist_accum >= max_dist:
            break

    return np.asarray(pts_out, dtype=np.float64), np.asarray(times_out, dtype=np.float64)


def _extract_commit_prefix(
    current_pos: np.ndarray,
    remaining_plan: List[np.ndarray],
    speed: float,
    t_buf: float,
) -> Tuple[List[np.ndarray], np.ndarray, bool]:
    """
    Walks distance `speed * t_buf` along the active path to produce:
      (prefix_waypoints_ending_at_p_commit, p_commit, reaches_goal_within_buf).
    """
    target_dist = max(0.0, speed * t_buf)
    poly = [np.asarray(current_pos[:2], dtype=np.float64).copy()]
    for wp in remaining_plan:
        pt = np.asarray(wp[:2], dtype=np.float64).copy()
        if np.linalg.norm(pt - poly[-1]) > 1e-6:
            poly.append(pt)

    if len(poly) < 2 or target_dist <= 1e-9:
        return poly[:1], poly[0].copy(), (len(poly) < 2)

    prefix = [poly[0]]
    dist_accum = 0.0
    for i in range(len(poly) - 1):
        p0, p1 = poly[i], poly[i + 1]
        seg_len = float(np.linalg.norm(p1 - p0))
        if dist_accum + seg_len >= target_dist:
            alpha = (target_dist - dist_accum) / max(seg_len, 1e-9)
            p_commit = p0 + alpha * (p1 - p0)
            prefix.append(p_commit)
            return prefix, p_commit, False
        prefix.append(p1)
        dist_accum += seg_len

    # Path terminates before t_buf expires (already approaching goal)
    return prefix, poly[-1].copy(), True

def _get_commit_handoff(
    agent: Any,
    rem_plan: List[np.ndarray],
    t_buf: float,
    dt: float,
    goal: np.ndarray,
    goal_tol: float,
) -> Tuple[List[np.ndarray], np.ndarray, Optional[float], bool]:
    """
    Returns (prefix_waypoints, p_commit, psi_commit_or_None, reaches_goal_within_buf).
    Uses kinematic rollout for DubinsAgent; straight-line arc walk for HolonomicAgent.
    """
    if hasattr(agent, "predict_commit_state"):
        p_commit, psi_commit, prefix_arr = agent.predict_commit_state(t_buf, dt)
        prefix = [np.asarray(pt[:2], dtype=np.float64) for pt in prefix_arr]
        at_goal = float(np.linalg.norm(p_commit[:2] - goal[:2])) <= goal_tol
        return prefix, p_commit, float(psi_commit), at_goal

    prefix, p_commit, at_goal = _extract_commit_prefix(
        agent.position, rem_plan, agent.speed, t_buf
    )
    return prefix, p_commit, None, at_goal

def _default_deterministic_monitor(
    pts: np.ndarray,
    times: np.ndarray,
    beliefs: List[Any],
    min_sep_ft: float,
) -> Tuple[bool, float]:
    """Constant-velocity deterministic monitor (primary baseline control)."""
    if len(pts) == 0 or not beliefs:
        return False, 0.0

    for b in beliefs:
        pos0 = np.asarray(b.position[:2], dtype=np.float64)
        vel0 = np.asarray(b.velocity[:2], dtype=np.float64)
        t0 = float(getattr(b, "t0", times[0]))
        dt_vec = np.maximum(times - t0, 0.0)[:, None]
        pred_pos = pos0[None, :] + vel0[None, :] * dt_vec
        dists = np.linalg.norm(pts - pred_pos, axis=1)
        if np.any(dists < min_sep_ft):
            return True, 1.0
    return False, 0.0


# ---------------------------------------------------------------------------
# Main Headless Simulation Loop
# ---------------------------------------------------------------------------

def run_sim(
    world: World,
    agent: Any,
    dt: float = 0.05,
    max_time: float = 60.0,
    goal_tol: float = 10.0,
    dynamic_cfg: Optional[DynamicSimConfig] = None,
) -> SimLog:
    """
    Executes a headless closed-loop simulation.
    When `dynamic_cfg` is None, runs in static open-loop mode (fully backwards-compatible).
    """
    n_steps = int(round(max_time / dt))
    logging.debug(f"Simulation Points: {n_steps}")

    # 1. Dynamic Traffic & ADS-B Setup (at t = 0)
    intruders: List[GroundTruthIntruder] = []
    sensor_rng: Optional[np.random.Generator] = None
    adsb_step_interval = 1
    traffic_trajectories: Dict[str, List[np.ndarray]] = {}
    replan_events: List[ReplanEvent] = []

    if dynamic_cfg is not None and dynamic_cfg.intruders:
        intruders = [
            GroundTruthIntruder(
                id=intr.id,
                position=intr.position.copy(),
                velocity=intr.velocity.copy(),
                radius=intr.radius,
                accel_schedule=list(intr.accel_schedule),
            )
            for intr in dynamic_cfg.intruders
        ]
        sensor_rng = np.random.default_rng(dynamic_cfg.sensor_seed)
        adsb_step_interval = max(1, int(round((1.0 / dynamic_cfg.adsb_rate_hz) / dt)))
        traffic_trajectories = {intr.id: [] for intr in intruders}

        # Populate initial t = 0 ADS-B belief snapshot onto world before initial planning
        world.Traffic = _build_belief_snapshots(intruders, 0.0, dynamic_cfg, sensor_rng)

    # 2. Initial Global Path Plan (at t = 0)
    plan_t0 = time.perf_counter_ns()
    try:
        agent.run_planner(dt=dt)
    except TypeError:
        agent.run_planner()
    plan_t1 = time.perf_counter_ns()

    plan_res = _get_plan_result(agent)
    planner_log = {
        "Success": bool(plan_res.success) if plan_res is not None else False,
        "Info": plan_res.info if plan_res is not None else {"reason": "No PlanResult"},
        "Plan": plan_res.plan if plan_res is not None else [],
        "Plan_Time": (plan_t1 - plan_t0),
    }

    if not planner_log["Success"]:
        return SimLog(
            success=False,
            details=f"Planning Failed at t=0: {planner_log['Info']}",
            time=0,
            agent_trajectory=[agent.state.copy()],
            plannerLog=planner_log,
            sim_time=0.0,
            timestamps=[0.0],
            traffic_trajectories={intr.id: [intr.position.copy()] for intr in intruders},
        )

    # 3. Time-Stepped Closed-Loop Execution
    trajectory: List[np.ndarray] = []
    timestamps: List[float] = []
    wall_t0 = time.monotonic_ns()

    min_traffic_sep_ft: Optional[float] = None
    sep_violation = False
    sep_violation_time_s = 0.0

    last_soft_replan_t = -1e9
    busy_until_t = -1e9
    replan_seq = 0
    base_planner_seed = getattr(agent.planner, "seed", 0) or 0

    has_fw_telemetry = hasattr(agent, "last_cte_ft") and hasattr(agent, "omega")
    cte_history: List[float] = []
    omega_history: List[float] = []
    heading_history: List[float] = []
    omega_max_rad_s: Optional[float] = (
        float(agent.omega_max) if hasattr(agent, "omega_max") else None
    )

    for k in range(n_steps + 1):
        sim_t = k * dt
        trajectory.append(agent.state.copy())
        timestamps.append(sim_t)
        for intr in intruders:
            traffic_trajectories[intr.id].append(intr.position.copy())
        if has_fw_telemetry:
            cte_history.append(float(agent.last_cte_ft))
            omega_history.append(float(agent.omega))
            heading_history.append(float(agent.heading))

        # A. Static Obstacle Collision Check (Ground Truth)
        if not world.is_collision_free(point=agent.position):
            msg = f"Simulation Incomplete: Static Obstacle Collision at {sim_t:.2f} sec"
            logging.debug(msg)
            return SimLog(
                success=False,
                details=msg,
                time=(time.monotonic_ns() - wall_t0),
                agent_trajectory=trajectory,
                plannerLog=planner_log,
                sim_time=sim_t,
                timestamps=timestamps,
                collision_type="STATIC",
                traffic_trajectories=traffic_trajectories,
                replan_events=replan_events,
                min_traffic_sep_ft=min_traffic_sep_ft,
                sep_violation=sep_violation,
                sep_violation_time_s=sep_violation_time_s,
                cte_history_ft=cte_history,
                omega_history_rad_s=omega_history,
                heading_history_rad=heading_history,
                omega_max_rad_s=omega_max_rad_s,
            )

        # B. Dynamic Traffic Separation & Physical Collision Check (Ground Truth)
        if intruders and dynamic_cfg is not None:
            for intr in intruders:
                dist = float(np.linalg.norm(agent.position[:2] - intr.position[:2]))
                if min_traffic_sep_ft is None or dist < min_traffic_sep_ft:
                    min_traffic_sep_ft = dist

                if dist <= (agent.radius + intr.radius):
                    sep_violation = True
                    msg = f"Simulation Incomplete: Traffic Collision with {intr.id} at {sim_t:.2f} sec (d={dist:.2f} ft)"
                    logging.debug(msg)
                    return SimLog(
                        success=False,
                        details=msg,
                        time=(time.monotonic_ns() - wall_t0),
                        agent_trajectory=trajectory,
                        plannerLog=planner_log,
                        sim_time=sim_t,
                        timestamps=timestamps,
                        collision_type="TRAFFIC_COLLISION",
                        traffic_trajectories=traffic_trajectories,
                        replan_events=replan_events,
                        min_traffic_sep_ft=min_traffic_sep_ft,
                        sep_violation=True,
                        sep_violation_time_s=sep_violation_time_s,
                        cte_history_ft=cte_history,
                        omega_history_rad_s=omega_history,
                        heading_history_rad=heading_history,
                        omega_max_rad_s=omega_max_rad_s,
                    )

                if dist < dynamic_cfg.min_sep_ft:
                    sep_violation = True
                    sep_violation_time_s += dt
                    if dynamic_cfg.terminate_on_sep_violation:
                        msg = f"Simulation Incomplete: Separation Violation with {intr.id} at {sim_t:.2f} sec (d={dist:.2f} ft)"
                        return SimLog(
                            success=False,
                            details=msg,
                            time=(time.monotonic_ns() - wall_t0),
                            agent_trajectory=trajectory,
                            plannerLog=planner_log,
                            sim_time=sim_t,
                            timestamps=timestamps,
                            collision_type="TRAFFIC_LOS",
                            traffic_trajectories=traffic_trajectories,
                            replan_events=replan_events,
                            min_traffic_sep_ft=min_traffic_sep_ft,
                            sep_violation=True,
                            sep_violation_time_s=sep_violation_time_s,
                            cte_history_ft=cte_history,
                            omega_history_rad_s=omega_history,
                            heading_history_rad=heading_history,
                            omega_max_rad_s=omega_max_rad_s,
                        )

        # C. Goal Completion Check
        if float(np.linalg.norm(agent.position[:2] - world.Goal[:2])) <= goal_tol:
            msg = f"Simulation Complete: Goal Reached at {sim_t:.2f} sec"
            logging.debug(msg)
            return SimLog(
                success=True,
                details=msg,
                time=(time.monotonic_ns() - wall_t0),
                agent_trajectory=trajectory,
                plannerLog=planner_log,
                sim_time=sim_t,
                timestamps=timestamps,
                traffic_trajectories=traffic_trajectories,
                replan_events=replan_events,
                min_traffic_sep_ft=min_traffic_sep_ft,
                sep_violation=sep_violation,
                sep_violation_time_s=sep_violation_time_s,
                cte_history_ft=cte_history,
                omega_history_rad_s=omega_history,
                heading_history_rad=heading_history,
                omega_max_rad_s=omega_max_rad_s,
            )

        # D. 2 Hz ADS-B Belief Refresh & Algorithm 1 Replanning Monitor
        if (
            dynamic_cfg is not None
            and intruders
            and sensor_rng is not None
            and k > 0
            and (k % adsb_step_interval == 0)
        ):
            beliefs = _build_belief_snapshots(intruders, sim_t, dynamic_cfg, sensor_rng)
            world.Traffic = beliefs

            if dynamic_cfg.enable_replanning and agent.planner is not None and sim_t >= busy_until_t:
                rem_plan = getattr(agent, "remaining_plan", agent.plan or [])
                pts_mon, t_mon = _sample_path_for_monitor(
                    start_pos=agent.position,
                    waypoints=rem_plan,
                    t_start=sim_t,
                    speed=agent.speed,
                    ds=dynamic_cfg.monitor_ds_ft,
                    horizon_s=dynamic_cfg.monitor_horizon_s,
                )

                if dynamic_cfg.risk_monitor_fn is not None:
                    hard_breach, norm_risk = dynamic_cfg.risk_monitor_fn(pts_mon, t_mon, beliefs)
                else:
                    hard_breach, norm_risk = _default_deterministic_monitor(
                        pts_mon, t_mon, beliefs, dynamic_cfg.min_sep_ft
                    )

                soft_trigger = (
                    (not hard_breach)
                    and (norm_risk > dynamic_cfg.tau_replan)
                    and ((sim_t - last_soft_replan_t) >= dynamic_cfg.replan_cooldown_s)
                )

                if hard_breach or soft_trigger:
                    trigger_type = "HARD_BREACH" if hard_breach else "SOFT_RISK"
                    t_buf = max(dynamic_cfg.commit_buffer_s, dynamic_cfg.replan_budget_s)
                    prefix, p_commit, psi_commit, at_goal = _get_commit_handoff(
                        agent, rem_plan, t_buf, dt, world.Goal, goal_tol
                    )

                    if not at_goal:
                        t_commit = sim_t + t_buf
                        replan_seq += 1
                        if hasattr(agent.planner, "seed") and agent.planner.seed is not None:
                            agent.planner.seed = base_planner_seed + replan_seq * 1009

                        rp_t0 = time.perf_counter()
                        rp_res = _call_planner(
                            agent.planner,
                            start=p_commit,
                            t_start=t_commit,
                            max_time=dynamic_cfg.replan_budget_s,
                            start_heading=psi_commit,
                        )
                        tc = time.perf_counter() - rp_t0

                        deadline_met = tc <= (dynamic_cfg.replan_budget_s + dynamic_cfg.deadline_slack_s)
                        plan_ok = bool(rp_res is not None and rp_res.success and rp_res.plan)
                        accepted = False
                        reason = ""

                        if not plan_ok:
                            reason = "NO_FEASIBLE_PATH"
                        elif dynamic_cfg.enforce_strict_deadline and not deadline_met:
                            reason = "DEADLINE_EXCEEDED"
                        else:
                            spliced = prefix + [np.asarray(pt[:2], dtype=np.float64) for pt in rp_res.plan[1:]]
                            if hard_breach:
                                accepted = True
                            else:
                                # Hysteresis check on soft-risk replans to prevent chattering
                                cand_pts, cand_t = _sample_path_for_monitor(
                                    start_pos=agent.position,
                                    waypoints=spliced,
                                    t_start=sim_t,
                                    speed=agent.speed,
                                    ds=dynamic_cfg.monitor_ds_ft,
                                    horizon_s=dynamic_cfg.monitor_horizon_s,
                                )
                                if dynamic_cfg.risk_monitor_fn is not None:
                                    cand_hard, cand_risk = dynamic_cfg.risk_monitor_fn(cand_pts, cand_t, beliefs)
                                else:
                                    cand_hard, cand_risk = _default_deterministic_monitor(
                                        cand_pts, cand_t, beliefs, dynamic_cfg.min_sep_ft
                                    )
                                if (not cand_hard) and cand_risk <= norm_risk * (1.0 - dynamic_cfg.hysteresis_margin):
                                    accepted = True
                                else:
                                    reason = "HYSTERESIS_REJECTED"

                            if accepted:
                                agent.set_plan(spliced, dt=dt)
                                busy_until_t = t_commit
                                if not hard_breach:
                                    last_soft_replan_t = sim_t

                        replan_events.append(
                            ReplanEvent(
                                trigger_time_s=sim_t,
                                commit_time_s=t_commit,
                                trigger_type=trigger_type,
                                remaining_risk_norm=float(norm_risk),
                                compute_time_s=float(tc),
                                budget_s=float(dynamic_cfg.replan_budget_s),
                                deadline_met=deadline_met,
                                plan_success=plan_ok,
                                accepted=accepted,
                                fallback_used=(not accepted),
                                reason=reason,
                            )
                        )

        # E. Advance Ownship and Ground-Truth Intruders by dt
        if k < n_steps:
            agent.step(dt=dt)
            for intr in intruders:
                intr.step(sim_t, dt)

    rem_dist = float(np.linalg.norm(agent.position[:2] - world.Goal[:2]))
    msg = f"Simulation Incomplete: timeout at {max_time:.2f} sec, Distance remaining: {rem_dist:.2f} ft"
    logging.debug(msg)
    return SimLog(
        success=False,
        details=msg,
        time=(time.monotonic_ns() - wall_t0),
        agent_trajectory=trajectory,
        plannerLog=planner_log,
        sim_time=max_time,
        timestamps=timestamps,
        timeout=True,
        traffic_trajectories=traffic_trajectories,
        replan_events=replan_events,
        min_traffic_sep_ft=min_traffic_sep_ft,
        sep_violation=sep_violation,
        sep_violation_time_s=sep_violation_time_s,
        cte_history_ft=cte_history,
        omega_history_rad_s=omega_history,
        heading_history_rad=heading_history,
        omega_max_rad_s=omega_max_rad_s,
    )