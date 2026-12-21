import inspect
import logging
import time, math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from SimplePlanner import PlanResult, Planner
from SimpleWorld import World

G_FPS2 = 32.174

@dataclass
class VehicleConfig:
    vehicle_type: str = "fixed_wing"          # "multirotor" | "fixed_wing"
    radius_ft: float = 1.0                    # Physical vehicle collision radius [ft]
    cruise_speed_fps: float = 40.0
    bank_limit_deg: float = 30.0              # Plant hard limit
    planner_bank_limit_deg: float = 25.0      # Planner conservative bound
    l1_lookahead_ft: float = 105.0            # ~1.2 * R_min_plant
    resample_ds_ft: float = 5.0               # Dense path discretization for L1
    roll_time_const_s: float = 0.0            # 0.0 = pure Dubins; >0 = 1st-order roll lag
    goal_tolerance_ft: float = 10.0

    def __post_init__(self) -> None:
        if self.cruise_speed_fps <= 0.0:
            raise ValueError("cruise_speed_fps must be > 0")
        if not (0.0 < self.bank_limit_deg < 85.0):
            raise ValueError("bank_limit_deg must be in (0, 85)")
        if not (0.0 < self.planner_bank_limit_deg < 85.0):
            raise ValueError("planner_bank_limit_deg must be in (0, 85)")
        if self.l1_lookahead_ft <= 0.0 or self.resample_ds_ft <= 0.0:
            raise ValueError("l1_lookahead_ft and resample_ds_ft must be > 0")

    @property
    def omega_max_plant(self) -> float:
        return G_FPS2 * math.tan(math.radians(self.bank_limit_deg)) / self.cruise_speed_fps

    @property
    def r_min_plant(self) -> float:
        return self.cruise_speed_fps / self.omega_max_plant

    @property
    def omega_max_plan(self) -> float:
        return G_FPS2 * math.tan(math.radians(self.planner_bank_limit_deg)) / self.cruise_speed_fps

    @property
    def r_min_plan(self) -> float:
        return self.cruise_speed_fps / self.omega_max_plan

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update({
            "omega_max_plant_rad_s": self.omega_max_plant,
            "r_min_plant_ft": self.r_min_plant,
            "omega_max_plan_rad_s": self.omega_max_plan,
            "r_min_plan_ft": self.r_min_plan,
        })
        return d


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _resample_polyline(waypoints: List[np.ndarray], ds: float) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray([pt[:2] for pt in waypoints], dtype=np.float64)
    if len(pts) < 2:
        return pts.copy(), np.zeros(len(pts), dtype=np.float64)

    out = [pts[0]]
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-9:
            continue
        n_sub = max(1, int(math.ceil(seg_len / ds)))
        for k in range(1, n_sub + 1):
            out.append(p0 + (k / n_sub) * (p1 - p0))

    dense = np.asarray(out, dtype=np.float64)
    diffs = np.diff(dense, axis=0)
    cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    return dense, cum_s


@dataclass
class HolonomicAgent:
    position: np.ndarray
    velocity: np.ndarray
    current_trgt: np.ndarray                 # Current active waypoint target
    world: World                             # Environment reference for planner queries
    radius: float = 1.0                      # Physical vehicle collision radius [ft]
    speed: float = 5.0                       # Nominal cruise speed [ft/s]
    planner_timeout: bool = False
    planner: Optional[Planner] = None
    plan: Optional[List[np.ndarray]] = None  # Immutable active waypoint sequence
    wp_tol: Optional[float] = None           # Optional fixed waypoint acceptance radius [ft]
    wp_idx: int = field(default=0, init=False)
    Plan_Result: Optional[PlanResult] = field(default=None, init=False)
    vehicle_cfg: Optional[VehicleConfig] = None  # Optional fixed-wing config for telemetry logging

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position[:2], dtype=np.float64).copy()
        self.velocity = np.asarray(self.velocity[:2], dtype=np.float64).copy()
        self.current_trgt = np.asarray(self.current_trgt[:2], dtype=np.float64).copy()

        if self.vehicle_cfg is not None:
            self.speed = float(self.vehicle_cfg.cruise_speed_fps)
            self.radius = float(self.vehicle_cfg.radius_ft)


    # Backward-compatible alias in case HeadlessRunner checks the old misspelled attribute
    @property
    def planner_timout(self) -> bool:
        return self.planner_timeout

    @planner_timout.setter
    def planner_timout(self, value: bool) -> None:
        self.planner_timeout = bool(value)

    @property
    def state(self) -> np.ndarray:
        return np.array(
            [self.position[0], self.position[1], self.velocity[0], self.velocity[1]],
            dtype=np.float64,
        )

    @property
    def remaining_plan(self) -> List[np.ndarray]:
        """Unvisited tail of the active plan (used by dynamic replanning monitor)."""
        if not self.plan:
            return []
        return self.plan[self.wp_idx :]

    def set_plan(self, waypoints: List[np.ndarray], dt: float = 0.0) -> None:
        """Installs an immutable copy of a new plan and aligns wp_idx past Start."""
        self.plan = [np.asarray(pt[:2], dtype=np.float64).copy() for pt in waypoints]
        self.wp_idx = 0
        if not self.plan:
            self.current_trgt = np.asarray(self.world.Goal[:2], dtype=np.float64).copy()
            return
        self.current_trgt = self.plan[0]
        self.wpt_cycle(dt=dt)

    def _capture_radius(self, dt: float) -> float:
        """
        Ensures waypoint acceptance radius exceeds one discrete step (V * dt)
        so constant-speed Euler integration can never overshoot and oscillate.
        """
        base = self.wp_tol if self.wp_tol is not None else self.radius
        return max(float(base), 1.05 * self.speed * max(0.0, float(dt)))
         
    def run_planner(self, dt: float = 0.0) -> None:
        """Runs the planner once when no active plan is loaded."""
        if self.planner is not None and self.plan is None:
            start_time = time.perf_counter_ns()
            start_pt = (
                self.world.Start.copy()
                if np.allclose(self.position, self.world.Start[:2])
                else self.position.copy()
            )

            sig = inspect.signature(self.planner.plan)
            kwargs = {"start": start_pt}
            if hasattr(self, "heading") and "start_heading" in sig.parameters:
                kwargs["start_heading"] = float(self.heading)

            self.Plan_Result = self.planner.plan(**kwargs)

            if (
                self.Plan_Result is not None
                and self.Plan_Result.success
                and self.Plan_Result.plan
            ):
                self.set_plan(self.Plan_Result.plan, dt=dt)
            else:
                self.plan = []
                self.current_trgt = np.asarray(self.world.Goal[:2], dtype=np.float64).copy()
                logging.error("Failed to plan")
                self.planner_timeout = True

            plan_time = time.perf_counter_ns() - start_time
            logging.debug(f"Planning Time: {plan_time / 1e9:.4f} seconds")

    def wpt_cycle(self, dt: float = 0.0) -> None:
        """Advances wp_idx monotonically along self.plan without mutating or wrapping."""
        if not self.plan:
            return

        tol = self._capture_radius(dt)
        last_idx = len(self.plan) - 1

        while (
            self.wp_idx < last_idx
            and float(np.linalg.norm(self.position - self.plan[self.wp_idx])) <= tol
        ):
            self.wp_idx += 1

        self.current_trgt = self.plan[self.wp_idx]

    def control_input(self, target: np.ndarray) -> np.ndarray:
        """Constant-speed unit-vector velocity command toward target."""
        direction = target - self.position
        norm = float(np.linalg.norm(direction))
        if norm > 1e-9:
            return (direction / norm) * self.speed
        return np.zeros(2, dtype=np.float64)

    def step(self, dt: float) -> None:
        """Advances the holonomic point-mass vehicle by dt without overshooting the goal."""
        if not self.planner_timeout:
            self.run_planner(dt=dt)

        self.wpt_cycle(dt=dt)

        direction = self.current_trgt - self.position
        dist = float(np.linalg.norm(direction))
        max_step = self.speed * dt
        is_final_wp = (not self.plan) or (self.wp_idx >= len(self.plan) - 1)

        if dist <= 1e-9:
            self.velocity = np.zeros(2, dtype=np.float64)
            return

        if is_final_wp and dist <= max_step:
            # Land cleanly on the final waypoint instead of oscillating around Goal
            self.velocity = direction / dt if dt > 0 else np.zeros(2, dtype=np.float64)
            self.position = self.current_trgt.copy()
            return

        self.velocity = (direction / dist) * self.speed
        self.position = self.position + self.velocity * dt



@dataclass
class DubinsAgent(HolonomicAgent):
    heading: Optional[float] = None           # Initial heading [rad]; None = auto-align to first leg
    omega: float = field(default=0.0, init=False)
    last_cte_ft: float = field(default=0.0, init=False)
    last_omega_cmd: float = field(default=0.0, init=False)
    _dense_path: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _cum_s: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _cursor_idx: int = field(default=0, init=False, repr=False)
    _heading_initialized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.vehicle_cfg is None:
            self.vehicle_cfg = VehicleConfig(
                vehicle_type="fixed_wing",
                cruise_speed_fps=self.speed,
                radius_ft=self.radius,
            )
        super().__post_init__()

        if self.heading is not None:
            self.heading = _wrap_angle(float(self.heading))
            self._heading_initialized = True
        else:
            d = self.current_trgt - self.position
            self.heading = math.atan2(d[1], d[0]) if np.linalg.norm(d) > 1e-9 else 0.0
            self._heading_initialized = False

        self.velocity = np.array(
            [self.speed * math.cos(self.heading), self.speed * math.sin(self.heading)],
            dtype=np.float64,
        )

    @property
    def omega_max(self) -> float:
        return self.vehicle_cfg.omega_max_plant

    @property
    def pose(self) -> np.ndarray:
        return np.array([self.position[0], self.position[1], self.heading], dtype=np.float64)

    @property
    def remaining_plan(self) -> List[np.ndarray]:
        if self._dense_path is None or len(self._dense_path) == 0:
            return []
        return [pt.copy() for pt in self._dense_path[self._cursor_idx :]]

    def set_plan(self, waypoints: List[np.ndarray], dt: float = 0.0) -> None:
        self.plan = [np.asarray(pt[:2], dtype=np.float64).copy() for pt in waypoints]
        self.wp_idx = 0
        if not self.plan:
            self._dense_path = None
            self._cum_s = None
            self.current_trgt = np.asarray(self.world.Goal[:2], dtype=np.float64).copy()
            return

        self._dense_path, self._cum_s = _resample_polyline(
            self.plan, self.vehicle_cfg.resample_ds_ft
        )
        self._cursor_idx = 0

        # Align initial heading once at t=0 if not explicitly fixed
        if not self._heading_initialized and len(self._dense_path) >= 2:
            d = self._dense_path[1] - self._dense_path[0]
            if np.linalg.norm(d) > 1e-9:
                self.heading = math.atan2(d[1], d[0])
                self.velocity = np.array(
                    [self.speed * math.cos(self.heading), self.speed * math.sin(self.heading)],
                    dtype=np.float64,
                )
            self._heading_initialized = True

        self._advance_cursor()
        self.current_trgt = self._dense_path[-1].copy()

    def _advance_cursor(self) -> float:
        if self._dense_path is None or len(self._dense_path) == 0:
            return 0.0

        n_pts = len(self._dense_path)
        win_pts = max(10, int(math.ceil(3.0 * self.vehicle_cfg.l1_lookahead_ft / self.vehicle_cfg.resample_ds_ft)))
        end_idx = min(n_pts, self._cursor_idx + win_pts)

        window = self._dense_path[self._cursor_idx : end_idx]
        dists = np.linalg.norm(window - self.position, axis=1)
        rel_best = int(np.argmin(dists))
        self._cursor_idx += rel_best

        i0 = self._cursor_idx
        i1 = min(n_pts - 1, i0 + 1)
        if i1 == i0 and i0 > 0:
            i0 -= 1
        a, b = self._dense_path[i0], self._dense_path[i1]
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        if ab_sq > 1e-12:
            t_proj = float(np.clip(np.dot(self.position - a, ab) / ab_sq, 0.0, 1.0))
            return float(np.linalg.norm(self.position - (a + t_proj * ab)))
        return float(dists[rel_best])

    def compute_l1_omega(self) -> Tuple[float, float]:
        if self._dense_path is None or len(self._dense_path) < 2:
            return 0.0, 0.0

        cte = self._advance_cursor()
        s_target = self._cum_s[self._cursor_idx] + self.vehicle_cfg.l1_lookahead_ft
        look_idx = min(int(np.searchsorted(self._cum_s, s_target, side="left")), len(self._dense_path) - 1)
        p_l1 = self._dense_path[look_idx]
        self.current_trgt = p_l1.copy()

        dx = float(p_l1[0] - self.position[0])
        dy = float(p_l1[1] - self.position[1])
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return 0.0, cte

        eta = _wrap_angle(math.atan2(dy, dx) - self.heading)
        eta_clamped = max(-0.5 * math.pi, min(0.5 * math.pi, eta))
        omega_cmd = (2.0 * self.speed / max(dist, 1.0)) * math.sin(eta_clamped)
        omega_cmd = max(-self.omega_max, min(self.omega_max, omega_cmd))
        return omega_cmd, cte

    def step_kinematics(self, omega_cmd: float, dt: float) -> None:
        omega_cmd = max(-self.omega_max, min(self.omega_max, float(omega_cmd)))
        if self.vehicle_cfg.roll_time_const_s > 1e-6:
            alpha = min(1.0, dt / self.vehicle_cfg.roll_time_const_s)
            self.omega += alpha * (omega_cmd - self.omega)
        else:
            self.omega = omega_cmd
        self.omega = max(-self.omega_max, min(self.omega_max, self.omega))

        if abs(self.omega) > 1e-7:
            psi_next = self.heading + self.omega * dt
            self.position[0] += (self.speed / self.omega) * (math.sin(psi_next) - math.sin(self.heading))
            self.position[1] += (self.speed / self.omega) * (math.cos(self.heading) - math.cos(psi_next))
            self.heading = _wrap_angle(psi_next)
        else:
            self.position[0] += self.speed * math.cos(self.heading) * dt
            self.position[1] += self.speed * math.sin(self.heading) * dt

        self.velocity[0] = self.speed * math.cos(self.heading)
        self.velocity[1] = self.speed * math.sin(self.heading)

    def step(self, dt: float) -> None:
        if not self.planner_timeout:
            self.run_planner(dt=dt)
        omega_cmd, cte = self.compute_l1_omega()
        self.last_omega_cmd = omega_cmd
        self.last_cte_ft = cte
        self.step_kinematics(omega_cmd, dt)

    def predict_commit_state(self, t_buf: float, dt: float) -> Tuple[np.ndarray, float, np.ndarray]:
        ghost = DubinsAgent(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            current_trgt=self.current_trgt.copy(),
            world=self.world,
            vehicle_cfg=self.vehicle_cfg,
            heading=self.heading,
        )
        ghost.omega = self.omega
        ghost.plan = self.plan
        ghost._dense_path = self._dense_path
        ghost._cum_s = self._cum_s
        ghost._cursor_idx = self._cursor_idx

        n_steps = max(1, int(round(t_buf / dt)))
        dt_step = t_buf / n_steps
        prefix = [ghost.position.copy()]
        for _ in range(n_steps):
            omega_cmd, _ = ghost.compute_l1_omega()
            ghost.step_kinematics(omega_cmd, dt_step)
            prefix.append(ghost.position.copy())
        return ghost.position.copy(), float(ghost.heading), np.asarray(prefix, dtype=np.float64)

def build_agent(
    world: World,
    vehicle_cfg: VehicleConfig,
    planner: Optional[Planner] = None,
    start_heading: Optional[float] = None,
) -> HolonomicAgent:
    common = dict(
        position=world.Start.copy(),
        velocity=np.zeros(2, dtype=np.float64),
        current_trgt=world.Goal.copy(),
        world=world,
        planner=planner,
        vehicle_cfg=vehicle_cfg,
    )
    if vehicle_cfg.vehicle_type == "fixed_wing":
        return DubinsAgent(**common, heading=start_heading)
    return HolonomicAgent(**common)