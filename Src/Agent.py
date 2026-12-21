import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from SimplePlanner import PlanResult, Planner
from SimpleWorld import World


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

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).copy()
        self.velocity = np.asarray(self.velocity, dtype=np.float64).copy()
        self.current_trgt = np.asarray(self.current_trgt, dtype=np.float64).copy()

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
            if np.allclose(self.position, self.world.Start[:2]):
                self.Plan_Result = self.planner.plan(start=self.world.Start.copy())
            else:
                self.Plan_Result = self.planner.plan(start=self.position.copy())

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