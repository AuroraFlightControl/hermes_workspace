import math
import time
from dataclasses import dataclass
from random import Random
from typing import List, Optional

import numpy as np

from SimpleObstacles import CircularObstacle
from SimplePlanner import PlanResult
from SimpleWorld import World


class Node:
    __slots__ = ("point", "parent", "cost", "idx")

    def __init__(self, point: np.ndarray, idx: int = -1):
        self.point: np.ndarray = point
        self.parent: Optional["Node"] = None
        self.cost: float = 0.0
        self.idx: int = idx


@dataclass
class RRT_Planner:
    world: World
    name: str = "RRT Planner"
    max_iter: int = 1000
    max_time: Optional[float] = None     # Wall-clock compute budget T_max [s] (None = iteration-bounded)
    stop_on_first_goal: bool = True      # True = standard single-query RRT; False = fixed-budget best branch
    step_size: float = 1.0
    vehicle_radius: float = 1.0
    collision_step: float = 5.0          # Fallback step for non-circular obstacles (Rect / Poly)
    goal_sample_rate: float = 0.1
    seed: Optional[int] = 0
    SM: float = 10.0                     # Hard obstacle inflation margin (matches RRT* & Risk-Aware RRT*)

    # -----------------------------------------------------------------------
    # Geometry Cache & Analytical Continuous Collision Detection
    # -----------------------------------------------------------------------

    def _cache_obstacles(self) -> None:
        circ_c = []
        circ_r = []
        other_obs = []
        for obs in self.world.Obstacles or []:
            if isinstance(obs, CircularObstacle):
                circ_c.append(obs.c)
                circ_r.append(obs.r)
            else:
                other_obs.append(obs)

        eff_inflate = max(0.0, self.SM)
        if circ_c:
            self._circ_c = np.asarray(circ_c, dtype=np.float64)
            r_inf = np.asarray(circ_r, dtype=np.float64) + eff_inflate
            self._circ_r_inf_sq = r_inf * r_inf
        else:
            self._circ_c = np.empty((0, 2), dtype=np.float64)
            self._circ_r_inf_sq = np.empty((0,), dtype=np.float64)

        self._other_obs = other_obs

    def is_edge_free(
        self,
        from_pt: np.ndarray,
        to_pt: np.ndarray,
        dist: Optional[float] = None,
    ) -> bool:
        """
        Exact continuous collision detection against circular obstacles (no sqrt, no tunneling),
        with exact-endpoint discretized checking for non-circular obstacles.
        """
        ax = float(from_pt[0])
        ay = float(from_pt[1])
        dx = float(to_pt[0]) - ax
        dy = float(to_pt[1]) - ay
        len2 = dx * dx + dy * dy

        if len2 < 1e-18:
            return True

        # 1. Vectorized analytical segment-to-circle CCD
        if self._circ_r_inf_sq.size > 0:
            inv_len2 = 1.0 / len2
            t_proj = ((self._circ_c[:, 0] - ax) * dx + (self._circ_c[:, 1] - ay) * dy) * inv_len2
            np.clip(t_proj, 0.0, 1.0, out=t_proj)

            cx = ax + t_proj * dx - self._circ_c[:, 0]
            cy = ay + t_proj * dy - self._circ_c[:, 1]
            if np.any((cx * cx + cy * cy) <= self._circ_r_inf_sq):
                return False

        # 2. Fallback for RectObstacle_Aligned / PolyObstacle (never overshoots to_pt)
        if self._other_obs:
            if dist is None:
                dist = math.sqrt(len2)
            steps = max(1, int(math.ceil(dist / self.collision_step)))
            eff_inflate = max(0.0, self.SM)
            for i in range(1, steps + 1):
                frac = i / steps
                pt = np.array([ax + frac * dx, ay + frac * dy], dtype=np.float64)
                for obs in self._other_obs:
                    if obs.contains(point=pt, inflate=eff_inflate):
                        return False

        return True

    def reconstruct(self, end_node: Node) -> List[np.ndarray]:
        path: List[np.ndarray] = []
        node: Optional[Node] = end_node
        while node is not None:
            path.append(node.point)
            node = node.parent
        path.reverse()
        return path

    # -----------------------------------------------------------------------
    # Main Planning Loop
    # -----------------------------------------------------------------------

    def plan(self, start: Optional[np.ndarray] = None) -> PlanResult:
        t0 = time.perf_counter()
        self.rng = Random(self.seed)
        self._cache_obstacles()

        start_pt = np.asarray(start if start is not None else self.world.Start, dtype=np.float64)
        goal_pt = np.asarray(self.world.Goal, dtype=np.float64)

        if not self.world.is_collision_free(point=start_pt, inflate=self.SM):
            return PlanResult(plan=[], success=False, info={"reason": "Start Node is not valid."})
        if not self.world.is_collision_free(point=goal_pt, inflate=self.SM):
            return PlanResult(plan=[], success=False, info={"reason": "Goal Node is not valid."})

        start_node = Node(point=start_pt.copy(), idx=0)
        self.goal_node = Node(point=goal_pt.copy())

        # Preallocated coordinate buffer for vectorized nearest-neighbor queries
        coords = np.empty((self.max_iter + 2, 2), dtype=np.float64)
        coords[0] = start_pt
        nodes: List[Node] = [start_node]
        n_nodes = 1

        xmin, xmax = self.world.Bounds[0]
        ymin, ymax = self.world.Bounds[1]
        goal_x, goal_y = float(goal_pt[0]), float(goal_pt[1])

        best_goal_parent: Optional[Node] = None
        best_goal_cost = float("inf")
        best_goal_dist = float("inf")
        it_completed = 0

        for it in range(self.max_iter):
            if self.max_time is not None and (time.perf_counter() - t0) >= self.max_time:
                break
            it_completed = it + 1

            # 1. Sample (identical RNG sequence to RRTStar_Planner)
            if self.rng.random() < self.goal_sample_rate:
                sx, sy = goal_x, goal_y
            else:
                sx = self.rng.uniform(xmin, xmax)
                sy = self.rng.uniform(ymin, ymax)

            # 2. Vectorized Nearest Neighbor (squared distance, no sqrt)
            dx_all = coords[:n_nodes, 0] - sx
            dy_all = coords[:n_nodes, 1] - sy
            d2_all = dx_all * dx_all + dy_all * dy_all
            nearest_idx = int(np.argmin(d2_all))
            nearest_node = nodes[nearest_idx]
            nearest_dist = math.sqrt(float(d2_all[nearest_idx]))

            if nearest_dist < 1e-6:
                continue

            # 3. Steer
            if nearest_dist <= self.step_size:
                new_pt = np.array([sx, sy], dtype=np.float64)
                step_dist = nearest_dist
            else:
                scale = self.step_size / nearest_dist
                new_pt = np.array(
                    [
                        nearest_node.point[0] + (sx - nearest_node.point[0]) * scale,
                        nearest_node.point[1] + (sy - nearest_node.point[1]) * scale,
                    ],
                    dtype=np.float64,
                )
                step_dist = self.step_size

            # 4. Edge Collision Check
            if not self.is_edge_free(nearest_node.point, new_pt, dist=step_dist):
                continue

            # 5. Insert Node Directly (no parent re-selection or rewiring)
            new_node = Node(point=new_pt, idx=n_nodes)
            new_node.parent = nearest_node
            new_node.cost = nearest_node.cost + step_dist

            coords[n_nodes] = new_pt
            nodes.append(new_node)
            n_nodes += 1

            # 6. Collision-Checked Goal Connection
            g_dist = math.hypot(goal_x - float(new_pt[0]), goal_y - float(new_pt[1]))
            if g_dist <= self.step_size:
                if self.is_edge_free(new_pt, goal_pt, dist=g_dist):
                    total_cost = new_node.cost + g_dist
                    if total_cost < best_goal_cost:
                        best_goal_cost = total_cost
                        best_goal_parent = new_node
                        best_goal_dist = g_dist
                    if self.stop_on_first_goal:
                        break

        elapsed = time.perf_counter() - t0

        if best_goal_parent is not None:
            if best_goal_dist < 1e-9:
                path = self.reconstruct(best_goal_parent)
            else:
                self.goal_node.parent = best_goal_parent
                self.goal_node.cost = best_goal_cost
                path = self.reconstruct(self.goal_node)

            return PlanResult(
                plan=path,
                success=True,
                info={
                    "iterations": it_completed,
                    "compute_time": elapsed,
                    "nodes": n_nodes,
                    "path_len": len(path),
                    "cost": best_goal_cost,
                },
            )

        return PlanResult(
            plan=[],
            success=False,
            info={
                "reason": f"Failed to find path in {it_completed} iterations ({elapsed:.3f}s).",
                "iterations": it_completed,
                "compute_time": elapsed,
                "nodes": n_nodes,
            },
        )