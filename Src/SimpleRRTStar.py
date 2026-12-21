import math
import time
from dataclasses import dataclass
from random import Random
from typing import List, Optional, Tuple

import numpy as np

from SimpleObstacles import CircularObstacle
from SimplePlanner import PlanResult
from SimpleWorld import World


class Node:
    __slots__ = ("point", "parent", "children", "cost", "idx")

    def __init__(self, point: np.ndarray, idx: int = -1):
        self.point: np.ndarray = point
        self.parent: Optional["Node"] = None
        self.children: List["Node"] = []
        self.cost: float = 0.0
        self.idx: int = idx


@dataclass
class RRTStar_Planner:
    world: World
    name: str = "RRT* Planner"
    max_iter: int = 1000
    max_time: Optional[float] = None     # Wall-clock compute budget T_max [s] (None = iteration-bounded)
    stop_on_first_goal: bool = False     # False = true anytime RRT*; True = stop on first goal hit
    step_size: float = 1.0
    vehicle_radius: float = 1.0
    collision_step: float = 5.0          # Fallback step for non-circular obstacles (Rect / Poly)
    goal_sample_rate: float = 0.1
    search_radius: float = 10.0
    seed: Optional[int] = 0
    SM: float = 10.0                     # Hard obstacle inflation margin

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

    # -----------------------------------------------------------------------
    # Tree Operations
    # -----------------------------------------------------------------------

    def _propagate_cost_iterative(self, root: Node, cost_diff: float) -> None:
        """Iterative cost-reduction cascade down a rewired subtree (safe on deep trees)."""
        stack = list(root.children)
        while stack:
            child = stack.pop()
            child.cost -= cost_diff
            if child.children:
                stack.extend(child.children)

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

        # Preallocated coordinate buffer for vectorized nearest & radius queries
        coords = np.empty((self.max_iter + 2, 2), dtype=np.float64)
        coords[0] = start_pt
        nodes: List[Node] = [start_node]
        n_nodes = 1

        xmin, xmax = self.world.Bounds[0]
        ymin, ymax = self.world.Bounds[1]
        goal_x, goal_y = float(goal_pt[0]), float(goal_pt[1])
        r_near_sq = self.search_radius * self.search_radius

        goal_candidates: List[Tuple[Node, float]] = []  # (parent_node, dist_to_goal)
        it_completed = 0

        for it in range(self.max_iter):
            if self.max_time is not None and (time.perf_counter() - t0) >= self.max_time:
                break
            it_completed = it + 1

            # 1. Sample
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

            # 4. Initial Edge Collision Check
            if not self.is_edge_free(nearest_node.point, new_pt, dist=step_dist):
                continue

            best_parent = nearest_node
            best_cost = nearest_node.cost + step_dist

            # 5. Vectorized Neighborhood Lookup
            nx, ny = float(new_pt[0]), float(new_pt[1])
            dx_n = coords[:n_nodes, 0] - nx
            dy_n = coords[:n_nodes, 1] - ny
            d2_n = dx_n * dx_n + dy_n * dy_n
            near_indices = np.flatnonzero(d2_n <= r_near_sq)
            near_dists = np.sqrt(d2_n[near_indices])

            # 6. Exact Cost-Sorted Parent Selection (first feasible hit is optimal)
            parent_cands = []
            for k in range(near_indices.size):
                idx = int(near_indices[k])
                if idx == nearest_idx:
                    continue
                cand = nodes[idx]
                d_k = float(near_dists[k])
                cand_cost = cand.cost + d_k
                if cand_cost < best_cost - 1e-9:
                    parent_cands.append((cand_cost, cand, d_k))

            parent_cands.sort(key=lambda item: item[0])
            for cand_cost, cand, d_k in parent_cands:
                if self.is_edge_free(cand.point, new_pt, dist=d_k):
                    best_parent = cand
                    best_cost = cand_cost
                    break  # Exact: sorted ascending, so first collision-free candidate is optimal

            # Insert new_node into tree
            new_node = Node(point=new_pt, idx=n_nodes)
            new_node.parent = best_parent
            new_node.cost = best_cost
            best_parent.children.append(new_node)

            coords[n_nodes] = new_pt
            nodes.append(new_node)
            n_nodes += 1

            # 7. Cost-Pruned Tree Rewiring (only collision-check if cost strictly improves)
            for k in range(near_indices.size):
                idx = int(near_indices[k])
                near_node = nodes[idx]
                if near_node is best_parent:
                    continue

                d_k = float(near_dists[k])
                cand_cost = new_node.cost + d_k
                if cand_cost >= near_node.cost - 1e-9:
                    continue

                if self.is_edge_free(new_pt, near_node.point, dist=d_k):
                    cost_diff = near_node.cost - cand_cost
                    if near_node.parent is not None:
                        near_node.parent.children.remove(near_node)
                    near_node.parent = new_node
                    new_node.children.append(near_node)
                    near_node.cost = cand_cost
                    self._propagate_cost_iterative(near_node, cost_diff)

            # 8. Collision-Checked Goal Connection (Anytime Tracking)
            g_dist = math.hypot(goal_x - nx, goal_y - ny)
            if g_dist <= self.step_size:
                if self.is_edge_free(new_pt, goal_pt, dist=g_dist):
                    goal_candidates.append((new_node, g_dist))
                    if self.stop_on_first_goal:
                        break

        elapsed = time.perf_counter() - t0

        # Select lowest-cost feasible goal connection (captures all post-rewire improvements)
        best_goal_parent: Optional[Node] = None
        best_goal_cost = float("inf")
        best_goal_dist = float("inf")

        for cand_parent, g_dist in goal_candidates:
            total_cost = cand_parent.cost + g_dist
            if total_cost < best_goal_cost:
                best_goal_cost = total_cost
                best_goal_parent = cand_parent
                best_goal_dist = g_dist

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