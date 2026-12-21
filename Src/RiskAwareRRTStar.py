import math
import time
from dataclasses import dataclass
from random import Random
from typing import List, Optional, Tuple

import numpy as np

from Risk_Eval import RiskEvaluation
from SimpleObstacles import CircularObstacle
from SimplePlanner import PlanResult
from SimpleWorld import World


class Node:
    __slots__ = ("point", "time", "parent", "children", "cost", "idx")

    def __init__(self, point: np.ndarray, idx: int = -1):
        self.point: np.ndarray = point
        self.time: float = 0.0
        self.parent: Optional["Node"] = None
        self.children: List["Node"] = []
        self.cost: float = 0.0
        self.idx: int = idx


@dataclass
class RiskAwareRRTStar_Planner:
    world: World
    name: str = "RiskAwareRRT* Planner"
    max_iter: int = 1000
    max_time: Optional[float] = None     # Wall-clock compute budget T_max [s] (None = iteration-bounded)
    stop_on_first_goal: bool = False     # False = true anytime RRT* optimization; True = stop on first goal hit
    step_size: float = 1.0
    vehicle_radius: float = 1.0
    vehicle_speed: float = 5.0
    collision_step: float = 5.0          # Quadrature step along edges touching risk halos [ft]
    predict_step: float = 0.25           # Temporal quadrature step [s]
    goal_sample_rate: float = 0.1
    search_radius: float = 10.0
    seed: Optional[int] = 0
    SM: float = 10.0                     # Hard obstacle inflation margin
    static_dclear: float = 10.0          # Static risk halo width d_safe
    traf_min_sep: float = 10.0
    w_dis: float = 1.0                   # Flight-time weight (dimensionless)
    w_risk: float = 1.0                  # Integrated risk weight (dimensionless)
    w_static: float = 1.0
    w_traf: float = 1.0
    w_env: float = 0.0

    p_hard: float = 0.95
    p_gate: float = 0.999
    max_traffic_horizon: float = 15.0
    traf_predict_dt: float = 0.1
    deterministic_traffic: bool = False

    # -----------------------------------------------------------------------
    # Geometry Cache & Unified Vectorized Edge Evaluation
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

        if circ_c:
            self._circ_c = np.asarray(circ_c, dtype=np.float64)
            self._circ_r = np.asarray(circ_r, dtype=np.float64)
        else:
            self._circ_c = np.empty((0, 2), dtype=np.float64)
            self._circ_r = np.empty((0,), dtype=np.float64)

        self._other_obs = other_obs

        self._has_traffic = (self.w_traf > 0.0) and bool(self.world.Traffic)
        self._has_dynamic = self._has_traffic or (self.w_env > 0.0)
        if self._has_traffic:
            t0_max = max(
                float(getattr(tr, "Last_Update", getattr(tr, "t0", 0.0)))
                for tr in self.world.Traffic
            )
            self._traffic_horizon_end = t0_max + self.max_traffic_horizon
        else:
            self._traffic_horizon_end = -1e9

    def evaluate_edge(
        self,
        from_node: Node,
        to_point: np.ndarray,
        dist: Optional[float] = None,
    ) -> Tuple[bool, float, float]:
        """
        Single-pass hard collision check + time-integrated risk evaluation.
        Uses exact analytical segment-to-circle CCD and active-halo slicing.
        Returns (is_feasible, incremental_edge_cost, arrival_time).
        """
        a = from_node.point
        dx = float(to_point[0] - a[0])
        dy = float(to_point[1] - a[1])
        if dist is None:
            dist = math.hypot(dx, dy)

        if dist < 1e-9:
            return True, 0.0, from_node.time

        travel_time = dist / self.vehicle_speed
        arrival_time = from_node.time + travel_time
        eff_inflate = self.SM

        # 1. Exact continuous collision detection & active-risk filtering for circular obstacles
        active_circ_idx: Optional[np.ndarray] = None
        if self._circ_r.size > 0:
            ax = float(a[0])
            ay = float(a[1])
            inv_len2 = 1.0 / (dx * dx + dy * dy)

            t_proj = ((self._circ_c[:, 0] - ax) * dx + (self._circ_c[:, 1] - ay) * dy) * inv_len2
            np.clip(t_proj, 0.0, 1.0, out=t_proj)

            cx = ax + t_proj * dx - self._circ_c[:, 0]
            cy = ay + t_proj * dy - self._circ_c[:, 1]
            d_seg = np.sqrt(cx * cx + cy * cy) - self._circ_r

            # Hard constraint: ALWAYS reject if the continuous segment touches any inflated circle
            if np.any(d_seg <= eff_inflate):
                return False, float("inf"), arrival_time

            # Soft constraint: only slice static risk halos when static soft risk is active
            if self.w_risk > 0.0 and self.w_static > 0.0 and self.static_dclear > 0.0:
                mask = d_seg < self.static_dclear
                if np.any(mask):
                    active_circ_idx = np.flatnonzero(mask)

        # 2. Fast path: collision-free edge outside all risk halos with no dynamic hazards
        edge_needs_traffic = self._has_traffic and (from_node.time <= self._traffic_horizon_end + 1e-9)
        if (
            active_circ_idx is None
            and not self._other_obs
            and not edge_needs_traffic
            and self.w_env <= 0.0
        ):
            return True, float(self.w_dis * travel_time), arrival_time

        # 3. Discretized midpoint quadrature only when inside a risk halo or dynamic field
        num_steps = int(
            math.ceil(
                max(
                    1.0,
                    dist / self.collision_step,
                    travel_time / self.predict_step,
                )
            )
        )
        dt = travel_time / num_steps
        fracs = (np.arange(num_steps, dtype=np.float64) + 0.5) / num_steps
        pts = np.empty((num_steps, 2), dtype=np.float64)
        pts[:, 0] = a[0] + fracs * dx
        pts[:, 1] = a[1] + fracs * dy

        # 3a. Vectorized static risk over active circular obstacles only
        static_risks = np.zeros(num_steps, dtype=np.float64)
        if active_circ_idx is not None:
            sub_c = self._circ_c[active_circ_idx]
            sub_r = self._circ_r[active_circ_idx]
            diff = pts[:, None, :] - sub_c[None, :, :]
            d_clear = np.maximum(0.0, np.sqrt(np.sum(diff * diff, axis=2)) - sub_r[None, :])
            r_vals = np.clip((self.static_dclear - d_clear) / self.static_dclear, 0.0, 1.0)
            static_risks = np.max(r_vals, axis=1)

        # 3b. Fallback check for non-circular obstacles (RectObstacle_Aligned / PolyObstacle)
        if self._other_obs:
            for m in range(num_steps):
                pt = pts[m]
                for obs in self._other_obs:
                    if obs.contains(point=pt, inflate=eff_inflate):
                        return False, float("inf"), arrival_time
                    if self.w_static > 0.0 and self.static_dclear > 0.0:
                        d_c = obs.distance(point=pt)
                        if d_c < self.static_dclear:
                            r_val = (self.static_dclear - d_c) / self.static_dclear
                            if r_val > static_risks[m]:
                                static_risks[m] = r_val

        # 3c. Dynamic traffic risk (only queried when traffic is present)
        traff_risks = np.zeros(num_steps, dtype=np.float64)
        if edge_needs_traffic:
            times = from_node.time + fracs * travel_time
            hard_breach, traff_risks = self.riskEval.evaluate_traffic_risk_batch(pts, times)
            if hard_breach:
                return False, float("inf"), arrival_time

        # 3d. Environmental / weather risk placeholder
        env_risks = 0.0

        inst_risk = self.w_static * static_risks + self.w_traf * traff_risks + self.w_env * env_risks
        edge_risk = float(np.sum(inst_risk) * dt)
        edge_cost = self.w_dis * travel_time + self.w_risk * edge_risk
        return True, float(edge_cost), arrival_time

    # -----------------------------------------------------------------------
    # Tree Operations
    # -----------------------------------------------------------------------

    def _propagate_static_iterative(
        self, root: Node, cost_diff: float, time_diff: float
    ) -> None:
        """Iterative subtree update for time-invariant environments (no RecursionError)."""
        stack = list(root.children)
        while stack:
            child = stack.pop()
            child.cost -= cost_diff
            child.time += time_diff
            if child.children:
                stack.extend(child.children)

    def _validate_and_cascade_dynamic(
        self, root: Node, new_time: float, new_cost: float
    ) -> Optional[List[Tuple[Node, float, float]]]:
        """Rollback-safe subtree re-evaluation for time-varying traffic/weather."""
        updates: List[Tuple[Node, float, float]] = [(root, new_time, new_cost)]
        stack: List[Tuple[Node, float, float]] = [(root, new_time, new_cost)]

        while stack:
            parent, p_time, p_cost = stack.pop()
            proxy = Node(point=parent.point)
            proxy.time = p_time
            proxy.cost = p_cost

            for child in parent.children:
                if (
                    self.w_env <= 0.0
                    and parent.time > self._traffic_horizon_end
                    and p_time > self._traffic_horizon_end
                ):
                    # Subtree lies completely beyond the traffic horizon; static edge cost is time-invariant
                    edge_cost = child.cost - parent.cost
                    c_time = p_time + (child.time - parent.time)
                    updates.append((child, c_time, p_cost + edge_cost))
                    stack.append((child, c_time, p_cost + edge_cost))
                    continue

                is_free, edge_cost, c_time = self.evaluate_edge(proxy, child.point)
                if not is_free:
                    return None
                c_cost = p_cost + edge_cost
                updates.append((child, c_time, c_cost))
                stack.append((child, c_time, c_cost))

        return updates

    def reconstruct(self, goal_node: Node) -> List[np.ndarray]:
        path: List[np.ndarray] = []
        node: Optional[Node] = goal_node
        while node is not None:
            path.append(node.point)
            node = node.parent
        path.reverse()
        return path

    # -----------------------------------------------------------------------
    # Main Planning Loop
    # -----------------------------------------------------------------------

    def plan(self, start: Optional[np.ndarray] = None, t_start: float = 0.0) -> PlanResult:
        t0 = time.perf_counter()
        self.rng = Random(self.seed)

        self.riskEval = RiskEvaluation(
            world=self.world,
            static_dclear=self.static_dclear,
            traf_min_sep=self.traf_min_sep,
            p_hard=self.p_hard,
            p_gate=self.p_gate,
            max_traffic_horizon=self.max_traffic_horizon,
            predict_dt=self.traf_predict_dt,
            deterministic_traffic=self.deterministic_traffic,
        )
        self._cache_obstacles()

        start_pt = np.asarray(start if start is not None else self.world.Start, dtype=np.float64)
        goal_pt = np.asarray(self.world.Goal, dtype=np.float64)

        if not self.world.is_collision_free(point=start_pt, inflate=self.SM):
            return PlanResult(plan=[], success=False, info={"reason": "Start Node is not valid."})
        if not self.world.is_collision_free(point=goal_pt, inflate=self.SM):
            return PlanResult(plan=[], success=False, info={"reason": "Goal Node is not valid."})

        start_node = Node(point=start_pt.copy(), idx=0)
        start_node.time = t_start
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
        inv_speed_w = self.w_dis / self.vehicle_speed

        # Tracks every node that successfully connects to the goal
        goal_candidates: List[Tuple[Node, float, float]] = []  # (parent_node, edge_cost, dist)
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

            # 4. Initial Edge Evaluation
            is_free, base_edge_cost, base_arr_time = self.evaluate_edge(
                nearest_node, new_pt, dist=step_dist
            )
            if not is_free:
                continue

            best_parent = nearest_node
            best_cost = nearest_node.cost + base_edge_cost
            best_time = base_arr_time

            # 5. Vectorized Neighborhood Lookup
            nx, ny = float(new_pt[0]), float(new_pt[1])
            dx_n = coords[:n_nodes, 0] - nx
            dy_n = coords[:n_nodes, 1] - ny
            d2_n = dx_n * dx_n + dy_n * dy_n
            near_indices = np.flatnonzero(d2_n <= r_near_sq)
            near_dists = np.sqrt(d2_n[near_indices])

            # 6. Branch-and-Bound Parent Selection (sorted by optimistic lower bound)
            parent_cands = []
            for k in range(near_indices.size):
                idx = int(near_indices[k])
                if idx == nearest_idx:
                    continue
                cand = nodes[idx]
                d_k = float(near_dists[k])
                lb_cost = cand.cost + d_k * inv_speed_w
                if lb_cost < best_cost - 1e-9:
                    parent_cands.append((lb_cost, cand, d_k))

            parent_cands.sort(key=lambda item: item[0])
            for lb_cost, cand, d_k in parent_cands:
                if lb_cost >= best_cost - 1e-9:
                    break  # Remaining candidates cannot improve best_cost
                e_free, e_cost, e_time = self.evaluate_edge(cand, new_pt, dist=d_k)
                cand_total = cand.cost + e_cost
                if e_free and cand_total < best_cost - 1e-9:
                    best_parent = cand
                    best_cost = cand_total
                    best_time = e_time

            # Insert new_node into tree
            new_node = Node(point=new_pt, idx=n_nodes)
            new_node.parent = best_parent
            new_node.cost = best_cost
            new_node.time = best_time
            best_parent.children.append(new_node)

            coords[n_nodes] = new_pt
            nodes.append(new_node)
            n_nodes += 1

            # 7. Branch-and-Bound Tree Rewiring
            for k in range(near_indices.size):
                idx = int(near_indices[k])
                near_node = nodes[idx]
                if near_node is best_parent:
                    continue

                d_k = float(near_dists[k])
                lb_cost = new_node.cost + d_k * inv_speed_w
                if lb_cost >= near_node.cost - 1e-9:
                    continue  # Exact prune: even zero-risk edge cannot improve near_node

                e_free, e_cost, cand_time = self.evaluate_edge(
                    new_node, near_node.point, dist=d_k
                )
                cand_cost = new_node.cost + e_cost

                if e_free and cand_cost < near_node.cost - 1e-9:
                    if self._has_dynamic:
                        updates = self._validate_and_cascade_dynamic(
                            near_node, cand_time, cand_cost
                        )
                        if updates is None:
                            continue
                        if near_node.parent is not None:
                            near_node.parent.children.remove(near_node)
                        near_node.parent = new_node
                        new_node.children.append(near_node)
                        for n_upd, t_upd, c_upd in updates:
                            n_upd.time = t_upd
                            n_upd.cost = c_upd
                    else:
                        cost_diff = near_node.cost - cand_cost
                        time_diff = cand_time - near_node.time
                        if near_node.parent is not None:
                            near_node.parent.children.remove(near_node)
                        near_node.parent = new_node
                        new_node.children.append(near_node)
                        near_node.cost = cand_cost
                        near_node.time = cand_time
                        self._propagate_static_iterative(near_node, cost_diff, time_diff)

            # 8. Collision-Checked Goal Connection (Anytime Tracking)
            g_dist = math.hypot(goal_x - nx, goal_y - ny)
            if g_dist <= self.step_size:
                g_free, g_edge_cost, _ = self.evaluate_edge(new_node, goal_pt, dist=g_dist)
                if g_free:
                    goal_candidates.append((new_node, g_edge_cost, g_dist))
                    if self.stop_on_first_goal:
                        break

        elapsed = time.perf_counter() - t0

        # Select the lowest-cost feasible goal parent (captures all post-rewire improvements)
        best_goal_parent: Optional[Node] = None
        best_goal_cost = float("inf")
        best_goal_time = float("inf")

        for cand_parent, cached_edge_cost, g_dist in goal_candidates:
            if self._has_dynamic:
                g_free, g_edge_cost, g_time = self.evaluate_edge(
                    cand_parent, goal_pt, dist=g_dist
                )
                if not g_free:
                    continue
            else:
                g_edge_cost = cached_edge_cost
                g_time = cand_parent.time + g_dist / self.vehicle_speed

            total_cost = cand_parent.cost + g_edge_cost
            if total_cost < best_goal_cost:
                best_goal_cost = total_cost
                best_goal_time = g_time
                best_goal_parent = cand_parent

        if best_goal_parent is not None:
            self.goal_node.parent = best_goal_parent
            self.goal_node.cost = best_goal_cost
            self.goal_node.time = best_goal_time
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
                    "arrival_time": best_goal_time,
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