"""
Kinodynamically Feasible 2D+t Dubins Risk-Aware RRT* Planner (SE(2) x R_+).

Drop-in fixed-wing counterpart to RiskAwareRRTStar_Planner:
  - Enforces minimum turning radius R_min_plan (default phi_plan = 25 deg at V = 40 ft/s -> 106.65 ft)
  - Uses closed-form Shkel & Lumelsky 2D Dubins primitives (DubinsPrimitives.py)
  - Shares the exact Risk_Eval.RiskEvaluation oracle (static halos, DWNA traffic, weather hook)
  - Supports start_heading from HeadlessRunner commit-pose rollout
  - Applies Euclidean + Dubins lower-bound pre-filters and horizon fast-paths for T_max <= 0.50 s
  - Outputs densely sampled curved waypoints so L1 guidance and traffic monitors see true arc timing
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from random import Random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from DubinsPrimitives import (
    WORD_LSL,
    dubins_free_terminal_heading,
    dubins_sample_path,
    dubins_shortest_path,
    dubins_steer_truncate,
    wrap_pi,
)
from Risk_Eval import RiskEvaluation
from SimplePlanner import PlanResult
from SimpleWorld import World

G_FPS2 = 32.174


class DubinsNode:
    __slots__ = (
        "x",
        "y",
        "psi",
        "point",
        "time",
        "cost",
        "parent",
        "children",
        "edge_word",
        "edge_t",
        "edge_p",
        "edge_q",
        "edge_len",
    )

    def __init__(self, x: float, y: float, psi: float) -> None:
        self.x: float = float(x)
        self.y: float = float(y)
        self.psi: float = wrap_pi(float(psi))
        self.point: np.ndarray = np.array([self.x, self.y], dtype=np.float64)
        self.time: float = 0.0
        self.cost: float = 0.0
        self.parent: Optional["DubinsNode"] = None
        self.children: List["DubinsNode"] = []
        # Incoming Dubins edge parameters from parent -> self
        self.edge_word: int = WORD_LSL
        self.edge_t: float = 0.0
        self.edge_p: float = 0.0
        self.edge_q: float = 0.0
        self.edge_len: float = 0.0


@dataclass
class DubinsRiskAwareRRTStar_Planner:
    world: World
    name: str = "Dubins Risk-Aware RRT*"
    max_iter: int = 4000
    max_time: float = 0.50                # Hard wall-clock compute budget T_max [s]
    step_size: float = 90.0               # Rescaled for R_min_plan = 106.65 ft
    search_radius: float = 240.0          # ~2.25 * R_min_plan for feasible rewiring
    vehicle_radius: float = 1.0
    vehicle_speed: float = 40.0
    planner_bank_limit_deg: float = 25.0  # Conservative planner bank limit [deg]
    r_min: Optional[float] = None         # Optional explicit override [ft]

    # Sampling & neighborhood controls
    goal_sample_rate: float = 0.10
    uniform_heading_prob: float = 0.15    # 85% heading-biased, 15% uniform exploration
    heading_jitter_rad: float = 0.35      # ~20 deg Gaussian jitter on biased heading
    max_near_neighbors: int = 24          # Caps per-iteration neighbor evaluations under T_max
    max_edge_len_factor: float = 1.85     # Rejects full-loop Dubins edges in ChooseParent/Rewire
    max_loop_ratio: float = 1.55          # Max Dubins/Euclidean chord ratio for tree edges
    max_loop_slack_r: float = 0.75        # Additive R_min slack for legitimate short turns
    enable_shortcutting: bool = True      # Post-extraction greedy Dubins shortcutting
    shortcut_budget_s: float = 0.015      # Reserved wall-clock budget for shortcutting [s]
    goal_connect_radius: Optional[float] = None  # Defaults to max(2.5 * step_size, 2.5 * r_min)

    # Discretization & output sampling
    collision_step: float = 10.0          # Max spatial step along Dubins arc [ft]
    predict_step: float = 0.25            # Max temporal step along Dubins arc [s]
    output_ds_ft: float = 5.0             # Output path discretization for L1 tracking & monitor [ft]

    # Risk Oracle parameters (exact parity with RiskAwareRRTStar_Planner)
    seed: Optional[int] = 0
    SM: float = 10.0
    static_dclear: float = 100.0
    traf_min_sep: float = 52.5
    p_hard: float = 0.95
    p_gate: float = 0.999
    max_traffic_horizon: float = 16.0
    traf_predict_dt: float = 0.10
    deterministic_traffic: bool = False

    # Objective weights
    w_dis: float = 1.0                    # Time weight (dimensionless)
    w_risk: float = 2.0                   # Accumulated risk weight (dimensionless)
    w_static: float = 1.0
    w_traf: float = 1.0
    w_env: float = 0.0

    # Internal cached structures (populated per plan() call)
    _r_min_eff: float = field(default=106.6455, init=False, repr=False)
    _circ_centers: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _circ_hard_r: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _circ_halo_r: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _other_obs: List[Any] = field(default_factory=list, init=False, repr=False)
    _has_traffic: bool = field(default=False, init=False, repr=False)
    _has_dynamic: bool = field(default=False, init=False, repr=False)
    _traffic_horizon_end: float = field(default=-1e9, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.r_min is not None and self.r_min > 0.0:
            self._r_min_eff = float(self.r_min)
        else:
            omega_plan = (
                G_FPS2 * math.tan(math.radians(self.planner_bank_limit_deg)) / self.vehicle_speed
            )
            self._r_min_eff = float(self.vehicle_speed / omega_plan)

    @property
    def turning_radius_ft(self) -> float:
        return self._r_min_eff

    # -----------------------------------------------------------------------
    # Obstacle & Horizon Caching
    # -----------------------------------------------------------------------

    def _cache_environment(self) -> None:
        """Caches circular obstacles as vectorized arrays and computes traffic horizon cutoff."""
        centers = []
        hard_r = []
        halo_r = []
        other = []

        for obs in getattr(self.world, "Obstacles", []) or []:
            # Detect circular obstacle convention used by SimpleWorld / SimpleObstacles
            if hasattr(obs, "c") and hasattr(obs, "r"):
                c = np.asarray(obs.c[:2], dtype=np.float64)
                r = float(obs.r)
                centers.append(c)
                hard_r.append(r + self.SM)
                halo_r.append(r + self.SM + self.static_dclear)
            elif hasattr(obs, "center") and hasattr(obs, "radius"):
                c_raw = obs.center() if callable(obs.center) else obs.center
                r_raw = obs.radius() if callable(obs.radius) else obs.radius
                centers.append(np.asarray(c_raw[:2], dtype=np.float64))
                hard_r.append(float(r_raw) + self.SM)
                halo_r.append(float(r_raw) + self.SM + self.static_dclear)
            elif hasattr(obs, "position") and hasattr(obs, "radius"):
                c_raw = obs.position() if callable(obs.position) else obs.position
                r_raw = obs.radius() if callable(obs.radius) else obs.radius
                centers.append(np.asarray(c_raw[:2], dtype=np.float64))
                hard_r.append(float(r_raw) + self.SM)
                halo_r.append(float(r_raw) + self.SM + self.static_dclear)
            else:
                other.append(obs)

        if centers:
            self._circ_centers = np.asarray(centers, dtype=np.float64)
            self._circ_hard_r = np.asarray(hard_r, dtype=np.float64)
            self._circ_halo_r = np.asarray(halo_r, dtype=np.float64)
        else:
            self._circ_centers = None
            self._circ_hard_r = None
            self._circ_halo_r = None
        self._other_obs = other

        traffic = getattr(self.world, "Traffic", None)
        self._has_traffic = (self.w_traf > 0.0) and bool(traffic)
        self._has_dynamic = self._has_traffic or (self.w_env > 0.0)
        if self._has_traffic and traffic:
            t0_max = max(
                float(getattr(tr, "Last_Update", getattr(tr, "t0", 0.0)))
                for tr in traffic
            )
            self._traffic_horizon_end = t0_max + self.max_traffic_horizon
        else:
            self._traffic_horizon_end = -1e9

    def _point_in_bounds(self, xs: np.ndarray, ys: np.ndarray) -> bool:
        (xmin, xmax), (ymin, ymax) = self.world.Bounds
        return bool(
            np.all((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax))
        )

    # -----------------------------------------------------------------------
    # Curved Dubins Edge Evaluation (Risk Oracle Query)
    # -----------------------------------------------------------------------

    def evaluate_dubins_edge(
        self,
        from_node: DubinsNode,
        word_id: int,
        t_n: float,
        p_n: float,
        q_n: float,
        arc_len: float,
    ) -> Tuple[bool, float, float]:
        """
        Evaluates hard static/traffic/weather constraints and time-integrated risk
        along the exact curved Dubins arc.

        Returns:
            (is_feasible, incremental_edge_cost, arrival_time)
        """
        if arc_len < 1e-9:
            return True, 0.0, from_node.time

        travel_time = arc_len / self.vehicle_speed
        arrival_time = from_node.time + travel_time

        # Effective spatial discretization respecting both collision_step and predict_step
        ds_eff = min(self.collision_step, self.predict_step * self.vehicle_speed)
        xs, ys, _, s_arr = dubins_sample_path(
            from_node.x,
            from_node.y,
            from_node.psi,
            word_id,
            t_n,
            p_n,
            q_n,
            self._r_min_eff,
            ds_eff,
        )

        # Exclude s=0 (already validated at parent node)
        xs_m = xs[1:]
        ys_m = ys[1:]
        s_m = s_arr[1:]
        n_m = len(xs_m)
        if n_m == 0:
            return True, float(self.w_dis * travel_time), arrival_time

        # 1. World bounds check
        if not self._point_in_bounds(xs_m, ys_m):
            return False, float("inf"), arrival_time

        pts = np.column_stack((xs_m, ys_m))
        dt_step = travel_time / n_m

        # 2. Vectorized circular obstacle collision + static risk halo
        static_risks = np.zeros(n_m, dtype=np.float64)
        compute_static_soft = (
            self.w_risk > 0.0 and self.w_static > 0.0 and self.static_dclear > 0.0
        )

        if self._circ_centers is not None:
            # Broadcast (n_m, 1, 2) - (1, K, 2) -> (n_m, K)
            diff = pts[:, None, :] - self._circ_centers[None, :, :]
            dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
            clearances = dists - self._circ_hard_r[None, :]
            if np.any(clearances <= 0.0):
                return False, float("inf"), arrival_time

            if compute_static_soft:
                min_clr = np.min(clearances, axis=1)
                in_halo = min_clr < self.static_dclear
                if np.any(in_halo):
                    ratio = 1.0 - (min_clr[in_halo] / self.static_dclear)
                    # Matches Risk_Eval quadratic static risk profile: (1 - d/d_clear)^2
                    static_risks[in_halo] = ratio * ratio

        if self._other_obs:
            for idx in range(n_m):
                p_m = pts[idx]
                if not self.world.is_collision_free(point=p_m, inflate=self.SM):
                    return False, float("inf"), arrival_time
                if compute_static_soft:
                    sr = float(self.riskEval.evaluate_StaticRisk(point=p_m))
                    if math.isinf(sr):
                        return False, float("inf"), arrival_time
                    if sr > static_risks[idx]:
                        static_risks[idx] = sr

        # 3. Vectorized DWNA / deterministic traffic risk (with horizon fast-path)
        edge_needs_traffic = (
            self._has_traffic and (from_node.time <= self._traffic_horizon_end + 1e-9)
        )
        traff_risks = np.zeros(n_m, dtype=np.float64)
        if edge_needs_traffic:
            times = from_node.time + (s_m / self.vehicle_speed)
            hard_breach, traff_risks = self.riskEval.evaluate_traffic_risk_batch(pts, times)
            if hard_breach:
                return False, float("inf"), arrival_time

        # 4. Integrate risk exposure over dt_step (units: seconds)
        if self.w_risk > 0.0:
            inst_risk = self.w_static * static_risks + self.w_traf * traff_risks
            edge_risk = float(np.sum(inst_risk)) * dt_step
        else:
            edge_risk = 0.0

        edge_cost = self.w_dis * travel_time + self.w_risk * edge_risk
        return True, float(edge_cost), arrival_time

    # -----------------------------------------------------------------------
    # Sampling, Nearest, Steer, ChooseParent, Rewire, Cascade
    # -----------------------------------------------------------------------

    def _sample_xy(self, rng: Random) -> Tuple[float, float, bool]:
        if rng.random() < self.goal_sample_rate:
            return float(self.world.Goal[0]), float(self.world.Goal[1]), True
        (xmin, xmax), (ymin, ymax) = self.world.Bounds
        return rng.uniform(xmin, xmax), rng.uniform(ymin, ymax), False

    def _assign_sample_heading(
        self,
        rng: Random,
        nearest: DubinsNode,
        sx: float,
        sy: float,
        is_goal_sample: bool,
    ) -> float:
        dx = sx - nearest.x
        dy = sy - nearest.y
        if is_goal_sample or rng.random() >= self.uniform_heading_prob:
            base_hdg = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else nearest.psi
            jitter = 0.0 if is_goal_sample else rng.gauss(0.0, self.heading_jitter_rad)
            return wrap_pi(base_hdg + jitter)
        return rng.uniform(-math.pi, math.pi)

    def _validate_and_cascade(
        self,
        root_node: DubinsNode,
        new_time: float,
        new_cost: float,
    ) -> Optional[List[Tuple[DubinsNode, float, float]]]:
        """
        Rollback-safe time-consistent subtree cascade after a rewire.
        Because each child caches its incoming Dubins tuple (word, t, p, q, len),
        static-only edges or edges past _traffic_horizon_end cascade in O(1) without
        re-solving the Dubins BVP.
        """
        updates: List[Tuple[DubinsNode, float, float]] = [(root_node, new_time, new_cost)]
        stack: List[Tuple[DubinsNode, float, float]] = [(root_node, new_time, new_cost)]

        while stack:
            parent, p_time, p_cost = stack.pop()
            if not parent.children:
                continue

            # Fast path when no dynamic risk exists or subtree lies beyond traffic horizon
            if (not self._has_dynamic) or (
                self.w_env <= 0.0
                and parent.time > self._traffic_horizon_end
                and p_time > self._traffic_horizon_end
            ):
                dt_shift = p_time - parent.time
                dc_shift = p_cost - parent.cost
                for child in parent.children:
                    c_time = child.time + dt_shift
                    c_cost = child.cost + dc_shift
                    updates.append((child, c_time, c_cost))
                    stack.append((child, c_time, c_cost))
                continue

            # Dynamic re-evaluation along cached Dubins edges with early-exit rollback
            proxy = DubinsNode(parent.x, parent.y, parent.psi)
            proxy.time = p_time
            proxy.cost = p_cost

            for child in parent.children:
                is_free, edge_cost, c_time = self.evaluate_dubins_edge(
                    proxy,
                    child.edge_word,
                    child.edge_t,
                    child.edge_p,
                    child.edge_q,
                    child.edge_len,
                )
                if not is_free:
                    return None
                c_cost = p_cost + edge_cost
                updates.append((child, c_time, c_cost))
                stack.append((child, c_time, c_cost))

        return updates

    def _choose_parent(
        self,
        new_node: DubinsNode,
        near_nodes: List[DubinsNode],
        max_edge_len: float,
    ) -> None:
        inv_v = 1.0 / self.vehicle_speed
        for near_node in near_nodes:
            if near_node is new_node.parent:
                continue

            # 1. Cheap Euclidean lower-bound pre-filter
            euclid = math.hypot(new_node.x - near_node.x, new_node.y - near_node.y)
            if near_node.cost + self.w_dis * (euclid * inv_v) >= new_node.cost:
                continue

            # 2. Exact asymmetric Dubins (near_node -> new_node)
            d_len, wid, t_n, p_n, q_n = dubins_shortest_path(
                near_node.x,
                near_node.y,
                near_node.psi,
                new_node.x,
                new_node.y,
                new_node.psi,
                self._r_min_eff,
            )
            if d_len > max_edge_len or d_len > self.max_loop_ratio * euclid + self.max_loop_slack_r * self._r_min_eff:
                continue

            # 3. Exact Dubins length lower-bound pre-filter (before curved Risk Oracle call)
            if near_node.cost + self.w_dis * (d_len * inv_v) >= new_node.cost:
                continue

            is_free, edge_cost, arr_time = self.evaluate_dubins_edge(
                near_node, wid, t_n, p_n, q_n, d_len
            )
            cand_cost = near_node.cost + edge_cost
            if is_free and cand_cost < new_node.cost:
                new_node.parent = near_node
                new_node.cost = cand_cost
                new_node.time = arr_time
                new_node.edge_word = wid
                new_node.edge_t = t_n
                new_node.edge_p = p_n
                new_node.edge_q = q_n
                new_node.edge_len = d_len

        if new_node.parent is not None:
            new_node.parent.children.append(new_node)

    def _rewire(
        self,
        new_node: DubinsNode,
        near_nodes: List[DubinsNode],
        max_edge_len: float,
    ) -> None:
        inv_v = 1.0 / self.vehicle_speed
        for near_node in near_nodes:
            if near_node is new_node.parent:
                continue

            # 1. Cheap Euclidean lower-bound pre-filter
            euclid = math.hypot(near_node.x - new_node.x, near_node.y - new_node.y)
            if new_node.cost + self.w_dis * (euclid * inv_v) >= near_node.cost:
                continue

            # 2. Exact asymmetric Dubins (new_node -> near_node)
            d_len, wid, t_n, p_n, q_n = dubins_shortest_path(
                new_node.x,
                new_node.y,
                new_node.psi,
                near_node.x,
                near_node.y,
                near_node.psi,
                self._r_min_eff,
            )
            if d_len > max_edge_len or d_len > self.max_loop_ratio * euclid + self.max_loop_slack_r * self._r_min_eff:
                continue

            # 3. Exact Dubins length lower-bound pre-filter
            if new_node.cost + self.w_dis * (d_len * inv_v) >= near_node.cost:
                continue

            is_free, edge_cost, cand_time = self.evaluate_dubins_edge(
                new_node, wid, t_n, p_n, q_n, d_len
            )
            cand_cost = new_node.cost + edge_cost
            if not (is_free and cand_cost < near_node.cost - 1e-9):
                continue

            updates = self._validate_and_cascade(near_node, cand_time, cand_cost)
            if updates is None:
                continue

            if near_node.parent is not None:
                near_node.parent.children.remove(near_node)
            near_node.parent = new_node
            new_node.children.append(near_node)
            near_node.edge_word = wid
            near_node.edge_t = t_n
            near_node.edge_p = p_n
            near_node.edge_q = q_n
            near_node.edge_len = d_len

            for n, t_upd, c_upd in updates:
                n.time = t_upd
                n.cost = c_upd

    def _shortcut_dubins_chain(
        self,
        chain: List[DubinsNode],
        goal_pt: np.ndarray,
        g_word: int,
        g_t: float,
        g_p: float,
        g_q: float,
        g_len: float,
        deadline: float,
    ) -> Tuple[List[Tuple[float, float, float, int, float, float, float, float]], float, float, int]:
        """
        Time-consistent greedy Dubins shortcutting over the extracted coarse node chain.

        Each segment is represented as:
            (x0, y0, psi0, word_id, t_n, p_n, q_n, arc_len)
        A shortcut from pose i to pose j (or directly to goal_pt with free terminal heading)
        is accepted ONLY if:
          1. The shortcut arc is hard-constraint feasible under the Risk Oracle,
          2. All downstream segments remain feasible under the shifted arrival times, and
          3. Total path objective cost J(P) strictly decreases.

        Returns:
            (segments, final_cost, final_arrival_time, shortcuts_accepted)
        """
        # Build initial segment list from coarse tree chain + terminal goal arc
        # Also store node poses (x, y, psi) for indices 0..M-1 (M = len(chain))
        poses: List[Tuple[float, float, float]] = [(n.x, n.y, n.psi) for n in chain]
        segs: List[Tuple[int, float, float, float, float]] = []
        for i in range(1, len(chain)):
            c = chain[i]
            segs.append((c.edge_word, c.edge_t, c.edge_p, c.edge_q, c.edge_len))
        # Append terminal free-heading arc to goal_pt (index M is goal)
        segs.append((g_word, g_t, g_p, g_q, g_len))

        t_start = chain[0].time

        def _eval_chain_from(
            start_idx: int,
            start_time: float,
            prefix_cost: float,
            seg_list: List[Tuple[int, float, float, float, float]],
            pose_list: List[Tuple[float, float, float]],
        ) -> Tuple[bool, float, float, List[float], List[float]]:
            """Evaluates feasibility, cumulative times, and cumulative costs from start_idx onward."""
            times = [start_time]
            costs = [prefix_cost]
            cur_t = start_time
            cur_c = prefix_cost
            for k in range(start_idx, len(seg_list)):
                px, py, ppsi = pose_list[k]
                wid, tn, pn, qn, alen = seg_list[k]
                proxy = DubinsNode(px, py, ppsi)
                proxy.time = cur_t
                proxy.cost = cur_c
                ok, e_cost, arr_t = self.evaluate_dubins_edge(proxy, wid, tn, pn, qn, alen)
                if not ok:
                    return False, float("inf"), float("inf"), times, costs
                cur_t = arr_t
                cur_c += e_cost
                times.append(cur_t)
                costs.append(cur_c)
            return True, cur_c, cur_t, times, costs

        # Compute baseline cumulative times & costs
        ok0, total_cost, total_time, cum_t, cum_c = _eval_chain_from(0, t_start, 0.0, segs, poses)
        if not ok0:
            # Should not happen on a valid plan; return un-shortcutted segments
            out_segs = [
                (poses[k][0], poses[k][1], poses[k][2], *segs[k]) for k in range(len(segs))
            ]
            return out_segs, chain[-1].cost, chain[-1].time, 0

        shortcuts = 0
        i = 0
        inv_v = 1.0 / self.vehicle_speed

        while i < len(segs) - 1 and time.perf_counter() < deadline:
            xi, yi, psii = poses[i]
            ti = cum_t[i]
            ci = cum_c[i]
            improved = False

            # 1. First try direct free-terminal-heading shortcut from pose i straight to Goal
            gl, gw, gt, gp, gq, _ = dubins_free_terminal_heading(
                xi, yi, psii, float(goal_pt[0]), float(goal_pt[1]), self._r_min_eff
            )
            if ci + self.w_dis * (gl * inv_v) < total_cost - 1e-6:
                proxy = DubinsNode(xi, yi, psii)
                proxy.time = ti
                proxy.cost = ci
                g_ok, g_cost, g_arr = self.evaluate_dubins_edge(proxy, gw, gt, gp, gq, gl)
                if g_ok and (ci + g_cost < total_cost - 1e-6):
                    poses = poses[: i + 1]
                    segs = segs[:i] + [(gw, gt, gp, gq, gl)]
                    cum_t = cum_t[: i + 1] + [g_arr]
                    cum_c = cum_c[: i + 1] + [ci + g_cost]
                    total_cost = ci + g_cost
                    total_time = g_arr
                    shortcuts += 1
                    break  # Reached goal directly from pose i

            # 2. Greedy backward scan over intermediate poses j from len(poses)-1 down to i+2
            for j in range(len(poses) - 1, i + 1, -1):
                if time.perf_counter() >= deadline:
                    break
                xj, yj, psij = poses[j]
                euclid = math.hypot(xj - xi, yj - yi)
                # Lower-bound prune against current subpath cost (ci -> cum_c[j])
                if not self._has_dynamic and (ci + self.w_dis * (euclid * inv_v) >= cum_c[j] - 1e-6):
                    continue

                d_len, wid, tn, pn, qn = dubins_shortest_path(
                    xi, yi, psii, xj, yj, psij, self._r_min_eff
                )
                # Reject shortcuts that introduce a full loop
                if d_len > self.max_loop_ratio * euclid + self.max_loop_slack_r * self._r_min_eff:
                    continue
                if not self._has_dynamic and (ci + self.w_dis * (d_len * inv_v) >= cum_c[j] - 1e-6):
                    continue

                proxy = DubinsNode(xi, yi, psii)
                proxy.time = ti
                proxy.cost = ci
                s_ok, s_cost, s_arr = self.evaluate_dubins_edge(proxy, wid, tn, pn, qn, d_len)
                if not s_ok:
                    continue

                if not self._has_dynamic:
                    # Static environment: suffix costs are time-invariant
                    if ci + s_cost < cum_c[j] - 1e-6:
                        dt_shift = s_arr - cum_t[j]
                        dc_shift = (ci + s_cost) - cum_c[j]
                        poses = poses[: i + 1] + poses[j:]
                        segs = segs[:i] + [(wid, tn, pn, qn, d_len)] + segs[j:]
                        cum_t = cum_t[: i + 1] + [t + dt_shift for t in cum_t[j:]]
                        cum_c = cum_c[: i + 1] + [c + dc_shift for c in cum_c[j:]]
                        total_cost = cum_c[-1]
                        total_time = cum_t[-1]
                        shortcuts += 1
                        improved = True
                        break
                else:
                    # Dynamic environment: re-validate suffix under shifted arrival times
                    cand_poses = poses[: i + 1] + poses[j:]
                    cand_segs = segs[:i] + [(wid, tn, pn, qn, d_len)] + segs[j:]
                    suf_ok, new_tot_c, new_tot_t, suf_t, suf_c = _eval_chain_from(
                        i + 1, s_arr, ci + s_cost, cand_segs, cand_poses
                    )
                    if suf_ok and new_tot_c < total_cost - 1e-6:
                        poses = cand_poses
                        segs = cand_segs
                        cum_t = cum_t[: i + 1] + suf_t
                        cum_c = cum_c[: i + 1] + suf_c
                        total_cost = new_tot_c
                        total_time = new_tot_t
                        shortcuts += 1
                        improved = True
                        break

            if not improved:
                i += 1

        out_segs = [
            (poses[k][0], poses[k][1], poses[k][2], *segs[k]) for k in range(len(segs))
        ]
        return out_segs, total_cost, total_time, shortcuts

    def _reconstruct_dense_path(
        self,
        goal_parent: DubinsNode,
        goal_pt: np.ndarray,
        g_word: int,
        g_t: float,
        g_p: float,
        g_q: float,
        g_len: float,
        shortcut_deadline: float,
    ) -> Tuple[List[np.ndarray], float, float, int]:
        """Optionally shortcuts the coarse Dubins chain, then samples dense curved waypoints."""
        chain: List[DubinsNode] = []
        curr: Optional[DubinsNode] = goal_parent
        while curr is not None:
            chain.append(curr)
            curr = curr.parent
        chain.reverse()

        if self.enable_shortcutting and len(chain) >= 2:
            segs, final_cost, final_time, n_sc = self._shortcut_dubins_chain(
                chain, goal_pt, g_word, g_t, g_p, g_q, g_len, shortcut_deadline
            )
        else:
            segs = []
            for i in range(1, len(chain)):
                p = chain[i - 1]
                c = chain[i]
                segs.append((p.x, p.y, p.psi, c.edge_word, c.edge_t, c.edge_p, c.edge_q, c.edge_len))
            segs.append((goal_parent.x, goal_parent.y, goal_parent.psi, g_word, g_t, g_p, g_q, g_len))
            final_cost = float("nan")
            final_time = float("nan")
            n_sc = 0

        waypoints: List[np.ndarray] = [np.array([segs[0][0], segs[0][1]], dtype=np.float64)]
        for x0, y0, psi0, wid, tn, pn, qn, _ in segs:
            xs, ys, _, _ = dubins_sample_path(
                x0, y0, psi0, wid, tn, pn, qn, self._r_min_eff, self.output_ds_ft
            )
            for j in range(1, len(xs)):
                waypoints.append(np.array([xs[j], ys[j]], dtype=np.float64))

        return waypoints, final_cost, final_time, n_sc

    # -----------------------------------------------------------------------
    # Main Anytime Planning Entry Point
    # -----------------------------------------------------------------------

    def plan(
        self,
        start: Optional[np.ndarray] = None,
        t_start: float = 0.0,
        start_heading: Optional[float] = None,
    ) -> PlanResult:
        t0 = time.perf_counter()
        rng = Random(self.seed)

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
        self._cache_environment()

        start_pt = np.asarray(
            (start if start is not None else self.world.Start)[:2], dtype=np.float64
        )
        goal_pt = np.asarray(self.world.Goal[:2], dtype=np.float64)

        if not self.world.is_collision_free(point=start_pt, inflate=self.SM):
            return PlanResult(plan=[], success=False, info={"reason": "Start node invalid."})
        if not self.world.is_collision_free(point=goal_pt, inflate=self.SM):
            return PlanResult(plan=[], success=False, info={"reason": "Goal node invalid."})

        if start_heading is None:
            dx_sg = goal_pt[0] - start_pt[0]
            dy_sg = goal_pt[1] - start_pt[1]
            psi0 = math.atan2(dy_sg, dx_sg) if math.hypot(dx_sg, dy_sg) > 1e-6 else 0.0
        else:
            psi0 = wrap_pi(float(start_heading))

        start_node = DubinsNode(start_pt[0], start_pt[1], psi0)
        start_node.time = float(t_start)
        start_node.cost = 0.0

        # Preallocated NumPy array for fast vectorized nearest/near queries
        max_nodes = self.max_iter + 2
        node_xy = np.empty((max_nodes, 2), dtype=np.float64)
        node_xy[0] = start_pt
        nodes: List[DubinsNode] = [start_node]
        n_nodes = 1

        goal_conn_rad = (
            float(self.goal_connect_radius)
            if self.goal_connect_radius is not None
            else max(2.5 * self.step_size, 2.5 * self._r_min_eff)
        )
        max_edge_len = self.max_edge_len_factor * self.search_radius
        sr_sq = self.search_radius * self.search_radius

        # Track candidate goal connections as (node, word, t, p, q, len)
        goal_candidates: List[Tuple[DubinsNode, int, float, float, float, float]] = []

        # Iteration 0 direct free-heading connection attempt (start -> goal)
        g_len0, g_w0, g_t0, g_p0, g_q0, _ = dubins_free_terminal_heading(
            start_node.x, start_node.y, start_node.psi, goal_pt[0], goal_pt[1], self._r_min_eff
        )
        g_ok0, _, _ = self.evaluate_dubins_edge(start_node, g_w0, g_t0, g_p0, g_q0, g_len0)
        if g_ok0:
            goal_candidates.append((start_node, g_w0, g_t0, g_p0, g_q0, g_len0))

        # Reserve finalization + shortcutting margin so total plan() wall-clock stays <= max_time
        final_margin = (self.shortcut_budget_s + 0.010) if self.enable_shortcutting else 0.012
        search_deadline = t0 + max(0.01, self.max_time - final_margin)
        it_completed = 0
        for it in range(self.max_iter):
            if time.perf_counter() >= search_deadline:
                break
            it_completed = it + 1

            sx, sy, is_goal = self._sample_xy(rng)

            # Vectorized Euclidean nearest neighbor
            d_sq = (node_xy[:n_nodes, 0] - sx) ** 2 + (node_xy[:n_nodes, 1] - sy) ** 2
            nearest_idx = int(np.argmin(d_sq))
            nearest = nodes[nearest_idx]

            s_psi = self._assign_sample_heading(rng, nearest, sx, sy, is_goal)

            # Dubins steer with arc-length truncation at step_size
            xn, yn, psin, arc_len, wid, t_tr, p_tr, q_tr = dubins_steer_truncate(
                nearest.x,
                nearest.y,
                nearest.psi,
                sx,
                sy,
                s_psi,
                self._r_min_eff,
                self.step_size,
            )
            if arc_len < 1e-6:
                continue

            is_free, edge_cost, arr_time = self.evaluate_dubins_edge(
                nearest, wid, t_tr, p_tr, q_tr, arc_len
            )
            if not is_free:
                continue

            new_node = DubinsNode(xn, yn, psin)
            new_node.parent = nearest
            new_node.cost = nearest.cost + edge_cost
            new_node.time = arr_time
            new_node.edge_word = wid
            new_node.edge_t = t_tr
            new_node.edge_p = p_tr
            new_node.edge_q = q_tr
            new_node.edge_len = arc_len

            # Vectorized neighbor search within search_radius (capped for T_max compliance)
            nd_sq = (node_xy[:n_nodes, 0] - xn) ** 2 + (node_xy[:n_nodes, 1] - yn) ** 2
            near_idxs = np.flatnonzero(nd_sq <= sr_sq)
            if len(near_idxs) > self.max_near_neighbors:
                part = np.argpartition(nd_sq[near_idxs], self.max_near_neighbors)[: self.max_near_neighbors]
                near_idxs = near_idxs[part]
            near_nodes = [nodes[int(idx)] for idx in near_idxs]

            self._choose_parent(new_node, near_nodes, max_edge_len)
            nodes.append(new_node)
            node_xy[n_nodes, 0] = xn
            node_xy[n_nodes, 1] = yn
            n_nodes += 1

            self._rewire(new_node, near_nodes, max_edge_len)

            # Free-terminal-heading goal connection check
            if math.hypot(goal_pt[0] - xn, goal_pt[1] - yn) <= goal_conn_rad:
                gl, gw, gt, gp, gq, _ = dubins_free_terminal_heading(
                    xn, yn, psin, goal_pt[0], goal_pt[1], self._r_min_eff
                )
                g_ok, _, _ = self.evaluate_dubins_edge(new_node, gw, gt, gp, gq, gl)
                if g_ok:
                    goal_candidates.append((new_node, gw, gt, gp, gq, gl))

        # Final selection over goal candidates sorted by lower-bound total cost
        best_tuple = None
        best_cost = float("inf")
        best_arr_time = float("inf")
        inv_v = 1.0 / self.vehicle_speed

        goal_candidates.sort(key=lambda item: item[0].cost + self.w_dis * (item[5] * inv_v))
        for cand_node, gw, gt, gp, gq, gl in goal_candidates:
            if cand_node.cost + self.w_dis * (gl * inv_v) >= best_cost:
                break
            g_ok, g_cost, g_time = self.evaluate_dubins_edge(cand_node, gw, gt, gp, gq, gl)
            if g_ok and (cand_node.cost + g_cost < best_cost):
                best_cost = cand_node.cost + g_cost
                best_arr_time = g_time
                best_tuple = (cand_node, gw, gt, gp, gq, gl)

        elapsed = time.perf_counter() - t0

        if best_tuple is not None:
            g_parent, gw, gt, gp, gq, gl = best_tuple
            sc_deadline = t0 + max(0.01, self.max_time - 0.005)
            path, sc_cost, sc_time, n_sc = self._reconstruct_dense_path(
                g_parent, goal_pt, gw, gt, gp, gq, gl, sc_deadline
            )
            elapsed = time.perf_counter() - t0
            final_cost = sc_cost if math.isfinite(sc_cost) else best_cost
            final_time = sc_time if math.isfinite(sc_time) else best_arr_time
            return PlanResult(
                plan=path,
                success=True,
                info={
                    "iterations": it_completed,
                    "nodes": n_nodes,
                    "compute_time": elapsed,
                    "path_len": len(path),
                    "cost": final_cost,
                    "arrival_time": final_time,
                    "r_min_plan_ft": self._r_min_eff,
                    "shortcuts_accepted": n_sc,
                },
            )

        return PlanResult(
            plan=[],
            success=False,
            info={
                "reason": f"Failed to find Dubins path in {it_completed} iters ({elapsed:.3f}s).",
                "iterations": it_completed,
                "nodes": n_nodes,
                "compute_time": elapsed,
            },
        )
