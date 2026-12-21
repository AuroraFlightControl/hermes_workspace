import heapq
import logging
import math
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from SimplePlanner import PlanResult
from SimpleWorld import World
from SImpleOccupyGrid import OccupyGrid


@dataclass
class AStarGridPlanner:
    world: World
    name: str = "A* Grid Planner"
    resolution: float = 0.5
    vehicle_radius: float = 1.0
    SM: float = 0.0
    connect8: bool = True
    pad_cell_radius: bool = True

    def search(self) -> PlanResult:
        """A* Search Algorithm with closed-set pruning and diagonal corner-cutting prevention."""
        moves4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        moves8 = moves4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        moves = moves8 if self.connect8 else moves4

        open_heap: List[tuple[float, tuple[int, int]]] = []
        heapq.heappush(open_heap, (self.heuristic(self.start_idx, self.goal_idx), self.start_idx))

        came_from: dict[tuple[int, int], Optional[tuple[int, int]]] = {self.start_idx: None}
        g_score: dict[tuple[int, int], float] = {self.start_idx: 0.0}
        closed: set[tuple[int, int]] = set()

        expansions = 0

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            expansions += 1

            if cur == self.goal_idx:
                path: List[np.ndarray] = []
                node: Optional[tuple[int, int]] = cur
                while node is not None:
                    path.append(self.Occupancy_Grid.to_point(node))
                    node = came_from[node]
                path.reverse()

                # Anchor exact start and goal coordinates so coarse grids don't stop short
                path[0] = self._start_point.copy()
                path[-1] = self.world.Goal.copy()

                return PlanResult(
                    plan=path,
                    success=True,
                    info={"expansions": expansions, "cost": g_score[cur]},
                )

            for di, dj in moves:
                nxt = (cur[0] + di, cur[1] + dj)

                if not self.Occupancy_Grid.in_bounds(nxt) or self.Occupancy_Grid.is_occupied(nxt):
                    continue

                # Prevent diagonal corner-cutting across adjacent occupied cells
                if di != 0 and dj != 0:
                    if (
                        self.Occupancy_Grid.is_occupied((cur[0] + di, cur[1]))
                        or self.Occupancy_Grid.is_occupied((cur[0], cur[1] + dj))
                    ):
                        continue

                if nxt in closed:
                    continue

                step_cost = self.resolution * (math.sqrt(2.0) if (di != 0 and dj != 0) else 1.0)
                ten_gscore = g_score[cur] + step_cost

                if nxt not in g_score or ten_gscore < g_score[nxt]:
                    came_from[nxt] = cur
                    g_score[nxt] = ten_gscore
                    f_score = ten_gscore + self.heuristic(a=nxt, b=self.goal_idx)
                    heapq.heappush(open_heap, (f_score, nxt))

        return PlanResult(
            plan=[],
            success=False,
            info={"reason": "No Path Found", "expansions": expansions},
        )

    def heuristic(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1]) * self.resolution

    def plan(self, start: Optional[np.ndarray] = None) -> PlanResult:
        start_time = time.perf_counter()
        self._start_point = np.asarray(start if start is not None else self.world.Start, dtype=float)
        eff_inflate = self.vehicle_radius + self.SM

        # Validate continuous start/goal before grid snapping
        if not self.world.in_bounds(self._start_point):
            return PlanResult(plan=[], success=False, info={"reason": "Start Position Out of Bounds"})
        if not self.world.is_collision_free(self._start_point, inflate=eff_inflate):
            return PlanResult(plan=[], success=False, info={"reason": "Start Position is Occupied"})

        if not self.world.in_bounds(self.world.Goal):
            return PlanResult(plan=[], success=False, info={"reason": "Goal Position Out of Bounds"})
        if not self.world.is_collision_free(self.world.Goal, inflate=eff_inflate):
            return PlanResult(plan=[], success=False, info={"reason": "Goal Position is Occupied"})

        self.Occupancy_Grid = OccupyGrid(
            world=self.world,
            resolution=self.resolution,
            inflate=eff_inflate,
            pad_cell_radius=self.pad_cell_radius,
        )
        self.Occupancy_Grid.build_grid()

        self.start_idx = self.Occupancy_Grid.to_idx(point=self._start_point)
        if not self.Occupancy_Grid.in_bounds(self.start_idx):
            return PlanResult(plan=[], success=False, info={"reason": "Start Position Out of Bounds"})
        if self.Occupancy_Grid.is_occupied(self.start_idx):
            return PlanResult(plan=[], success=False, info={"reason": "Start Position is Occupied (Grid Padding)"})

        self.goal_idx = self.Occupancy_Grid.to_idx(point=self.world.Goal)
        if not self.Occupancy_Grid.in_bounds(self.goal_idx):
            return PlanResult(plan=[], success=False, info={"reason": "Goal Position Out of Bounds"})
        if self.Occupancy_Grid.is_occupied(self.goal_idx):
            return PlanResult(plan=[], success=False, info={"reason": "Goal Position is Occupied (Grid Padding)"})

        result = self.search()
        comp_time = time.perf_counter() - start_time
        result.info["compute_time"] = comp_time
        logging.debug(f"Plan Result: {result.info} | Total time: {comp_time:.4f}s")
        return result