import math
from dataclasses import dataclass
import numpy as np

from SimpleObstacles import CircularObstacle, RectObstacle_Aligned
from SimpleWorld import World


@dataclass
class OccupyGrid:
    world: World
    resolution: float
    inflate: float = 0.0
    pad_cell_radius: bool = True  # Adds 0.5*sqrt(2)*resolution so free cells never touch obstacles

    def build_grid(self) -> None:
        self.x_min, self.x_max = self.world.Bounds[0]
        self.y_min, self.y_max = self.world.Bounds[1]

        self.x_size = int(np.ceil((self.x_max - self.x_min) / self.resolution))
        self.y_size = int(np.ceil((self.y_max - self.y_min) / self.resolution))

        self.grid = np.zeros((self.x_size, self.y_size), dtype=bool)
        self.mark_obstacles()

    def mark_obstacles(self) -> None:
        if not self.world.Obstacles:
            return

        cell_pad = (0.5 * math.sqrt(2.0) * self.resolution) if self.pad_cell_radius else 0.0
        eff_inflate = max(0.0, self.inflate) + cell_pad

        # Precompute 1D cell-center coordinates
        xs = self.x_min + (np.arange(self.x_size) + 0.5) * self.resolution
        ys = self.y_min + (np.arange(self.y_size) + 0.5) * self.resolution

        for obs in self.world.Obstacles:
            # Restrict checks to each obstacle's inflated bounding box
            c = np.asarray(obs.position(), dtype=float)
            r_bound = float(obs.radius()) + eff_inflate

            i_min = max(0, math.floor((c[0] - r_bound - self.x_min) / self.resolution) - 1)
            i_max = min(self.x_size - 1, math.ceil((c[0] + r_bound - self.x_min) / self.resolution) + 1)
            j_min = max(0, math.floor((c[1] - r_bound - self.y_min) / self.resolution) - 1)
            j_max = min(self.y_size - 1, math.ceil((c[1] + r_bound - self.y_min) / self.resolution) + 1)

            if i_min > i_max or j_min > j_max:
                continue

            sub_x = xs[i_min : i_max + 1]
            sub_y = ys[j_min : j_max + 1]

            if isinstance(obs, CircularObstacle):
                dx = sub_x[:, None] - obs.c[0]
                dy = sub_y[None, :] - obs.c[1]
                mask = (dx * dx + dy * dy) <= (obs.r + eff_inflate) ** 2
                self.grid[i_min : i_max + 1, j_min : j_max + 1] |= mask

            elif isinstance(obs, RectObstacle_Aligned):
                mask_x = (sub_x >= obs.xmin - eff_inflate) & (sub_x <= obs.xmax + eff_inflate)
                mask_y = (sub_y >= obs.ymin - eff_inflate) & (sub_y <= obs.ymax + eff_inflate)
                self.grid[i_min : i_max + 1, j_min : j_max + 1] |= mask_x[:, None] & mask_y[None, :]

            else:
                # Generic fallback for PolyObstacle or custom Obstacle implementations
                for ii, x in enumerate(sub_x, start=i_min):
                    for jj, y in enumerate(sub_y, start=j_min):
                        if not self.grid[ii, jj] and obs.contains(np.array([x, y]), inflate=eff_inflate):
                            self.grid[ii, jj] = True

    def to_idx(self, point: np.ndarray) -> tuple[int, int]:
        x_idx = math.floor((point[0] - self.x_min) / self.resolution)
        y_idx = math.floor((point[1] - self.y_min) / self.resolution)

        # Map points sitting exactly on the upper boundary to the last valid cell
        if point[0] == self.x_max:
            x_idx = self.x_size - 1
        if point[1] == self.y_max:
            y_idx = self.y_size - 1
        return (x_idx, y_idx)

    def to_point(self, idx: tuple[int, int]) -> np.ndarray:
        x = self.x_min + (idx[0] + 0.5) * self.resolution
        y = self.y_min + (idx[1] + 0.5) * self.resolution
        return np.array([x, y], dtype=float)

    def in_bounds(self, idx: tuple[int, int]) -> bool:
        return 0 <= idx[0] < self.x_size and 0 <= idx[1] < self.y_size

    def is_occupied(self, idx: tuple[int, int]) -> bool:
        if not self.in_bounds(idx):
            return True
        return bool(self.grid[idx[0], idx[1]])