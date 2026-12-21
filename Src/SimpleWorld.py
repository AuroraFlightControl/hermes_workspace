from dataclasses import dataclass
import numpy as np
from typing import Optional
import logging

from SimpleObstacles import Obstacle


@dataclass
class World:
    Bounds: tuple[tuple[float, float], tuple[float, float]]
    Start:  np.ndarray
    Goal:   np.ndarray

    # Optional
    Obstacles:  Optional[list[Obstacle]] = None
    Traffic:    Optional[list[object]] = None
    Enviroment: Optional[object] = None

    def __post_init__(self):

        if not self.in_bounds(self.Start):
            logging.error("ERROR: Start not in Bounds")

        if not self.in_bounds(self.Goal):
            logging.error("ERROR: Goal not in Bounds")

    def in_bounds(self, point: np.ndarray) -> bool:
        # Determines if the canidate point is within bounds of the world
        x_lim = self.Bounds[0]
        y_lim = self.Bounds[1]

        return x_lim[0] <= point[0] <= x_lim[1] and y_lim[0] <= point[1] <= y_lim[1]


    def is_collision_free(self, point: np.ndarray, inflate: float = 0.0) -> bool:
            if not self.in_bounds(point=point):
                return False

            if self.Obstacles is not None:
                for obs in self.Obstacles:
                    if obs.contains(point=point, inflate=inflate):
                        return False

            return True