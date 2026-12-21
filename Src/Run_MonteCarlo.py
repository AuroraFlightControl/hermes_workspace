import logging
import sys
from pathlib import Path

import numpy as np

from BenchmarkRunner import PlannerSpec, WorldGenConfig, run_planner_benchmark
from RiskAwareRRTStar import RiskAwareRRTStar_Planner
from SimpleAStar import AStarGridPlanner
from SimpleLogger import ColoredFormatter
from SimpleRRT import RRT_Planner
from SimpleRRTStar import RRTStar_Planner

logging.getLogger("matplotlib").setLevel(logging.WARNING)

def configure_logging(level: int = logging.INFO) -> None:
    logger = logging.getLogger()
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColoredFormatter())
    logger.handlers.clear()
    logger.addHandler(handler)


def main() -> None:
    configure_logging(logging.INFO)

    # -----------------------------------------------------------------------
    # Shared Campaign Parameters (single source of truth for planner & oracle)
    # -----------------------------------------------------------------------
    CASE_NAME = "STATIC_CLUTTER_BENCHMARK"
    NUM_ITERATIONS = 10
    BASE_SEED = 00

    AGENT_SPEED = 40.0        # ft/s
    MAX_SIM_TIME = 300.0      # s
    STATIC_DCLEAR = 100.0     # ft (scaled to 6076x6076 ft domain & 50 ft step size)
    RISK_RESOLUTION = 1.0
    EXPOSURE_THRESHOLD = 0.0

    x_size = 6076.0
    y_size = 6076.0

    world_cfg = WorldGenConfig(
        bounds=((0.0, x_size), (0.0, y_size)),
        start=np.array([10.0, 10.0], dtype=np.float64),
        goal=np.array([6000.0, 6000.0], dtype=np.float64),
        num_obstacles=(20, 50),
        radius_range=(100.0, 300.0),
        start_goal_clearance=250.0,
        min_obstacle_gap=50.0,
        allow_overlap=False,
    )

    # -----------------------------------------------------------------------
    # Planners Under Test (first entry is used as the paired Wilcoxon baseline)
    # -----------------------------------------------------------------------
    planners = [
        PlannerSpec("A* (res=10)", AStarGridPlanner, {"resolution": 10.0, "SM": 10.0, "vehicle_radius": 0.0}),
        PlannerSpec("A* (res=25)", AStarGridPlanner, {"resolution": 25.0, "SM": 10.0, "vehicle_radius": 0.0}),
        PlannerSpec(
            "RRT (step=50)",
              RRT_Planner,
                {
                    "step_size": 50.0, 
                    "max_iter": 10000, 
                    "SM": 10.0, 
                    "collision_step": 10.0
                    }),
        PlannerSpec(
            "RRT* (step=50.0)",
            RRTStar_Planner,
            {
                "step_size": 50.0,
                "max_iter": 10000,
                "search_radius": 120.0,
                "collision_step": 10.0,
                "SM": 10.0
                
            }),
        PlannerSpec(
            "Risk-Aware RRT* (step=25.0)",
            RiskAwareRRTStar_Planner,
            {
                "step_size": 25.0,
                "max_iter": 10000,
                "search_radius": 80.0,
                "vehicle_speed": AGENT_SPEED,
                "static_dclear": STATIC_DCLEAR,
                "w_risk": 2.5,
                "collision_step": 10.0, 
                "SM": 10.0
            }),
        PlannerSpec(
            "Risk-Aware RRT* (step=50.0)",
            RiskAwareRRTStar_Planner,
            {
                "step_size": 50.0,
                "max_iter": 10000,
                "search_radius": 120.0,
                "vehicle_speed": AGENT_SPEED,
                "static_dclear": STATIC_DCLEAR,
                "w_risk": 2.5,
                "collision_step": 10.0, 
                "SM": 10.0
            }),
    ]

    # COMMON_RRT_KWARGS = {
    #     "step_size": 50.0,
    #     "max_iter": 10000,
    #     "search_radius": 120.0,   # Single source of truth for RRT* and Risk-Aware RRT*
    #     "collision_step": 10.0,
    #     "SM": 10.0,
    #     }

    # planners = [
    #     PlannerSpec("RRT* (step=50)", RRTStar_Planner, {**COMMON_RRT_KWARGS}),
    #     *[
    #         PlannerSpec(
    #             f"Risk-Aware RRT* (w_risk={w})",
    #             RiskAwareRRTStar_Planner,
    #             {
    #                 **COMMON_RRT_KWARGS,
    #                 "vehicle_speed": AGENT_SPEED,
    #                 "static_dclear": STATIC_DCLEAR,
    #                 "w_risk": w,
    #             },
    #         )
    #         for w in (0.0, 0.5, 1.0, 2.0, 3.5, 10.0, 25.0, 50.0)
    #     ]]

    results, run_dir = run_planner_benchmark(
        world_cfg=world_cfg,
        planners=planners,
        num_iterations=NUM_ITERATIONS,
        base_seed=BASE_SEED,
        agent_speed=AGENT_SPEED,
        max_time=MAX_SIM_TIME,
        case_name=CASE_NAME,
        risk_resolution=RISK_RESOLUTION,
        static_dclear=STATIC_DCLEAR,
        exposure_threshold=EXPOSURE_THRESHOLD,
        baseline_planner=planners[0].name,
        generate_plots=True,
        output_root=Path(__file__).resolve().parent / "results",
        log_per_run=False,
    )

    logging.info(f"Campaign complete. Artifacts written to: {run_dir}")


if __name__ == "__main__":
    main()