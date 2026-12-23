from __future__ import annotations

import os

# Must be set BEFORE importing numpy / scipy / matplotlib for clean single-threaded
# timing and headless execution on a server.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")


import matplotlib
matplotlib.use("Agg")

import argparse
import gc
import json
import logging
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from BenchmarkRunner import PlannerSpec, WorldGenConfig, run_planner_benchmark
from RiskAwareRRTStar import RiskAwareRRTStar_Planner
from DubinsRiskAwareRRTStar import DubinsRiskAwareRRTStar_Planner
from Run_DynamicsCampaign1 import run_campaign1
from Run_DynamicsCampaign3 import run_campaign3
from Run_MonteCarlo import configure_logging
from SimpleAStar import AStarGridPlanner
from SimpleRRT import RRT_Planner
from SimpleRRTStar import RRTStar_Planner
from VerifyDynamic_Layer1 import run_layer1_crossing
from Agent import VehicleConfig


# Locked paper-wide parameters (single source of truth)
LOCKED_W_RISK = 2.0
AGENT_SPEED = 40.0
STATIC_DCLEAR = 100.0
STATIC_MAX_TIME_CAP = 60.0   # Strictly iteration-capped at max_iter=10000; valid JSON


def _static_world_cfg() -> WorldGenConfig:
    return WorldGenConfig(
        bounds=((0.0, 6076.0), (0.0, 6076.0)),
        start=np.array([10.0, 10.0], dtype=np.float64),
        goal=np.array([6000.0, 6000.0], dtype=np.float64),
        num_obstacles=(20, 50),
        radius_range=(100.0, 300.0),
        start_goal_clearance=250.0,
        min_obstacle_gap=50.0,
        allow_overlap=False,
    )


def run_campaign0_weight_sweep(n_trials: int, out_root: Path, vehicle_cfg: VehicleConfig, use_dubins: bool = False, dubins_step: float = 90.0, dubins_radius: float = 240.0) -> Path:
    common_rrt = {
        "step_size": 50.0,
        "max_iter": 10000,
        "search_radius": 120.0,
        "collision_step": 10.0,
        "SM": 10.0,
    }
    planners = [
        PlannerSpec("RRT* (step=50)", RRTStar_Planner, {**common_rrt}),
        *[
            PlannerSpec(
                f"Risk-Aware RRT* (w_risk={w})",
                RiskAwareRRTStar_Planner,
                {
                    **common_rrt,
                    "max_time": STATIC_MAX_TIME_CAP,
                    "vehicle_speed": AGENT_SPEED,
                    "static_dclear": STATIC_DCLEAR,
                    "w_risk": w,
                },
            )
            for w in (0.0, 0.5, 1.0, 2.0, 3.5, 10.0, 25.0, 50.0)
        ],
    ]

    if use_dubins:
        planners.extend([
            PlannerSpec(
                f"Dubins Risk-Aware RRT* (w_risk={w})",
                DubinsRiskAwareRRTStar_Planner,
                {
                    **common_rrt,
                    "step_size": dubins_step,
                    "max_time": STATIC_MAX_TIME_CAP,
                    "search_radius": dubins_radius,
                    "vehicle_radius": vehicle_cfg.radius_ft,
                    "vehicle_speed": AGENT_SPEED,
                    "planner_bank_limit_deg": vehicle_cfg.planner_bank_limit_deg,
                    "static_dclear": STATIC_DCLEAR,
                    "w_risk": w,
                },
            )
            for w in (0.0, 0.5, 1.0, 2.0, 3.5, 10.0, 25.0, 50.0)
        ])

    _, run_dir = run_planner_benchmark(
        world_cfg=_static_world_cfg(),
        planners=planners,
        num_iterations=n_trials,
        base_seed=0,
        agent_speed=AGENT_SPEED,
        max_time=300.0,
        case_name="C0_Risk_Weight_Sweep",
        risk_resolution=1.0,
        static_dclear=STATIC_DCLEAR,
        exposure_threshold=0.0,
        baseline_planner=planners[0].name,
        generate_plots=True,
        output_root=out_root,
        log_per_run=False,
        vehicle_cfg=vehicle_cfg,
    )
    return Path(run_dir)


def run_campaign1_static_holdout(n_trials: int, out_root: Path, vehicle_cfg: VehicleConfig, use_dubins: bool = False,
                                 dubins_step: float = 90.0, dubins_radius: float = 240.0) -> Path:
    planners = [
        PlannerSpec("A* (res=10)", AStarGridPlanner, {"resolution": 10.0, "SM": 10.0, "vehicle_radius": 0.0}),
        PlannerSpec("A* (res=25)", AStarGridPlanner, {"resolution": 25.0, "SM": 10.0, "vehicle_radius": 0.0}),
        PlannerSpec(
            "RRT (step=50)",
            RRT_Planner,
            {"step_size": 50.0, "max_iter": 10000, "SM": 10.0, "collision_step": 10.0},
        ),
        PlannerSpec(
            "RRT* (step=50.0)",
            RRTStar_Planner,
            {"step_size": 50.0, "max_iter": 10000, "search_radius": 120.0, "collision_step": 10.0, "SM": 10.0},
        ),
        PlannerSpec(
            "Risk-Aware RRT* (step=25.0)",
            RiskAwareRRTStar_Planner,
            {
                "step_size": 25.0,
                "max_iter": 10000,
                "max_time": STATIC_MAX_TIME_CAP,
                "search_radius": 80.0,
                "vehicle_speed": AGENT_SPEED,
                "static_dclear": STATIC_DCLEAR,
                "w_risk": LOCKED_W_RISK,
                "collision_step": 10.0,
                "SM": 10.0,
            },
        ),
        PlannerSpec(
            "Risk-Aware RRT* (step=50.0)",
            RiskAwareRRTStar_Planner,
            {
                "step_size": 50.0,
                "max_iter": 10000,
                "max_time": STATIC_MAX_TIME_CAP,
                "search_radius": 120.0,
                "vehicle_speed": AGENT_SPEED,
                "static_dclear": STATIC_DCLEAR,
                "w_risk": LOCKED_W_RISK,
                "collision_step": 10.0,
                "SM": 10.0,
            },
        ),
    ]

    if use_dubins:
        planners.append(
            PlannerSpec(
                "Dubins Risk-Aware RRT* (step=90.0)",
                DubinsRiskAwareRRTStar_Planner,
                {
                    "step_size": dubins_step,
                    "max_iter": 10000,
                    "max_time": STATIC_MAX_TIME_CAP,
                    "search_radius": dubins_radius,
                    "vehicle_radius": vehicle_cfg.radius_ft,
                    "vehicle_speed": AGENT_SPEED,
                    "planner_bank_limit_deg": vehicle_cfg.planner_bank_limit_deg,
                    "static_dclear": STATIC_DCLEAR,
                    "w_risk": LOCKED_W_RISK,
                    "collision_step": 10.0,
                    "SM": 10.0,
                },
            )
        )

    _, run_dir = run_planner_benchmark(
        world_cfg=_static_world_cfg(),
        planners=planners,
        num_iterations=n_trials,
        base_seed=1000,
        agent_speed=AGENT_SPEED,
        max_time=300.0,
        case_name="C1_STATIC_CLUTTER_BENCHMARK",
        risk_resolution=1.0,
        static_dclear=STATIC_DCLEAR,
        exposure_threshold=0.0,
        baseline_planner=planners[0].name,
        generate_plots=True,
        output_root=out_root,
        log_per_run=False,
        vehicle_cfg=vehicle_cfg,
    )
    return Path(run_dir)


def run_dynamic_layer1(out_root: Path, vehicle_cfg: VehicleConfig, use_dubins: bool = False, dubins_step: float = 90.0, dubins_radius: float = 240.0) -> Path:
    fig_dir = out_root / "C2a_Layer1_Verification"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if use_dubins:
        from VerifyDubins_Layer1 import run_dubins_layer1_crossing
        run_dubins_layer1_crossing(save_dir=fig_dir, show=False, vehicle_cfg=vehicle_cfg)
    else:
        run_layer1_crossing(save_dir=fig_dir, show=False, vehicle_cfg=vehicle_cfg)
    return fig_dir


def run_campaign2_crossing(n_trials: int, out_root: Path, vehicle_cfg: VehicleConfig, use_dubins: bool = False, dubins_step: float = 90.0, dubins_radius: float = 240.0) -> Path:
    return Path(
        run_campaign1(
            n_trials=n_trials,
            base_seed=2000,
            output_root=out_root,
            show_plot=False,
            vehicle_cfg=vehicle_cfg,
            use_dubins=use_dubins,
            dubins_step=dubins_step,
            dubins_radius=dubins_radius
        )
    )


def run_campaign3_clutter_multi(n_trials: int, out_root: Path, vehicle_cfg: VehicleConfig, use_dubins: bool = False, dubins_step: float = 90.0, dubins_radius: float = 240.0) -> Path:
    return Path(
        run_campaign3(
            n_trials=n_trials,
            base_seed=5000,
            output_root=out_root,
            show_plot=False,
            vehicle_cfg=vehicle_cfg,
            use_dubins=use_dubins,
            dubins_step=dubins_step,
            dubins_radius=dubins_radius
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Consecutive SciTech benchmark suite runner.")
    parser.add_argument("--trials", type=int, default=10, help="Trials per level/campaign (use 100 for final run).")
    parser.add_argument("--tag", type=str, default="SERVER_CLEAN", help="Suffix tag for master output folder.")
    parser.add_argument("--vehicle", type=str, choices=("quad", "fixed_wing"), default="quad", help="Vehicle type for dynamic campaigns.")
    parser.add_argument("--speed", type=float, default=AGENT_SPEED, help="Vehicle speed (fps) for dynamic campaigns.")
    parser.add_argument("--bank-limit", type=float, default=30.0, help="Bank limit (deg) for fixed-wing vehicle.")
    parser.add_argument("--planner-bank-limit", type=float, default=25.0, help="Planner bank limit (deg) for fixed-wing vehicle.")
    parser.add_argument("--l1-lookahead", type=float, default=105.0, help="L1 Guidance lookahead distance (ft) for fixed-wing vehicle.")
    parser.add_argument("--roll-tau", type=float, default=0.0, help="Roll time constant (s) for fixed-wing vehicle.")
    parser.add_argument("--campaigns", nargs='+', default=None, help="Optional list of campaigns to run (default: all)")
    parser.add_argument(
        "--planner",
        type=str,
        choices=("holonomic", "dubins"),
        default="holonomic",
        help="Planner family for dynamic campaigns (and Dubins inclusion in C1).",
    )
    parser.add_argument("--dubins-step", type=float, default=90.0, help="Dubins step_size [ft].")
    parser.add_argument("--dubins-radius", type=float, default=240.0, help="Dubins search_radius [ft].")
    args = parser.parse_args()

    vehicle_cfg = VehicleConfig(
        vehicle_type=args.vehicle,
        cruise_speed_fps=args.speed,
        bank_limit_deg=args.bank_limit,
        planner_bank_limit_deg=args.planner_bank_limit,
        l1_lookahead_ft=args.l1_lookahead,
        roll_time_const_s=args.roll_tau,
    )

    configure_logging(logging.INFO)

    for noisy_logger in ("fontTools", "matplotlib", "PIL"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    use_dubins = (args.planner == "dubins")
    session_dir = (
        Path(__file__).resolve().parent
        / "results"
        / f"{stamp}_{args.vehicle}_{args.planner}_{args.tag}_n{args.trials}"
    )
    session_dir.mkdir(parents=True, exist_ok=True)


    manifest = {
        "started_at": datetime.now().isoformat(),
        "trials_per_campaign": args.trials,
        "locked_w_risk": LOCKED_W_RISK,
        "planner_mode": args.planner,
        "vehicle_cfg": vehicle_cfg.to_dict(),
        "dubins_cfg": {"step_size": args.dubins_step, "search_radius": args.dubins_radius} if use_dubins else None,
        "environment": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "campaigns": {},
    }

    suite = [
        ("Campaign0_WeightSweep",   lambda: run_campaign0_weight_sweep(args.trials, session_dir, vehicle_cfg, use_dubins, args.dubins_step, args.dubins_radius)),
        ("Campaign1_StaticHoldout", lambda: run_campaign1_static_holdout(args.trials, session_dir, vehicle_cfg, use_dubins, args.dubins_step, args.dubins_radius)),
        ("DynamicVerify_Layer1",    lambda: run_dynamic_layer1(session_dir, vehicle_cfg, use_dubins, args.dubins_step, args.dubins_radius)),
        ("Campaign2_CrossingSweep", lambda: run_campaign2_crossing(args.trials, session_dir, vehicle_cfg, use_dubins, args.dubins_step, args.dubins_radius)),
        ("Campaign3_ClutterMulti",  lambda: run_campaign3_clutter_multi(args.trials, session_dir, vehicle_cfg, use_dubins, args.dubins_step, args.dubins_radius)),
    ]

    if args.campaigns:
        selected = set(args.campaigns)
        suite = [(name, fn) for name, fn in suite if name in selected]

    t_suite_0 = time.perf_counter()
    for name, fn in suite:
        logging.info(f"========== STARTING {name} (n={args.trials}) ==========")
        t0 = time.perf_counter()
        out_path = fn()
        elapsed = time.perf_counter() - t0
        manifest["campaigns"][name] = {
            "elapsed_s": round(elapsed, 2),
            "output_dir": str(out_path),
        }
        # Save manifest after every stage so partial progress is always recorded
        (session_dir / "server_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logging.info(f"========== FINISHED {name} in {elapsed:.1f} s -> {out_path} ==========")

        plt.close("all")
        gc.collect()

    manifest["finished_at"] = datetime.now().isoformat()
    manifest["total_elapsed_s"] = round(time.perf_counter() - t_suite_0, 2)
    (session_dir / "server_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info(f"ALL CAMPAIGNS COMPLETE in {manifest['total_elapsed_s']:.1f} s | Session: {session_dir}")


if __name__ == "__main__":
    main()