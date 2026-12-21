"""
Stage 1 Unit Verification for DubinsAgent and VehicleConfig.

Verifies vehicle plant kinematics, bank-angle turn-rate limits, L1 guidance
tracking, anti-orbiting behavior, and commit-pose forward propagation before
connecting any path planner.

Run from Scitech_Things/Simplify/:
    python Verify_Dubins_Unit.py
    python Verify_Dubins_Unit.py --no-plot
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from Agent import DubinsAgent
from SimpleWorld import World

try:
    from Agent import VehicleConfig
except ImportError:
    from VehicleConfig import VehicleConfig


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _make_empty_world(
    start: np.ndarray,
    goal: np.ndarray,
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((-1000.0, 1500.0), (-1000.0, 1500.0)),
) -> World:
    return World(
        Bounds=bounds,
        Start=np.asarray(start[:2], dtype=np.float64).copy(),
        Goal=np.asarray(goal[:2], dtype=np.float64).copy(),
        Obstacles=[],
        Traffic=[],
    )


def _make_dubins_agent(
    start: np.ndarray,
    goal: np.ndarray,
    cfg: VehicleConfig,
    heading: float = 0.0,
) -> DubinsAgent:
    world = _make_empty_world(start, goal)
    agent = DubinsAgent(
        position=np.asarray(start[:2], dtype=np.float64).copy(),
        velocity=np.zeros(2, dtype=np.float64),
        current_trgt=np.asarray(goal[:2], dtype=np.float64).copy(),
        world=world,
        planner=None,
        vehicle_cfg=cfg,
        heading=heading,
    )
    # Prevent step() from attempting to invoke a planner during unit tests
    agent.planner_timeout = True
    return agent


def _rollout_closed_loop(
    agent: DubinsAgent,
    waypoints: List[np.ndarray],
    dt: float = 0.05,
    max_time: float = 45.0,
    goal_tol: float = 10.0,
) -> Dict[str, np.ndarray | float | bool]:
    agent.set_plan(waypoints, dt=dt)
    goal = np.asarray(waypoints[-1][:2], dtype=np.float64)

    traj = [agent.position.copy()]
    times = [0.0]
    ctes = [0.0]
    omegas = [0.0]
    headings = [agent.heading]

    reached = False
    n_steps = int(round(max_time / dt))
    for k in range(1, n_steps + 1):
        agent.step(dt=dt)
        traj.append(agent.position.copy())
        times.append(k * dt)
        ctes.append(float(agent.last_cte_ft))
        omegas.append(float(agent.omega))
        headings.append(float(agent.heading))
        if float(np.linalg.norm(agent.position - goal)) <= goal_tol:
            reached = True
            break

    traj_arr = np.asarray(traj, dtype=np.float64)
    cte_arr = np.asarray(ctes, dtype=np.float64)
    omega_arr = np.asarray(omegas, dtype=np.float64)
    sat_frac = float(np.mean(np.abs(omega_arr[1:]) >= 0.99 * agent.omega_max)) if len(omega_arr) > 1 else 0.0

    return {
        "reached": reached,
        "traj": traj_arr,
        "times": np.asarray(times, dtype=np.float64),
        "ctes": cte_arr,
        "omegas": omega_arr,
        "headings": np.asarray(headings, dtype=np.float64),
        "cte_max": float(np.max(cte_arr)),
        "cte_mean": float(np.mean(cte_arr)),
        "sat_frac": sat_frac,
        "final_dist": float(np.linalg.norm(traj_arr[-1] - goal)),
    }


# ---------------------------------------------------------------------------
# Stage 1 Deterministic Unit Tests
# ---------------------------------------------------------------------------

def test_1_straight_line(cfg: VehicleConfig, dt: float = 0.05) -> Tuple[bool, str, dict]:
    """Zero-input kinematics: verify exact displacement V*T, constant speed, zero heading drift."""
    duration = 10.0
    n_steps = int(round(duration / dt))
    psi0 = math.radians(35.0)
    agent = _make_dubins_agent(np.array([0.0, 0.0]), np.array([500.0, 500.0]), cfg, heading=psi0)

    speeds = []
    for _ in range(n_steps):
        agent.step_kinematics(0.0, dt)
        speeds.append(float(np.linalg.norm(agent.velocity)))

    expected = np.array([cfg.cruise_speed_fps * duration * math.cos(psi0),
                         cfg.cruise_speed_fps * duration * math.sin(psi0)])
    pos_err = float(np.linalg.norm(agent.position - expected))
    hdg_err = abs(_wrap_angle(agent.heading - psi0))
    spd_err = float(np.max(np.abs(np.asarray(speeds) - cfg.cruise_speed_fps)))

    passed = (pos_err < 1e-6) and (hdg_err < 1e-9) and (spd_err < 1e-9)
    summary = f"pos_err={pos_err:.2e} ft, hdg_err={hdg_err:.2e} rad, spd_err={spd_err:.2e} ft/s"
    return passed, summary, {}


def test_2_max_bank_orbits(cfg: VehicleConfig, dt: float = 0.05) -> Tuple[bool, str, dict]:
    """Max-bank full left/right orbits: verify R_min, zero outward spiral, closure, and |omega| <= omega_max."""
    t_orbit = 2.0 * math.pi / cfg.omega_max_plant
    n_full = int(math.floor(t_orbit / dt))
    dt_rem = t_orbit - n_full * dt

    orbit_data = {}
    max_r_err = 0.0
    max_close_err = 0.0
    max_hdg_err = 0.0
    max_omega_viol = 0.0

    for label, sign in [("left", +1.0), ("right", -1.0)]:
        agent = _make_dubins_agent(np.array([0.0, 0.0]), np.array([100.0, 0.0]), cfg, heading=0.0)
        # Deliberately command 1.5x omega_max to verify clamping
        cmd = sign * 1.5 * cfg.omega_max_plant
        pts = [agent.position.copy()]

        for _ in range(n_full):
            agent.step_kinematics(cmd, dt)
            pts.append(agent.position.copy())
            max_omega_viol = max(max_omega_viol, abs(agent.omega) - cfg.omega_max_plant)
        if dt_rem > 1e-12:
            agent.step_kinematics(cmd, dt_rem)
            pts.append(agent.position.copy())
            max_omega_viol = max(max_omega_viol, abs(agent.omega) - cfg.omega_max_plant)

        pts_arr = np.asarray(pts, dtype=np.float64)
        expected_center = np.array([0.0, sign * cfg.r_min_plant], dtype=np.float64)
        radii = np.linalg.norm(pts_arr - expected_center[None, :], axis=1)
        r_err = float(np.max(np.abs(radii - cfg.r_min_plant)))
        close_err = float(np.linalg.norm(pts_arr[-1] - pts_arr[0]))
        hdg_err = abs(_wrap_angle(agent.heading - 0.0))

        max_r_err = max(max_r_err, r_err)
        max_close_err = max(max_close_err, close_err)
        max_hdg_err = max(max_hdg_err, hdg_err)
        orbit_data[label] = pts_arr

    passed = (
        max_r_err < 1e-4
        and max_close_err < 1e-4
        and max_hdg_err < 1e-6
        and max_omega_viol <= 1e-12
    )
    summary = (
        f"R_min={cfg.r_min_plant:.2f} ft, max_r_err={max_r_err:.2e} ft, "
        f"close_err={max_close_err:.2e} ft, omega_viol={max_omega_viol:.2e}"
    )
    return passed, summary, orbit_data


def test_3_hairpin_anti_orbit(cfg: VehicleConfig, dt: float = 0.05) -> Tuple[bool, str, dict]:
    """Inside-turn-circle hairpin: vertex 40 ft abeam (< 2*R_min). Confirm clean exit & goal arrival."""
    waypoints = [
        np.array([0.0, 0.0]),
        np.array([200.0, 0.0]),
        np.array([200.0, 40.0]),
        np.array([0.0, 40.0]),
        np.array([-400.0, 40.0]),
    ]
    agent = _make_dubins_agent(waypoints[0], waypoints[-1], cfg, heading=0.0)
    res = _rollout_closed_loop(agent, waypoints, dt=dt, max_time=45.0, goal_tol=10.0)

    # Confirm convergence onto final outbound leg (last 10 ticks should have small CTE)
    tail_cte = float(np.mean(res["ctes"][-10:])) if len(res["ctes"]) >= 10 else float("inf")
    passed = bool(res["reached"]) and (tail_cte < 2.0)
    summary = (
        f"reached={res['reached']}, final_dist={res['final_dist']:.2f} ft, "
        f"tail_cte={tail_cte:.2f} ft, max_cte={res['cte_max']:.1f} ft"
    )
    return passed, summary, {"waypoints": np.asarray(waypoints), "res": res}


def test_4_sharp_vs_fillet_corner(cfg: VehicleConfig, dt: float = 0.05) -> Tuple[bool, str, dict]:
    """
    Compare a sharp 90-deg holonomic corner against a 25-deg-planned circular fillet (R_min_plan=106.7 ft).
    Sharp corner must trigger overshoot & actuator saturation; smooth fillet must track with zero saturation.
    """
    sharp_wps = [
        np.array([0.0, 0.0]),
        np.array([500.0, 0.0]),
        np.array([500.0, 500.0]),
    ]
    r_plan = cfg.r_min_plan
    cx, cy = 500.0 - r_plan, r_plan
    arc_angles = np.linspace(-0.5 * math.pi, 0.0, 32)
    fillet_wps = (
        [np.array([0.0, 0.0])]
        + [np.array([cx + r_plan * math.cos(a), cy + r_plan * math.sin(a)]) for a in arc_angles]
        + [np.array([500.0, 500.0])]
    )

    ag_sharp = _make_dubins_agent(sharp_wps[0], sharp_wps[-1], cfg, heading=0.0)
    res_sharp = _rollout_closed_loop(ag_sharp, sharp_wps, dt=dt, max_time=35.0, goal_tol=10.0)

    ag_fillet = _make_dubins_agent(fillet_wps[0], fillet_wps[-1], cfg, heading=0.0)
    res_fillet = _rollout_closed_loop(ag_fillet, fillet_wps, dt=dt, max_time=35.0, goal_tol=10.0)

    passed = (
        bool(res_sharp["reached"])
        and bool(res_fillet["reached"])
        and res_sharp["cte_max"] > 15.0
        and res_sharp["sat_frac"] > 0.0
        and res_fillet["cte_max"] < res_sharp["cte_max"]
        and res_fillet["cte_max"] < 15.0
        and res_fillet["sat_frac"] == 0.0
    )
    summary = (
        f"sharp(maxCTE={res_sharp['cte_max']:.1f} ft, sat={res_sharp['sat_frac']*100:.1f}%) vs "
        f"fillet_25deg(maxCTE={res_fillet['cte_max']:.1f} ft, sat={res_fillet['sat_frac']*100:.1f}%)"
    )
    return passed, summary, {
        "sharp_wps": np.asarray(sharp_wps),
        "fillet_wps": np.asarray(fillet_wps),
        "res_sharp": res_sharp,
        "res_fillet": res_fillet,
    }


def test_5_commit_rollout_consistency(cfg: VehicleConfig, dt: float = 0.05) -> Tuple[bool, str, dict]:
    """Verify predict_commit_state(t_buf, dt) matches actual closed-loop execution to machine precision."""
    r_plan = cfg.r_min_plan
    cx, cy = 500.0 - r_plan, r_plan
    arc_angles = np.linspace(-0.5 * math.pi, 0.0, 32)
    fillet_wps = (
        [np.array([0.0, 0.0])]
        + [np.array([cx + r_plan * math.cos(a), cy + r_plan * math.sin(a)]) for a in arc_angles]
        + [np.array([500.0, 500.0])]
    )

    agent = _make_dubins_agent(fillet_wps[0], fillet_wps[-1], cfg, heading=0.0)
    agent.set_plan(fillet_wps, dt=dt)

    # Fly into the middle of the turn (~10.5 s = 210 steps)
    for _ in range(210):
        agent.step(dt=dt)

    t_buf = 0.55
    n_buf = int(round(t_buf / dt))
    p_pred, psi_pred, prefix = agent.predict_commit_state(t_buf=t_buf, dt=dt)

    for _ in range(n_buf):
        agent.step(dt=dt)

    pos_err = float(np.linalg.norm(agent.position - p_pred))
    hdg_err = abs(_wrap_angle(agent.heading - psi_pred))
    passed = (pos_err < 1e-9) and (hdg_err < 1e-9) and (len(prefix) == n_buf + 1)
    summary = f"t_buf={t_buf:.2f}s ({n_buf} steps), pos_err={pos_err:.2e} ft, hdg_err={hdg_err:.2e} rad"
    return passed, summary, {}


# ---------------------------------------------------------------------------
# Diagnostic Plot
# ---------------------------------------------------------------------------

def save_diagnostic_figure(
    cfg: VehicleConfig,
    orbit_data: dict,
    hairpin_data: dict,
    corner_data: dict,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))

    # Panel (a): Max-bank left/right orbits
    ax = axes[0, 0]
    ax.plot(orbit_data["left"][:, 0], orbit_data["left"][:, 1], color="#1f78b4", lw=1.6, label="+omega_max (Left)")
    ax.plot(orbit_data["right"][:, 0], orbit_data["right"][:, 1], color="#d95f02", lw=1.6, ls="--", label="-omega_max (Right)")
    ax.scatter([0.0], [0.0], color="black", s=30, zorder=5, label="Start / Closure")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"(a) Max-Bank Orbits (R_min = {cfg.r_min_plant:.1f} ft)")
    ax.set_xlabel("X (ft)")
    ax.set_ylabel("Y (ft)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (b): Hairpin anti-orbiting
    ax = axes[0, 1]
    hwps = hairpin_data["waypoints"]
    htraj = hairpin_data["res"]["traj"]
    ax.plot(hwps[:, 0], hwps[:, 1], "k--", lw=1.2, label="Commanded Hairpin")
    ax.plot(htraj[:, 0], htraj[:, 1], color="#1b9e77", lw=1.6, label="DubinsAgent Flown")
    ax.scatter(hwps[0, 0], hwps[0, 1], color="green", s=35, zorder=5, label="Start")
    ax.scatter(hwps[-1, 0], hwps[-1, 1], color="red", marker="*", s=65, zorder=5, label="Goal")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("(b) Inside-Turn-Circle Hairpin Exit")
    ax.set_xlabel("X (ft)")
    ax.set_ylabel("Y (ft)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (c): Sharp 90-deg vs 25-deg fillet trajectories
    ax = axes[1, 0]
    swps = corner_data["sharp_wps"]
    fwps = corner_data["fillet_wps"]
    straj = corner_data["res_sharp"]["traj"]
    ftraj = corner_data["res_fillet"]["traj"]
    ax.plot(swps[:, 0], swps[:, 1], color="gray", ls=":", lw=1.2, label="Sharp 90 deg Ref")
    ax.plot(fwps[:, 0], fwps[:, 1], color="black", ls="--", lw=1.1, label="25 deg Fillet Ref")
    ax.plot(straj[:, 0], straj[:, 1], color="#d95f02", lw=1.6, label="Flown (Sharp Ref)")
    ax.plot(ftraj[:, 0], ftraj[:, 1], color="#1f78b4", lw=1.6, label="Flown (25 deg Fillet)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("(c) Sharp Corner vs. 25 deg Planned Fillet")
    ax.set_xlabel("X (ft)")
    ax.set_ylabel("Y (ft)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (d): CTE and turn-rate saturation time histories
    ax = axes[1, 1]
    rs = corner_data["res_sharp"]
    rf = corner_data["res_fillet"]
    ax.plot(rs["times"], rs["ctes"], color="#d95f02", lw=1.5, label="CTE: Sharp 90 deg")
    ax.plot(rf["times"], rf["ctes"], color="#1f78b4", lw=1.5, label="CTE: 25 deg Fillet")
    ax.axhline(10.0, color="red", ls=":", lw=1.0, label="Safety Margin (10 ft)")
    ax.set_title("(d) Cross-Track Error History")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-Track Error (ft)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved diagnostic figure to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Unit Verification for DubinsAgent.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving diagnostic PNG.")
    args = parser.parse_args()

    cfg = VehicleConfig(
        vehicle_type="fixed_wing",
        cruise_speed_fps=40.0,
        bank_limit_deg=30.0,
        planner_bank_limit_deg=25.0,
        l1_lookahead_ft=105.0,
        resample_ds_ft=5.0,
        roll_time_const_s=0.0,
    )

    print("=" * 94)
    print(
        f"Stage 1 DubinsAgent Unit Verification | V={cfg.cruise_speed_fps:.1f} ft/s | "
        f"Plant: phi={cfg.bank_limit_deg:.0f} deg (R_min={cfg.r_min_plant:.2f} ft) | "
        f"Plan: phi={cfg.planner_bank_limit_deg:.0f} deg (R_min={cfg.r_min_plan:.2f} ft)"
    )
    print("=" * 94)

    tests = [
        ("1. Straight-Line Kinematics", test_1_straight_line),
        ("2. Max-Bank Left/Right Orbits", test_2_max_bank_orbits),
        ("3. Hairpin Anti-Orbiting", test_3_hairpin_anti_orbit),
        ("4. Sharp 90 vs. 25 deg Fillet", test_4_sharp_vs_fillet_corner),
        ("5. Commit Rollout Consistency", test_5_commit_rollout_consistency),
    ]

    all_passed = True
    artifacts: Dict[str, dict] = {}
    for name, fn in tests:
        passed, summary, data = fn(cfg)
        status = "PASS" if passed else "FAIL"
        all_passed = all_passed and passed
        artifacts[name] = data
        print(f"[{status}] {name:<31} | {summary}")

    print("=" * 94)
    print(f"OVERALL VERDICT: {'ALL 5 UNIT TESTS PASSED' if all_passed else 'ONE OR MORE TESTS FAILED'}")
    print("=" * 94)

    if not args.no_plot:
        out_path = Path(__file__).resolve().parent / "figures" / "Verify_Dubins_Unit.png"
        save_diagnostic_figure(
            cfg=cfg,
            orbit_data=artifacts["2. Max-Bank Left/Right Orbits"],
            hairpin_data=artifacts["3. Hairpin Anti-Orbiting"],
            corner_data=artifacts["4. Sharp 90 vs. 25 deg Fillet"],
            out_path=out_path,
        )

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
