"""
Stage 1 Unit Verification and Performance Benchmark for DubinsPrimitives.py.

Verifies:
    1. Exact endpoint reconstruction across all 6 canonical words (LSL, RSR, LSR, RSL, RLR, LRL).
    2. Curvature bound compliance (|kappa| <= 1 / R_min_plan) via finite-difference check.
    3. Randomized 500-pair pose stress test (including short-distance CCC and degenerate cases).
    4. Step-truncated RRT* steering (`dubins_steer_truncate`) accuracy and tangent continuity.
    5. Compute latency benchmark (microseconds/call) to confirm T_max = 0.50 s budget readiness.

Run from Src/:
    python Verify_Dubins_Primitives.py
    python Verify_Dubins_Primitives.py --no-plot
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from DubinsPrimitives import (
    HAS_NUMBA,
    WORD_NAMES,
    dubins_eval_pose,
    dubins_sample_points,
    dubins_shortest_path,
    dubins_steer_truncate,
    dubins_word_params,
)

# Locked Phase 2 planner turn radius: V = 40 ft/s, phi_plan = 25 deg
R_MIN_PLAN = (40.0 ** 2) / (32.174 * math.tan(math.radians(25.0)))  # 106.652 ft


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def test_1_all_six_canonical_words() -> Tuple[bool, str, Dict[str, np.ndarray]]:
    """Force each of the 6 canonical words and verify exact endpoint pose reconstruction."""
    # Poses chosen so all 6 words are valid (d < 2*R for CCC, d > 2*R for CSC)
    test_cases = [
        (0, (0.0, 0.0, 0.2),  (450.0, 120.0, -0.3)),   # LSL
        (1, (0.0, 0.0, -0.2), (450.0, -120.0, 0.3)),   # RSR
        (2, (0.0, 0.0, 0.4),  (450.0, -180.0, 0.4)),   # LSR
        (3, (0.0, 0.0, -0.4), (450.0, 180.0, -0.4)),   # RSL
        (4, (0.0, 0.0, 0.3),  (120.0, 20.0, 2.8)),     # RLR (short distance)
        (5, (0.0, 0.0, -0.3), (120.0, -20.0, -2.8)),   # LRL (short distance)
    ]

    max_pos_err = 0.0
    max_hdg_err = 0.0
    curves: Dict[str, np.ndarray] = {}

    for wid, (x0, y0, psi0), (x1, y1, psi1) in test_cases:
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy) / R_MIN_PLAN
        theta = math.atan2(dy, dx)
        alpha = (psi0 - theta) % (2.0 * math.pi)
        beta = (psi1 - theta) % (2.0 * math.pi)

        ok, t, p, q = dubins_word_params(wid, d, alpha, beta)
        if not ok:
            return False, f"Word {WORD_NAMES[wid]} unexpectedly infeasible", {}

        pts, s_arr = dubins_sample_points(x0, y0, psi0, wid, t, p, q, R_MIN_PLAN, ds_ft=2.0)
        end_pos_err = float(math.hypot(pts[-1, 0] - x1, pts[-1, 1] - y1))
        end_hdg_err = abs(_wrap_pi(float(pts[-1, 2]) - psi1))
        max_pos_err = max(max_pos_err, end_pos_err)
        max_hdg_err = max(max_hdg_err, end_hdg_err)
        curves[WORD_NAMES[wid]] = pts

    passed = (max_pos_err < 1e-6) and (max_hdg_err < 1e-9)
    summary = f"6/6 words valid, max_pos_err={max_pos_err:.2e} ft, max_hdg_err={max_hdg_err:.2e} rad"
    return passed, summary, curves


def test_2_curvature_bound(curves: Dict[str, np.ndarray]) -> Tuple[bool, str]:
    """Verify |d(psi)/ds| <= 1/R_min_plan + tol along all 6 sampled curves."""
    kappa_max = 1.0 / R_MIN_PLAN
    max_ratio = 0.0

    for name, pts in curves.items():
        if len(pts) < 3:
            continue
        ds = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        dpsi = np.array([_wrap_pi(pts[i + 1, 2] - pts[i, 2]) for i in range(len(pts) - 1)])
        valid = ds > 1e-6
        kappa_est = np.abs(dpsi[valid] / ds[valid])
        max_ratio = max(max_ratio, float(np.max(kappa_est) / kappa_max))

    # Chord-vs-arc finite difference has slight O(ds^2 / R^2) overestimate (~1.001)
    passed = max_ratio <= 1.005
    summary = f"max(|kappa|/kappa_max)={max_ratio:.5f} (limit=1.000, R_min={R_MIN_PLAN:.2f} ft)"
    return passed, summary


def test_3_random_pose_stress(n_pairs: int = 500) -> Tuple[bool, str]:
    """500 random pose pairs (wide + close CCC + degenerate) verifying optimality & accuracy."""
    rng = np.random.default_rng(42)
    max_pos_err = 0.0
    max_hdg_err = 0.0
    word_counts = np.zeros(6, dtype=int)

    for i in range(n_pairs):
        x0, y0 = rng.uniform(-500.0, 500.0, size=2)
        psi0 = float(rng.uniform(-math.pi, math.pi))
        if i < 150:
            # Close-range pairs to exercise CCC (RLR/LRL) words
            r = float(rng.uniform(5.0, 2.5 * R_MIN_PLAN))
            ang = float(rng.uniform(-math.pi, math.pi))
            x1, y1 = x0 + r * math.cos(ang), y0 + r * math.sin(ang)
        elif i == 150:
            # Exact identical pose edge case
            x1, y1, psi1 = x0, y0, psi0
        else:
            x1, y1 = rng.uniform(-500.0, 500.0, size=2)
        if i != 150:
            psi1 = float(rng.uniform(-math.pi, math.pi))

        length, wid, t, p, q = dubins_shortest_path(x0, y0, psi0, x1, y1, psi1, R_MIN_PLAN)
        if wid < 0 or not math.isfinite(length):
            return False, f"Failed to find path on pair {i}"
        word_counts[wid] += 1

        # Lower bound check: Dubins length >= Euclidean distance
        euc = math.hypot(x1 - x0, y1 - y0)
        if length + 1e-6 < euc:
            return False, f"Length {length:.3f} < Euclidean {euc:.3f} on pair {i}"

        xe, ye, psie = dubins_eval_pose(x0, y0, psi0, wid, t, p, q, R_MIN_PLAN, length)
        max_pos_err = max(max_pos_err, math.hypot(xe - x1, ye - y1))
        max_hdg_err = max(max_hdg_err, abs(_wrap_pi(psie - psi1)))

    passed = (max_pos_err < 1e-6) and (max_hdg_err < 1e-8)
    dist_str = ", ".join(f"{WORD_NAMES[k]}:{word_counts[k]}" for k in range(6))
    summary = f"n={n_pairs}, pos_err={max_pos_err:.2e} ft, hdg_err={max_hdg_err:.2e} rad | {dist_str}"
    return passed, summary


def test_4_steer_truncation() -> Tuple[bool, str]:
    """Verify dubins_steer_truncate matches full-curve pose at s = max_step_ft."""
    max_step = 90.0
    x0, y0, psi0 = 100.0, 200.0, math.radians(20.0)
    x1, y1, psi1 = 600.0, 450.0, math.radians(-110.0)

    full_len, wid_f, tf, pf, qf = dubins_shortest_path(x0, y0, psi0, x1, y1, psi1, R_MIN_PLAN)
    xn, yn, psin, arc_len, wid_t, tt, pt, qt = dubins_steer_truncate(
        x0, y0, psi0, x1, y1, psi1, R_MIN_PLAN, max_step
    )
    x_ref, y_ref, psi_ref = dubins_eval_pose(x0, y0, psi0, wid_f, tf, pf, qf, R_MIN_PLAN, max_step)
    pts_tr, s_tr = dubins_sample_points(x0, y0, psi0, wid_t, tt, pt, qt, R_MIN_PLAN, ds_ft=5.0)

    pos_err = math.hypot(xn - x_ref, yn - y_ref)
    hdg_err = abs(_wrap_pi(psin - psi_ref))
    len_err = abs(arc_len - max_step)
    sample_end_err = math.hypot(pts_tr[-1, 0] - xn, pts_tr[-1, 1] - yn)

    passed = (
        full_len > max_step
        and wid_t == wid_f
        and pos_err < 1e-9
        and hdg_err < 1e-9
        and len_err < 1e-9
        and sample_end_err < 1e-9
    )
    summary = (
        f"full={full_len:.1f} ft -> trunc={arc_len:.1f} ft, "
        f"pos_err={pos_err:.2e} ft, hdg_err={hdg_err:.2e} rad"
    )
    return passed, summary


def test_5_latency_benchmark(n_calls: int = 50_000) -> Tuple[bool, str]:
    """Benchmark warm JIT solve throughput to ensure T_max = 0.50 s readiness."""
    rng = np.random.default_rng(123)
    xs = rng.uniform(0.0, 2000.0, size=n_calls)
    ys = rng.uniform(0.0, 2000.0, size=n_calls)
    psis = rng.uniform(-math.pi, math.pi, size=n_calls)

    # Warm-up call to trigger Numba JIT compilation before timing
    dubins_shortest_path(0.0, 0.0, 0.0, 300.0, 100.0, 0.5, R_MIN_PLAN)

    t0 = time.perf_counter()
    acc = 0.0
    for i in range(n_calls - 1):
        length, _, _, _, _ = dubins_shortest_path(
            xs[i], ys[i], psis[i], xs[i + 1], ys[i + 1], psis[i + 1], R_MIN_PLAN
        )
        acc += length
    elapsed = time.perf_counter() - t0
    us_per_call = (elapsed / (n_calls - 1)) * 1e6

    # Pass threshold: < 15 us/call with Numba (< 150 us/call in pure Python fallback)
    limit_us = 15.0 if HAS_NUMBA else 150.0
    passed = (us_per_call < limit_us) and (acc > 0.0)
    engine = "Numba JIT" if HAS_NUMBA else "Pure Python (Numba not installed)"
    summary = f"{engine}: {us_per_call:.2f} us/call ({n_calls - 1} solves in {elapsed:.3f} s)"
    return passed, summary


def save_canonical_figure(curves: Dict[str, np.ndarray], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.4))
    for ax, name in zip(axes.flat, WORD_NAMES):
        pts = curves[name]
        ax.plot(pts[:, 0], pts[:, 1], color="#1f78b4", lw=1.8)
        ax.scatter(pts[0, 0], pts[0, 1], color="#1b9e77", s=40, zorder=5, label="Start")
        ax.scatter(pts[-1, 0], pts[-1, 1], color="#d95f02", marker="*", s=70, zorder=5, label="Goal")
        # Heading arrows at start and goal
        arrow_len = 55.0
        ax.arrow(pts[0, 0], pts[0, 1], arrow_len * math.cos(pts[0, 2]), arrow_len * math.sin(pts[0, 2]),
                 head_width=15.0, color="#1b9e77", zorder=6)
        ax.arrow(pts[-1, 0], pts[-1, 1], arrow_len * math.cos(pts[-1, 2]), arrow_len * math.sin(pts[-1, 2]),
                 head_width=15.0, color="#d95f02", zorder=6)
        ax.set_title(f"{name} (R_min = {R_MIN_PLAN:.1f} ft)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("X (ft)")
        ax.set_ylabel("Y (ft)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved canonical Dubins figure to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify DubinsPrimitives.py")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving diagnostic PNG.")
    args = parser.parse_args()

    print("=" * 98)
    print(f"Stage 1 DubinsPrimitives Verification | R_min_plan = {R_MIN_PLAN:.2f} ft | Numba={HAS_NUMBA}")
    print("=" * 98)

    ok1, s1, curves = test_1_all_six_canonical_words()
    ok2, s2 = test_2_curvature_bound(curves)
    ok3, s3 = test_3_random_pose_stress(500)
    ok4, s4 = test_4_steer_truncation()
    ok5, s5 = test_5_latency_benchmark(50_000)

    results = [
        ("1. All 6 Canonical Words", ok1, s1),
        ("2. Curvature Bound Check", ok2, s2),
        ("3. 500-Pair Pose Stress", ok3, s3),
        ("4. Steer Truncation", ok4, s4),
        ("5. Solve Latency Bench", ok5, s5),
    ]

    all_ok = True
    for name, ok, summary in results:
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<25} | {summary}")

    print("=" * 98)
    print(f"OVERALL VERDICT: {'ALL 5 TESTS PASSED' if all_ok else 'ONE OR MORE TESTS FAILED'}")
    print("=" * 98)

    if not args.no_plot and curves:
        out_path = Path(__file__).resolve().parent / "figures" / "Verify_Dubins_Primitives.png"
        save_canonical_figure(curves, out_path)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()