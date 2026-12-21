from __future__ import annotations

import csv
import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so headless batch runs never block
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.stats import wilcoxon as _scipy_wilcoxon
except ImportError:
    _scipy_wilcoxon = None


# ---------------------------------------------------------------------------
# Data Contract
# ---------------------------------------------------------------------------

@dataclass
class TrialResult:
    # Identification & World Context
    trial_idx: int
    seed: int
    planner_name: str
    num_obstacles: int
    obstacle_density: float
    straight_line_dist: float

    # Outcome & Failure Diagnostics
    success: bool
    plan_success: bool
    exec_success: bool
    failure_stage: str               # "NONE", "PLANNING", "EXECUTION"
    failure_reason: str              # "NONE", "PLAN_NO_PATH", "PLAN_TIMEOUT", "MAX_ITER_EXCEEDED", "COLLISION", "SIM_TIMEOUT", "OUT_OF_BOUNDS", "EXEC_UNKNOWN"
    planner_info_reason: Optional[str] = None
    final_dist_to_goal: Optional[float] = None

    # Planning Performance (evaluated across ALL trials)
    plan_time_s: Optional[float] = None
    planner_iterations: Optional[int] = None
    num_waypoints: int = 0
    planned_path_len: Optional[float] = None

    # Execution & Path Quality (path quality aggregated over SUCCESSFUL trials)
    mission_time_s: Optional[float] = None
    sim_steps: int = 0
    executed_path_len: Optional[float] = None
    path_stretch_ratio: Optional[float] = None   # executed_path_len / straight_line_dist
    total_turn_angle_rad: Optional[float] = None
    max_turn_angle_rad: Optional[float] = None

    # Safety & Risk Profile (time-integrated to match thesis Eq. R(P) = sum(R * dt))
    min_clearance: Optional[float] = None        # min clearance to obstacle edge (<0 => collision)
    risk_integral_s: Optional[float] = None      # primary: sum(seg_risk * dt) [risk-seconds]
    time_avg_risk: Optional[float] = None        # risk_integral_s / traj_duration [dimensionless]
    max_risk: Optional[float] = None
    p95_risk: Optional[float] = None
    exposure_time_s: Optional[float] = None      # time spent with risk > threshold [s]
    exposed_pct: Optional[float] = None          # % of flight time with risk > threshold
    risk_integral_dist: Optional[float] = None   # diagnostic only: sum(seg_risk * ds)

    # Phase 2 fixed-wing trackability metrics (None for HolonomicAgent)
    cte_mean_ft: Optional[float] = None
    cte_p95_ft: Optional[float] = None
    cte_max_ft: Optional[float] = None
    cte_within_sm_pct: Optional[float] = None
    turn_sat_frac: Optional[float] = None
    omega_rms_rad_s: Optional[float] = None
    exec_plan_len_ratio: Optional[float] = None


# ---------------------------------------------------------------------------
# Numeric & JSON Helpers
# ---------------------------------------------------------------------------

def _finite_values(values: Iterable[Optional[float]]) -> np.ndarray:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return np.asarray(arr, dtype=np.float64)


def _describe(values: Iterable[Optional[float]]) -> dict[str, Optional[float]]:
    arr = _finite_values(values)
    if arr.size == 0:
        return {
            "n": 0, "mean": None, "sd": None, "median": None,
            "p95": None, "min": None, "max": None, "ci95": None,
        }
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci95 = float(1.96 * sd / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": sd,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95": ci95,
    }


def _sanitize_json(obj: Any) -> Any:
    """Recursively converts NumPy types, Paths, and non-finite floats into strict JSON values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, np.generic):
        return _sanitize_json(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _fmt(val: Optional[float], fmt: str = ".3f", fallback: str = "---") -> str:
    if val is None or not math.isfinite(val):
        return fallback
    return format(val, fmt)


def _fmt_mean_sd(stats: dict[str, Optional[float]], fmt: str = ".3f", pm: str = "±") -> str:
    if stats["mean"] is None:
        return "---"
    return f"{stats['mean']:{fmt}} {pm} {stats['sd']:{fmt}}"


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------------------
# Reporting Engine
# ---------------------------------------------------------------------------

class BenchmarkReporter:
    """
    Aggregates Monte Carlo trial results, runs paired baseline comparisons,
    logs structured console summaries, and exports thesis-ready artifacts.
    """

    def __init__(
        self,
        results: dict[str, list[TrialResult]],
        world_cfg: Any,
        planners: list[Any],
        case_name: str,
        num_iterations: int,
        base_seed: int,
        baseline_planner: Optional[str] = None,
        extra_meta: Optional[dict[str, Any]] = None,
        output_root: Optional[Path] = None,
    ) -> None:
        self.results = results
        self.world_cfg = world_cfg
        self.planners = planners
        self.case_name = case_name
        self.num_iterations = num_iterations
        self.base_seed = base_seed
        self.extra_meta = extra_meta or {}
        self.output_root = output_root or (Path(__file__).resolve().parent / "results")

        planner_names = list(results.keys())
        if baseline_planner and baseline_planner in results:
            self.baseline_planner = baseline_planner
        else:
            self.baseline_planner = planner_names[0] if planner_names else None

        self.planner_summaries = self._compute_planner_summaries()
        self.paired_comparisons = self._compute_paired_comparisons()

    # ----- Core Statistical Aggregation -----

    def _compute_planner_summaries(self) -> dict[str, dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}

        for name, trials in self.results.items():
            n_total = len(trials)
            plan_succ = [t for t in trials if t.plan_success]
            mission_succ = [t for t in trials if t.success]
            fails = [t for t in trials if not t.success]

            failure_counts = dict(
                Counter(f"{t.failure_stage}:{t.failure_reason}" for t in fails)
            )
            failed_seeds = [t.seed for t in fails]

            summaries[name] = {
                "planner_name": name,
                "n_total": n_total,
                "n_plan_success": len(plan_succ),
                "plan_success_pct": (100.0 * len(plan_succ) / n_total) if n_total else 0.0,
                "n_mission_success": len(mission_succ),
                "mission_success_pct": (100.0 * len(mission_succ) / n_total) if n_total else 0.0,
                # Plan time over ALL trials (includes timeouts / exhausted iterations)
                "plan_time_all_s": _describe([t.plan_time_s for t in trials]),
                "plan_time_succ_s": _describe([t.plan_time_s for t in mission_succ]),
                "planner_iterations_all": _describe([t.planner_iterations for t in trials]),
                # Path quality & risk strictly over SUCCESSFUL trials
                "risk_integral_s": _describe([t.risk_integral_s for t in mission_succ]),
                "time_avg_risk": _describe([t.time_avg_risk for t in mission_succ]),
                "max_risk": _describe([t.max_risk for t in mission_succ]),
                "p95_risk": _describe([t.p95_risk for t in mission_succ]),
                "exposure_time_s": _describe([t.exposure_time_s for t in mission_succ]),
                "exposed_pct": _describe([t.exposed_pct for t in mission_succ]),
                "risk_integral_dist": _describe([t.risk_integral_dist for t in mission_succ]),
                "executed_path_len": _describe([t.executed_path_len for t in mission_succ]),
                "planned_path_len": _describe([t.planned_path_len for t in plan_succ]),
                "path_stretch_ratio": _describe([t.path_stretch_ratio for t in mission_succ]),
                "mission_time_s": _describe([t.mission_time_s for t in mission_succ]),
                "min_clearance": _describe([t.min_clearance for t in mission_succ]),
                "total_turn_angle_rad": _describe([t.total_turn_angle_rad for t in mission_succ]),
                "failure_breakdown": failure_counts,
                "failed_seeds": failed_seeds,
            }

        return summaries

    def _compute_paired_comparisons(self) -> dict[str, dict[str, Any]]:
        """
        Compares every planner against self.baseline_planner on identical trial seeds.
        Continuous metrics are paired strictly on mutually successful trials (N_both).
        """
        if not self.baseline_planner or self.baseline_planner not in self.results:
            return {}

        base_by_idx = {t.trial_idx: t for t in self.results[self.baseline_planner]}
        comparisons: dict[str, dict[str, Any]] = {}

        metrics = [
            "plan_time_s",
            "risk_integral_s",
            "executed_path_len",
            "min_clearance",
        ]

        for name, trials in self.results.items():
            if name == self.baseline_planner:
                continue

            comp_by_idx = {t.trial_idx: t for t in trials}
            common_ids = sorted(set(base_by_idx) & set(comp_by_idx))
            both_succ_ids = [
                idx for idx in common_ids
                if base_by_idx[idx].success and comp_by_idx[idx].success
            ]

            metric_deltas: dict[str, Any] = {}
            for m in metrics:
                # Plan time is paired across all common trials; path/risk metrics across mutually successful trials
                pair_ids = common_ids if m == "plan_time_s" else both_succ_ids
                base_vals, comp_vals = [], []
                for idx in pair_ids:
                    bv = getattr(base_by_idx[idx], m)
                    cv = getattr(comp_by_idx[idx], m)
                    if bv is not None and cv is not None and math.isfinite(bv) and math.isfinite(cv):
                        base_vals.append(float(bv))
                        comp_vals.append(float(cv))

                if not base_vals:
                    metric_deltas[m] = {"n_paired": 0, "mean_delta": None, "pct_change": None, "wilcoxon_p": None}
                    continue

                b_arr = np.asarray(base_vals, dtype=np.float64)
                c_arr = np.asarray(comp_vals, dtype=np.float64)
                diff = c_arr - b_arr
                base_mean = float(np.mean(b_arr))
                pct_change = (100.0 * float(np.mean(diff)) / base_mean) if abs(base_mean) > 1e-12 else None

                p_val: Optional[float] = None
                if _scipy_wilcoxon is not None and diff.size >= 5 and np.any(np.abs(diff) > 1e-12):
                    try:
                        _, p_val = _scipy_wilcoxon(b_arr, c_arr, zero_method="zsplit")
                        p_val = float(p_val)
                    except ValueError:
                        p_val = None

                metric_deltas[m] = {
                    "n_paired": int(diff.size),
                    "mean_delta": float(np.mean(diff)),
                    "median_delta": float(np.median(diff)),
                    "pct_change": pct_change,
                    "wilcoxon_p": p_val,
                    "significant_0_05": (p_val < 0.05) if p_val is not None else None,
                }

            comparisons[name] = {
                "baseline": self.baseline_planner,
                "n_common_trials": len(common_ids),
                "n_both_success": len(both_succ_ids),
                "baseline_only_success": sum(
                    base_by_idx[i].success and not comp_by_idx[i].success for i in common_ids
                ),
                "candidate_only_success": sum(
                    comp_by_idx[i].success and not base_by_idx[i].success for i in common_ids
                ),
                "metrics": metric_deltas,
            }

        return comparisons

    # ----- Console Logging -----

    def log_console_summary(self) -> None:
        header = (
            f"{'Planner':<36} | {'Succ':>11} | {'PlanTime(s) [All]':>17} | "
            f"{'Risk R(P) [s]':>17} | {'PathLen':>17} | {'MinClr':>8}"
        )
        sep = "-" * len(header)
        logging.info(sep)
        logging.info(header)
        logging.info(sep)

        for name, s in self.planner_summaries.items():
            succ_str = f"{s['n_mission_success']}/{s['n_total']} ({s['mission_success_pct']:4.0f}%)"
            pt_str = _fmt_mean_sd(s["plan_time_all_s"], ".3f", "+/-")
            rk_str = _fmt_mean_sd(s["risk_integral_s"], ".2f", "+/-")
            ln_str = _fmt_mean_sd(s["executed_path_len"], ".1f", "+/-")
            cl_str = _fmt(s["min_clearance"]["mean"], ".1f")

            logging.info(
                f"{name[:36]:<36} | {succ_str:>11} | {pt_str:>17} | "
                f"{rk_str:>17} | {ln_str:>17} | {cl_str:>8}"
            )
        logging.info(sep)

        # Failure Breakdown
        logging.info("Failure Breakdown:")
        for name, s in self.planner_summaries.items():
            fb = s["failure_breakdown"]
            if not fb:
                logging.info(f"  {name:<36}: 0 failures")
            else:
                detail = ", ".join(f"{k}={v}" for k, v in sorted(fb.items(), key=lambda kv: -kv[1]))
                seeds_preview = s["failed_seeds"][:10]
                logging.info(
                    f"  {name:<36}: {len(s['failed_seeds'])} fail(s) [{detail}] | seeds={seeds_preview}"
                )

        # Paired Delta vs. Baseline
        if self.paired_comparisons:
            logging.info(f"Paired Comparison vs. Baseline [{self.baseline_planner}]:")
            for name, cmp in self.paired_comparisons.items():
                rk = cmp["metrics"]["risk_integral_s"]
                ln = cmp["metrics"]["executed_path_len"]
                cl = cmp["metrics"]["min_clearance"]
                logging.info(
                    f"  {name:<36} (N_both={cmp['n_both_success']:>3}): "
                    f"dRisk={_fmt(rk['pct_change'], '+.1f')}% (p={_fmt(rk['wilcoxon_p'], '.4f')}) | "
                    f"dLen={_fmt(ln['pct_change'], '+.1f')}% | "
                    f"dMinClr={_fmt(cl['mean_delta'], '+.1f')}"
                )

    # ----- File Export Bundle -----

    def save_all(self, generate_plots: bool = True) -> Path:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_case = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.case_name)
        run_dir = self.output_root / f"{timestamp}_{safe_case}_n{self.num_iterations}_seed{self.base_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        self._write_trials_csv(run_dir / "trials.csv")
        self._write_summary_csv(run_dir / "summary.csv")
        self._write_summary_json(run_dir / "summary.json")
        self._write_config_json(run_dir / "config.json", timestamp)
        self._write_markdown_report(run_dir / "report.md", timestamp)
        self._write_aiaa_latex_rows(run_dir / "aiaa_table_rows.tex")

        if generate_plots:
            plots_dir = run_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            self._generate_summary_plots(plots_dir)

        logging.info(f"Saved full benchmark report bundle to: {run_dir}")
        return run_dir

    def _write_trials_csv(self, path: Path) -> None:
        rows = [asdict(t) for trials in self.results.values() for t in trials]
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _write_summary_csv(self, path: Path) -> None:
        flat_rows = []
        for s in self.planner_summaries.values():
            flat_rows.append({
                "planner_name": s["planner_name"],
                "n_total": s["n_total"],
                "n_plan_success": s["n_plan_success"],
                "plan_success_pct": s["plan_success_pct"],
                "n_mission_success": s["n_mission_success"],
                "mission_success_pct": s["mission_success_pct"],
                "plan_time_all_mean_s": s["plan_time_all_s"]["mean"],
                "plan_time_all_sd_s": s["plan_time_all_s"]["sd"],
                "plan_time_all_p95_s": s["plan_time_all_s"]["p95"],
                "risk_integral_mean_s": s["risk_integral_s"]["mean"],
                "risk_integral_sd_s": s["risk_integral_s"]["sd"],
                "time_avg_risk_mean": s["time_avg_risk"]["mean"],
                "max_risk_mean": s["max_risk"]["mean"],
                "exposure_time_mean_s": s["exposure_time_s"]["mean"],
                "exposed_pct_mean": s["exposed_pct"]["mean"],
                "executed_path_len_mean": s["executed_path_len"]["mean"],
                "executed_path_len_sd": s["executed_path_len"]["sd"],
                "path_stretch_ratio_mean": s["path_stretch_ratio"]["mean"],
                "min_clearance_mean": s["min_clearance"]["mean"],
                "min_clearance_min": s["min_clearance"]["min"],
                "mission_time_mean_s": s["mission_time_s"]["mean"],
            })
        if not flat_rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)

    def _write_summary_json(self, path: Path) -> None:
        payload = {
            "case_name": self.case_name,
            "num_iterations": self.num_iterations,
            "base_seed": self.base_seed,
            "baseline_planner": self.baseline_planner,
            "planner_summaries": self.planner_summaries,
            "paired_comparisons": self.paired_comparisons,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(_sanitize_json(payload), f, indent=2, allow_nan=False)

    def _write_config_json(self, path: Path, timestamp: str) -> None:
        metadata = {
            "timestamp": timestamp,
            "case_name": self.case_name,
            "num_iterations": self.num_iterations,
            "base_seed": self.base_seed,
            "world_cfg": asdict(self.world_cfg),
            "planners": [
                {
                    "name": p.name,
                    "class": p.planner_cls.__name__,
                    "kwargs": p.kwargs,
                }
                for p in self.planners
            ],
            "extra": self.extra_meta,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(_sanitize_json(metadata), f, indent=2, allow_nan=False)

    def _write_markdown_report(self, path: Path, timestamp: str) -> None:
        lines = [
            f"# Benchmark Report: {self.case_name}",
            f"- **Timestamp:** `{timestamp}`",
            f"- **Trials per Planner:** `{self.num_iterations}` (seeds `{self.base_seed}`..`{self.base_seed + self.num_iterations - 1}`)",
            f"- **Baseline Planner:** `{self.baseline_planner}`",
            "",
            "## 1. Planner Performance Summary",
            "",
            "| Planner | Mission Succ (%) | Plan Time $T_c^\\dagger$ (s) | Accum. Risk $\\mathcal{R}(\\mathcal{P})^*$ (s) | Path Length$^*$ | Stretch Ratio$^*$ | Min Clearance$^*$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for name, s in self.planner_summaries.items():
            lines.append(
                f"| {name} "
                f"| {s['mission_success_pct']:.1f}% ({s['n_mission_success']}/{s['n_total']}) "
                f"| {_fmt_mean_sd(s['plan_time_all_s'], '.3f')} "
                f"| {_fmt_mean_sd(s['risk_integral_s'], '.2f')} "
                f"| {_fmt_mean_sd(s['executed_path_len'], '.1f')} "
                f"| {_fmt_mean_sd(s['path_stretch_ratio'], '.3f')} "
                f"| {_fmt_mean_sd(s['min_clearance'], '.1f')} |"
            )

        lines += [
            "",
            "*Notes:* $T_c^\\dagger$ is averaged over all $N$ trials including failures; $^*$metrics are averaged over successful missions only ($N_{\\text{succ}}$).",
            "",
            "## 2. Failure Mode Breakdown",
            "",
        ]
        for name, s in self.planner_summaries.items():
            if not s["failure_breakdown"]:
                lines.append(f"- **{name}:** 0 failures")
            else:
                fb_str = ", ".join(f"`{k}`: {v}" for k, v in s["failure_breakdown"].items())
                lines.append(f"- **{name}:** {len(s['failed_seeds'])} failure(s) — {fb_str} (seeds: `{s['failed_seeds']}`)")

        if self.paired_comparisons:
            lines += [
                "",
                f"## 3. Paired Comparison vs. `{self.baseline_planner}`",
                "",
                "| Candidate Planner | $N_{\\text{both}}$ | $\\Delta$ Risk (%) | Risk $p$-val | $\\Delta$ Path Len (%) | Len $p$-val | $\\Delta$ Min Clearance |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for name, cmp in self.paired_comparisons.items():
                rk = cmp["metrics"]["risk_integral_s"]
                ln = cmp["metrics"]["executed_path_len"]
                cl = cmp["metrics"]["min_clearance"]
                lines.append(
                    f"| {name} | {cmp['n_both_success']} "
                    f"| {_fmt(rk['pct_change'], '+.1f')}% | {_fmt(rk['wilcoxon_p'], '.4f')} "
                    f"| {_fmt(ln['pct_change'], '+.1f')}% | {_fmt(ln['wilcoxon_p'], '.4f')} "
                    f"| {_fmt(cl['mean_delta'], '+.1f')} |"
                )

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_aiaa_latex_rows(self, path: Path) -> None:
        """
        Exports cleanly aligned LaTeX data rows matching your AIAA SciTech benchmark table.
        Use \\input{aiaa_table_rows} inside your tabularx environment.
        """
        planner_kwargs = {p.name: p.kwargs for p in self.planners}
        lines = [
            "% Auto-generated AIAA benchmark table rows",
            "% Columns: Planner | Parameters | Success (%) | Plan Mean (s) | Plan SD (s) | Accum. Risk (s) | Path Length",
        ]
        for name, s in self.planner_summaries.items():
            kw = planner_kwargs.get(name, {})
            param_str = ", ".join(f"{k}={v}" for k, v in kw.items()) if kw else "---"

            succ = f"{s['mission_success_pct']:.1f}"
            pt_mean = _fmt(s["plan_time_all_s"]["mean"], ".3f")
            pt_sd = _fmt(s["plan_time_all_s"]["sd"], ".3f")
            risk_mean = _fmt(s["risk_integral_s"]["mean"], ".2f")
            path_mean = _fmt(s["executed_path_len"]["mean"], ".1f")

            lines.append(
                f"{_latex_escape(name):<38} & {_latex_escape(param_str):<45} "
                f"& {succ:>5} & {pt_mean:>6} & {pt_sd:>6} & {risk_mean:>6} & {path_mean:>7} \\\\"
            )

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ----- Summary Plots -----

    def _generate_summary_plots(self, plots_dir: Path) -> None:
        names = list(self.planner_summaries.keys())
        if not names:
            return

        # 1. Plan Time Distribution (Box Plot across all trials)
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        data = [_finite_values([t.plan_time_s for t in self.results[n]]) for n in names]
        if any(d.size > 0 for d in data):
            ax.boxplot(data, tick_labels=names, showmeans=True)
            ax.set_ylabel("Plan Time, $T_c$ (s)")
            ax.set_title(f"Planning Latency Distribution ({self.case_name}, N={self.num_iterations})")
            ax.grid(True, axis="y", linestyle="--", alpha=0.5)
            plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
            fig.tight_layout()
            fig.savefig(plots_dir / "plan_time_comparison.pdf", dpi=300)
            fig.savefig(plots_dir / "plan_time_comparison.png", dpi=300)
        plt.close(fig)

        # 2. Trade-off Scatter: Executed Path Length vs. Accumulated Risk Exposure (successful trials)
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        plotted = False
        for n in names:
            succ = [t for t in self.results[n] if t.success and t.executed_path_len is not None and t.risk_integral_s is not None]
            if not succ:
                continue
            xs = [t.executed_path_len for t in succ]
            ys = [t.risk_integral_s for t in succ]
            ax.scatter(xs, ys, alpha=0.65, label=n)
            ax.scatter([np.mean(xs)], [np.mean(ys)], marker="X", s=110, edgecolor="black")
            plotted = True

        if plotted:
            ax.set_xlabel("Executed Path Length, $L(\\mathcal{P})$")
            ax.set_ylabel("Accumulated Risk Exposure, $\\mathcal{R}(\\mathcal{P})$ (s)")
            ax.set_title(f"Safety vs. Efficiency Trade-Off ({self.case_name})")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(plots_dir / "risk_vs_length_pareto.pdf", dpi=300)
            fig.savefig(plots_dir / "risk_vs_length_pareto.png", dpi=300)
        plt.close(fig)