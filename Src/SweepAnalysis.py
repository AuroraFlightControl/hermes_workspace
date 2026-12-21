from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SweepAnalysis



def _format_short_label(name: str, baseline_name: str) -> str:
    """Convert verbose planner names into concise AIAA math labels."""
    m = re.search(r"w_risk\s*=\s*([0-9.]+)", name)
    if m:
        val = float(m.group(1))
        return rf"$w_R = {val:g}$"
    if name == baseline_name:
        return "Baseline RRT*"
    return name


def plot_pareto_aiaa(
    summary: pd.DataFrame,
    baseline_name: str,
    max_len_overhead_pct: float = 5.0,
    selected_w_risk: float | None = 2.0,
    out_dir: Path = Path("."),
    stem: str = "pareto_sweep_analysis",
    show_title: bool = False,
) -> Path:
    """Generate an AIAA SciTech publication-ready Pareto frontier plot."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

    TXT = "#1e293b"
    MUTED = "#64748b"
    BLUE = "#1d5b8c"
    SEL_COLOR = "#d95f02"
    THRESH_COLOR = "#2e7d32"
    DOM_COLOR = "#94a3b8"
    INFEAS_COLOR = "#c0392b"

    # Merge coincident points (e.g., geometric RRT* and w_risk=0.0) into one label
    plot_rows = []
    used: set[int] = set()
    for i, r in summary.iterrows():
        if i in used or pd.isna(r["len_overhead_pct"]) or pd.isna(r["mean_risk_s"]):
            continue
        coincident = [i]
        for j, r2 in summary.iterrows():
            if j <= i or j in used or pd.isna(r2["len_overhead_pct"]) or pd.isna(r2["mean_risk_s"]):
                continue
            if (
                abs(r["len_overhead_pct"] - r2["len_overhead_pct"]) < 1e-3
                and abs(r["mean_risk_s"] - r2["mean_risk_s"]) < 1e-3
            ):
                coincident.append(j)
                used.add(j)
        used.add(i)

        names = [summary.loc[k, "planner"] for k in coincident]
        short_labels = [_format_short_label(n, baseline_name) for n in names]
        if len(short_labels) > 1 and any("Baseline" in s for s in short_labels):
            other = [s for s in short_labels if "Baseline" not in s]
            label = f"Baseline RRT* ({', '.join(other)})"
        else:
            label = " / ".join(short_labels)

        is_selected = False
        if selected_w_risk is not None:
            for n in names:
                m = re.search(r"w_risk\s*=\s*([0-9.]+)", n)
                if m and abs(float(m.group(1)) - selected_w_risk) < 1e-9:
                    is_selected = True

        plot_rows.append({
            "x": float(r["len_overhead_pct"]),
            "y": float(r["mean_risk_s"]),
            "label": label,
            "pareto": bool(summary.loc[coincident, "pareto"].any()),
            "feasible": bool(summary.loc[coincident, "feasible"].all()),
            "selected": is_selected,
        })

    pts = pd.DataFrame(plot_rows).sort_values("x").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(5.8, 3.6))

    # Shaded region beyond the operational path-length overhead limit
    x_right = max(float(pts["x"].max()) + 0.85, max_len_overhead_pct + 1.4)
    ax.axvspan(max_len_overhead_pct, x_right, color="#f1f5f9", alpha=0.85, zorder=0)
    ax.axvline(
        max_len_overhead_pct,
        color=THRESH_COLOR,
        linestyle="--",
        linewidth=1.1,
        zorder=1,
        label=f"Length overhead limit (+{max_len_overhead_pct:.0f}%)",
    )

    # Pareto frontier curve
    p_sorted = pts[pts["pareto"]].sort_values("x")
    if len(p_sorted) >= 2:
        ax.plot(
            p_sorted["x"],
            p_sorted["y"],
            linestyle="-",
            linewidth=1.6,
            color=BLUE,
            alpha=0.85,
            zorder=2,
            label="Pareto frontier",
        )

    # Markers by classification
    infeas_labeled = False
    dom_labeled = False
    for _, row in pts.iterrows():
        if row["selected"]:
            ax.scatter(
                row["x"], row["y"],
                s=115, marker="*", facecolor=SEL_COLOR, edgecolor=TXT,
                linewidth=0.7, zorder=5, label=f"Selected ({row['label']})",
            )
        elif row["pareto"]:
            ax.scatter(
                row["x"], row["y"],
                s=46, marker="o", facecolor=BLUE, edgecolor="white",
                linewidth=0.8, zorder=4,
            )
        elif not row["feasible"]:
            ax.scatter(
                row["x"], row["y"],
                s=48, marker="x", color=INFEAS_COLOR, linewidth=1.3, zorder=4,
                label="Infeasible" if not infeas_labeled else None,
            )
            infeas_labeled = True
        else:
            ax.scatter(
                row["x"], row["y"],
                s=42, marker="s", facecolor=DOM_COLOR, edgecolor="white",
                linewidth=0.7, zorder=3,
                label="Dominated" if not dom_labeled else None,
            )
            dom_labeled = True

    # Staggered annotations with thin leader lines on the flat tail
    y_span = float(pts["y"].max() - pts["y"].min())
    flat_thresh = float(pts["y"].min()) + 0.12 * y_span
    tail_count = 0

    for idx, row in pts.iterrows():
        x, y, lbl = row["x"], row["y"], row["label"]
        is_sel = bool(row["selected"])

        if idx == 0:
            xytext, ha, va, arrow = (10, -2), "left", "center", False
        elif y > flat_thresh:
            xytext, ha, va, arrow = (10, 4), "left", "bottom", False
        else:
            if tail_count % 2 == 0:
                xytext, ha, va = (20 if is_sel else 0, 20 if is_sel else 18), "center", "bottom"
            else:
                xytext, ha, va = (0, -22 if is_sel else -15), "center", "top"
            arrow = True
            tail_count += 1

        if is_sel:
            lbl = f"{lbl}\n(Selected)"

        # Nudge horizontally if sitting next to the vertical overhead limit line
        # if abs(x - max_len_overhead_pct) < 0.55 and xytext[0] == 0:
        #     xytext = (-10 if x < max_len_overhead_pct else 12, xytext[1])

        arrow_kw = (
            dict(arrowstyle="-", color=MUTED, lw=0.65, shrinkA=2, shrinkB=4)
            if arrow
            else None
        )
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.6,
            fontweight="bold" if is_sel else "normal",
            color=SEL_COLOR if is_sel else TXT,
            arrowprops=arrow_kw,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
            zorder=6,
        )

    ax.set_xlim(-0.35, x_right)
    ax.set_ylim(0.0, float(pts["y"].max()) * 1.12)
    ax.set_xlabel("Mean Path Length Overhead vs. Baseline (%)")
    ax.set_ylabel(r"Mean Accumulated Risk Exposure, $\mathcal{R}(\mathcal{P})$ (s)")
    if show_title:
        ax.set_title("Risk-Aware Parameter Sweep: Safety vs. Path Efficiency", color=TXT, pad=8)

    ax.grid(True, linestyle=":", linewidth=0.6, color="#cbd5e1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94a3b8")
    ax.tick_params(colors=TXT, direction="out", length=3.0, width=0.65)

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        framealpha=0.95,
    )

    fig.tight_layout()
    out_pdf = out_dir / f"{stem}.pdf"
    fig.savefig(out_pdf, dpi=420)
    fig.savefig(out_dir / f"{stem}.png", dpi=420)
    plt.close(fig)
    return out_pdf


def analyze_parameter_sweep(
    trials_csv: Path,
    baseline_name: str,
    min_success_pct: float = 95.0,
    max_p95_plan_s: float = 0.50,
    max_len_overhead_pct: float = 5.0,
) -> pd.DataFrame:
    df = pd.read_csv(trials_csv)
    base_df = df[df["planner_name"] == baseline_name].set_index("trial_idx")

    rows = []
    for name, grp in df.groupby("planner_name", sort=False):
        n_total = len(grp)
        succ = grp[grp["success"] == True]
        n_succ = len(succ)
        succ_pct = 100.0 * n_succ / n_total if n_total else 0.0

        # Latency across ALL trials (includes timeouts/failures)
        plan_times = grp["plan_time_s"].dropna().to_numpy()
        p95_plan = float(np.percentile(plan_times, 95)) if plan_times.size else np.nan
        mean_plan = float(np.mean(plan_times)) if plan_times.size else np.nan

        # Safety & efficiency over SUCCESSFUL trials
        risks = succ["risk_integral_s"].dropna().to_numpy()
        lens = succ["executed_path_len"].dropna().to_numpy()
        stretches = succ["path_stretch_ratio"].dropna().to_numpy()
        clrs = succ["min_clearance"].dropna().to_numpy()

        mean_risk = float(np.mean(risks)) if risks.size else np.nan
        # CVaR_90: mean of the worst 10% risk exposures
        cvar90_risk = (
            float(np.mean(risks[risks >= np.percentile(risks, 90)]))
            if risks.size >= 5
            else np.nan
        )
        p05_clr = float(np.percentile(clrs, 5)) if clrs.size else np.nan
        mean_clr = float(np.mean(clrs)) if clrs.size else np.nan
        mean_stretch = float(np.mean(stretches)) if stretches.size else np.nan

        # Paired comparison against baseline on mutually successful trials
        grp_idx = grp.set_index("trial_idx")
        common = base_df.index.intersection(grp_idx.index)
        both_ok = [
            i for i in common
            if bool(base_df.loc[i, "success"]) and bool(grp_idx.loc[i, "success"])
        ]

        len_overhead_pct = np.nan
        risk_reduction_pct = np.nan
        wilcoxon_p = np.nan

        if both_ok:
            b_len = base_df.loc[both_ok, "executed_path_len"].to_numpy()
            c_len = grp_idx.loc[both_ok, "executed_path_len"].to_numpy()
            len_overhead_pct = 100.0 * float(np.mean(c_len - b_len) / np.mean(b_len))

            b_risk = base_df.loc[both_ok, "risk_integral_s"].to_numpy()
            c_risk = grp_idx.loc[both_ok, "risk_integral_s"].to_numpy()
            if np.mean(b_risk) > 1e-12:
                risk_reduction_pct = -100.0 * float(np.mean(c_risk - b_risk) / np.mean(b_risk))
            if name != baseline_name and len(both_ok) >= 5 and np.any(np.abs(c_risk - b_risk) > 1e-12):
                _, wilcoxon_p = wilcoxon(b_risk, c_risk, zero_method="zsplit")

        collision_cnt = int((grp["failure_reason"] == "COLLISION").sum())
        feasible = (
            (succ_pct >= min_success_pct)
            and (collision_cnt == 0)
            and (np.isnan(p95_plan) or p95_plan <= max_p95_plan_s)
        )

        rows.append({
            "planner": name,
            "feasible": feasible,
            "succ_pct": succ_pct,
            "collisions": collision_cnt,
            "mean_plan_s": mean_plan,
            "p95_plan_s": p95_plan,
            "mean_risk_s": mean_risk,
            "cvar90_risk_s": cvar90_risk,
            "risk_red_pct": risk_reduction_pct,
            "wilcoxon_p": wilcoxon_p,
            "mean_stretch": mean_stretch,
            "len_overhead_pct": len_overhead_pct,
            "mean_clr": mean_clr,
            "p05_clr": p05_clr,
        })

    summary = pd.DataFrame(rows)

    # Identify Pareto-optimal points among feasible configs (minimize mean_risk_s & mean_stretch)
    summary["pareto"] = False
    summary["utopia_dist"] = np.nan
    feas = summary[summary["feasible"] & summary["mean_risk_s"].notna() & summary["mean_stretch"].notna()]

    for idx, r in feas.iterrows():
        dominated = (
            (feas["mean_risk_s"] <= r["mean_risk_s"])
            & (feas["mean_stretch"] <= r["mean_stretch"])
            & ((feas["mean_risk_s"] < r["mean_risk_s"]) | (feas["mean_stretch"] < r["mean_stretch"]))
        ).any()
        summary.loc[idx, "pareto"] = not dominated

    # Normalized utopia distance across Pareto-optimal points
    pareto_df = summary[summary["pareto"]].copy()
    if len(pareto_df) >= 2:
        r_min, r_max = pareto_df["mean_risk_s"].min(), pareto_df["mean_risk_s"].max()
        l_min, l_max = pareto_df["mean_stretch"].min(), pareto_df["mean_stretch"].max()
        r_norm = (pareto_df["mean_risk_s"] - r_min) / max(r_max - r_min, 1e-12)
        l_norm = (pareto_df["mean_stretch"] - l_min) / max(l_max - l_min, 1e-12)
        summary.loc[pareto_df.index, "utopia_dist"] = np.sqrt(r_norm**2 + l_norm**2)

    print("\n=== PARAMETER SWEEP ANALYSIS ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 1. Constrained Operational Recommendation
    constrained = feas[feas["len_overhead_pct"] <= max_len_overhead_pct]
    if not constrained.empty:
        best_c = constrained.loc[constrained["mean_risk_s"].idxmin()]
        print(
            f"\n[Constrained Selection (overhead <= +{max_len_overhead_pct:.1f}%)]: "
            f"{best_c['planner']} | Risk={best_c['mean_risk_s']:.2f}s ({best_c['risk_red_pct']:+.1f}%), "
            f"Len={best_c['len_overhead_pct']:+.2f}%, P05_Clr={best_c['p05_clr']:.1f}ft, p={best_c['wilcoxon_p']:.4f}"
        )

    # 2. Utopia Knee Recommendation
    if summary["utopia_dist"].notna().any():
        best_k = summary.loc[summary["utopia_dist"].idxmin()]
        print(
            f"[Pareto Knee-Point Selection]: {best_k['planner']} | "
            f"Risk={best_k['mean_risk_s']:.2f}s, Stretch={best_k['mean_stretch']:.3f}"
        )

    # Plot Pareto Frontier
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for _, row in summary.iterrows():
        marker = "o" if row["pareto"] else ("x" if not row["feasible"] else "s")
        color = "tab:blue" if row["pareto"] else ("tab:red" if not row["feasible"] else "gray")
        ax.scatter(row["len_overhead_pct"], row["mean_risk_s"], s=85, marker=marker, color=color, zorder=3)
        ax.annotate(
            row["planner"],
            (row["len_overhead_pct"], row["mean_risk_s"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    p_sorted = summary[summary["pareto"]].sort_values("len_overhead_pct")
    if len(p_sorted) >= 2:
        ax.plot(p_sorted["len_overhead_pct"], p_sorted["mean_risk_s"], "--", color="tab:blue", alpha=0.7, label="Pareto Frontier")

    ax.axvline(max_len_overhead_pct, color="tab:green", linestyle=":", label=f"Max Length Overhead (+{max_len_overhead_pct:.0f}%)")
    ax.set_xlabel("Mean Path Length Overhead vs. Baseline (%)")
    ax.set_ylabel("Mean Accumulated Risk Exposure, $\\mathcal{R}(\\mathcal{P})$ (s)")
    ax.set_title("Risk-Aware Parameter Sweep: Safety vs. Path Efficiency")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = trials_csv.parent / "pareto_sweep_analysis.pdf"
    fig.savefig(out_path, dpi=300)
    fig.savefig(trials_csv.parent / "pareto_sweep_analysis.png", dpi=300)
    plt.close(fig)
    print(f"Saved Pareto plot to: {out_path}")

    return summary


if __name__ == "__main__":
    csv_file = Path(sys.argv[1])
    df_peek = pd.read_csv(csv_file, nrows=1)
    default_base = str(df_peek["planner_name"].iloc[0])
    baseline = sys.argv[2] if len(sys.argv) > 2 else default_base
    max_p95 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.50
    summary = analyze_parameter_sweep(csv_file, baseline_name=baseline, max_p95_plan_s=max_p95)

    plot_pareto_aiaa(
        summary,
        baseline_name=baseline,
        max_len_overhead_pct=5.0,
        selected_w_risk=2.0,
        stem="pareto_sweep_aiaa_verified",
    )