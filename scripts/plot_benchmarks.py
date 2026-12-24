#!/usr/bin/env python3
"""Generate publication-quality dark editorial benchmark & empirical figure
`assets/prodfn_benchmark.png` directly from `data/benchmark_results.json`
and the real Chilean ENIA dataset (1:1 match, zero hardcoded values).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.prodfn_oracle import (
    build_chilean_payload,
    load_chilean_csv,
    read_output_bin,
    run_ols_baseline,
    write_payload_bin,
)

BG = "#0B1018"
PANEL_BG = "#111824"
GRID = "#1E293B"
TEXT = "#E6EDF3"
MUTED = "#94A3B8"
C_ARM = "#38BDF8"     # Cyan-blue (Raw ARM64 NEON)
C_NEONC = "#4ADE80"   # Emerald (NEON-Intrinsics C)
C_SCALAR = "#FBBF24"  # Amber (Scalar C -O3)
C_PY = "#F87171"      # Coral (Python NumPy Reference)
C_OLS = "#94A3B8"
C_OP = "#FBBF24"
C_LP = "#4ADE80"
C_ACF = "#38BDF8"


def _compute_tfp_arrays() -> dict[str, np.ndarray]:
    """Compute exact omega_hat vectors from dist/prodfn_arm64 + OLS baseline."""
    data = load_chilean_csv(ROOT / "data" / "chilean.csv")
    ols = run_ols_baseline(data)
    out = {"OLS": ols["omega_hat"]}
    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        for est in ("OP", "LP", "ACF"):
            pl = build_chilean_payload(data, estimator=est, B=0)
            in_p, out_p = td / f"{est}.in", td / f"{est}.out"
            write_payload_bin(pl, in_p)
            subprocess.run(
                [str(ROOT / "dist" / "prodfn_arm64"), str(in_p), str(out_p)],
                check=True,
                capture_output=True,
            )
            res = read_output_bin(out_p, pl.N, pl.n_free + pl.n_state, 0)
            out[est] = res["omega_hat"]
    return out


def main() -> None:
    bench_path = ROOT / "data" / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    tfp = _compute_tfp_arrays()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "axes.facecolor": PANEL_BG,
            "figure.facecolor": BG,
        }
    )

    fig = plt.figure(figsize=(15.5, 8.4), dpi=200)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.0], height_ratios=[1.0, 1.08], hspace=0.40, wspace=0.25)

    # =========================================================================
    # Top-Left: Chilean Plant Implied Log TFP Dispersion (explicitly noting OLS vs control-function defs)
    # =========================================================================
    ax_tfp = fig.add_subplot(gs[0, 0])
    est_styles = [
        ("OLS", C_OLS, "--", "OLS: Y−Xβ̂ (incl. ε̂)"),
        ("OP", C_OP, "-", "OP: φ̂−Xβ̂ (inv proxy)"),
        ("LP", C_LP, "-", "LP: φ̂−Xβ̂ (mat proxy)"),
        ("ACF", C_ACF, "-", "ACF: φ̂−Xβ̂ (LP-init)"),
    ]
    xs = np.linspace(-3.0, 3.2, 260)
    for name, col, ls, label in est_styles:
        vals = tfp[name] - np.mean(tfp[name])
        sd = float(np.std(vals, ddof=1))
        bw = 1.06 * sd * (len(vals) ** -0.2)
        diff = (xs[:, None] - vals[None, :]) / bw
        dens = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * np.sqrt(2.0 * np.pi))
        p90_10 = bench["empirical_estimates"][name]["omega_summary"]["p90_p10"]
        ax_tfp.plot(xs, dens, color=col, linestyle=ls, linewidth=2.1, label=f"{label}  (P90−P10={p90_10:.2f})")
        if name == "ACF":
            ax_tfp.fill_between(xs, 0, dens, color=col, alpha=0.14)

    n_obs = bench["dataset"]["n_obs"]
    ax_tfp.set_title(
        f"Chilean Plants Demeaned Log TFP (N={n_obs:,}; OLS includes ε̂, OP/LP/ACF purge ε̂)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax_tfp.set_xlabel("Log TFP Deviation from Sample Mean (ω̂ − μ)", fontsize=9.5)
    ax_tfp.set_ylabel("Kernel Density", fontsize=9.5)
    ax_tfp.grid(True, color=GRID, linewidth=0.7, alpha=0.7)
    ax_tfp.set_xlim(-3.0, 3.2)
    ax_tfp.set_ylim(bottom=0.0)
    ax_tfp.spines["top"].set_visible(False)
    ax_tfp.spines["right"].set_visible(False)
    ax_tfp.legend(frameon=True, facecolor="#0D1420", edgecolor=GRID, fontsize=7.8, loc="upper right")

    # =========================================================================
    # Bottom-Left: Factor Elasticities (OLS: analytic clustered; OP/LP/ACF: B=1,000 bootstrap)
    # =========================================================================
    ax_el = fig.add_subplot(gs[1, 0])
    params = ["Skilled Labor\n(fX1)", "Unskilled Labor\n(fX2)", "Capital\n(sX)"]
    x_pos = np.arange(len(params))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    est_keys = [
        ("OLS", C_OLS, "OLS (analytic SE)"),
        ("OP", C_OP, "OP (boot)"),
        ("LP", C_LP, "LP (boot)"),
        ("ACF", C_ACF, "ACF* (boot)"),
    ]

    for (ek, col, leg_lbl), off in zip(est_keys, offsets, strict=True):
        emp = bench["empirical_estimates"][ek]
        betas = np.array(emp["beta_hat"], dtype=float)
        ses = np.array(emp["se"], dtype=float)
        ci = 1.96 * ses
        bars = ax_el.bar(
            x_pos + off,
            betas,
            width=width * 0.92,
            color=col,
            alpha=0.88,
            label=leg_lbl,
            zorder=3,
        )
        ax_el.errorbar(
            x_pos + off,
            betas,
            yerr=ci,
            fmt="none",
            ecolor="#F8FAFC",
            elinewidth=1.1,
            capsize=2.8,
            zorder=4,
        )
        for b, val, err in zip(bars, betas, ci, strict=True):
            ax_el.text(
                b.get_x() + b.get_width() / 2.0,
                val + err + 0.014,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=TEXT,
            )

    ax_el.set_title(
        "Factor Elasticities & 95% Normal CIs (OLS: Clustered; OP/LP/ACF*: B=1,000 Boot)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax_el.set_xticks(x_pos)
    ax_el.set_xticklabels(params, fontsize=9.5, color=TEXT)
    ax_el.set_ylabel("Output Elasticity (β̂)", fontsize=9.5)
    ax_el.set_ylim(-0.07, 0.63)
    ax_el.axhline(0.0, color=MUTED, linewidth=0.75, linestyle=":")
    ax_el.grid(True, axis="y", color=GRID, linewidth=0.7, alpha=0.7, zorder=0)
    ax_el.spines["top"].set_visible(False)
    ax_el.spines["right"].set_visible(False)
    ax_el.legend(frameon=True, facecolor="#0D1420", edgecolor=GRID, fontsize=7.6, ncol=2, loc="upper right")
    ax_el.text(
        0.01,
        0.025,
        "*ACF SEs are basin-conditional (LP-init); skilled-labor 95% CI includes 0.",
        transform=ax_el.transAxes,
        fontsize=7.3,
        color=MUTED,
        va="bottom",
        ha="left",
    )

    # =========================================================================
    # Right (full height): B=1,000 Firm-Clustered Bootstrap Throughput Comparison
    # =========================================================================
    ax_tp = fig.add_subplot(gs[:, 1])
    methods = ["OP\n(K1=12, inv)", "LP\n(K1=12, mat)", "ACF\n(K1=35, GMM)"]
    m_keys = ["OP", "LP", "ACF"]
    y_pos = np.arange(len(methods))
    h = 0.19
    bin_kb = bench["binary"]["total_bytes"] / 1000.0
    eng_specs = [
        ("arm64_neon", f"Raw ARM64 NEON (0 libc, {bin_kb:.1f} KB)", C_ARM, -1.5 * h),
        ("neon_c", "NEON-Intrinsics C (-O3 -mcpu=native)", C_NEONC, -0.5 * h),
        ("scalar_c", "Scalar C (-O3 -mcpu=native)", C_SCALAR, 0.5 * h),
        ("python_numpy", "Python NumPy Reference (uncompacted)", C_PY, 1.5 * h),
    ]

    max_bps = 0.0
    for ek, label, col, off in eng_specs:
        bps_vals = [bench["benchmarks_b1000"][mk]["boot_per_sec"][ek] for mk in m_keys]
        ms_vals = [bench["benchmarks_b1000"][mk]["median_ms"][ek] for mk in m_keys]
        max_bps = max(max_bps, max(bps_vals))
        bars = ax_tp.barh(
            y_pos + off,
            bps_vals,
            height=h * 0.88,
            color=col,
            alpha=0.90,
            label=label,
            zorder=3,
        )
        for bar, bps, ms in zip(bars, bps_vals, ms_vals, strict=True):
            ms_txt = f"{ms:.0f} ms" if ms < 1000.0 else f"{ms / 1000.0:.2f} s"
            ax_tp.text(
                bps * 1.12,
                bar.get_y() + bar.get_height() / 2.0,
                f"{bps:,.0f} /s  ({ms_txt})",
                va="center",
                ha="left",
                fontsize=8.3,
                color=TEXT,
                fontweight="bold" if ek == "arm64_neon" else "normal",
            )

    ax_tp.set_xscale("log")
    ax_tp.set_xlim(50.0, max_bps * 9.5)
    ax_tp.set_ylim(2.88, -0.62)
    ax_tp.set_yticks(y_pos)
    ax_tp.set_yticklabels(methods, fontsize=10.0, color=TEXT, fontweight="bold")
    ax_tp.set_xlabel("Firm-Clustered Bootstrap Throughput (replications / sec, log scale)", fontsize=9.8)
    cpu = bench["hardware"]["cpu_brand"]
    reps = bench["benchmarks_b1000"]["ACF"]["reps"]
    ax_tp.set_title(
        f"B=1,000 Bootstrap Throughput ({cpu}, median of {reps} randomized reps)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax_tp.grid(True, axis="x", which="both", color=GRID, linewidth=0.7, alpha=0.65, zorder=0)
    ax_tp.spines["top"].set_visible(False)
    ax_tp.spines["right"].set_visible(False)
    ax_tp.legend(
        frameon=True,
        facecolor="#0D1420",
        edgecolor=GRID,
        fontsize=7.8,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.015),
    )

    acf_b = bench["benchmarks_b1000"]["ACF"]
    lp_b = bench["benchmarks_b1000"]["LP"]
    op_b = bench["benchmarks_b1000"]["OP"]
    summary_txt = (
        f"ACF (B=1,000) ARM64 Speedups:\n"
        f"  vs Python Ref    : {acf_b['speedup_arm64_vs_python']:.1f}×\n"
        f"  vs Scalar C (-O3): {acf_b['speedup_arm64_vs_scalar_c']:.2f}×\n"
        f"  vs NEON-C (-O3)  : {acf_b['speedup_arm64_vs_neon_c']:.2f}×\n"
        f"LP / OP vs Python  : {lp_b['speedup_arm64_vs_python']:.1f}× / {op_b['speedup_arm64_vs_python']:.1f}×"
    )
    ax_tp.text(
        0.99,
        0.015,
        summary_txt,
        transform=ax_tp.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        family="monospace",
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.48", "facecolor": "#0D1420", "edgecolor": C_ARM, "alpha": 0.94},
    )

    fig.suptitle(
        "prodfn-silicon — OP (1996), LP (2003) & ACF (2015) Production Functions in Raw ARM64 NEON",
        fontsize=14.2,
        fontweight="bold",
        color="#F8FAFC",
        y=0.975,
    )
    n_firms = bench["dataset"]["n_firms"]
    n_lags = bench["dataset"]["n_lag_pairs"]
    frq_arm = bench["hardware"]["cntfrq_arm64_hz"] / 1e6
    frq_c = bench["hardware"]["cntfrq_c_hz"] / 1e6
    fig.text(
        0.5,
        0.012,
        f"Primary source: Chilean ENIA Panel (1996–2006, {n_obs:,} firm-years, {n_firms} firms, {n_lags:,} lag pairs; CRAN prodest). "
        f"Compute-only CNTVCT_EL0 / live CNTFRQ_EL0 ({frq_arm:.0f} MHz ARM64; {frq_c:.0f} MHz Clang C).",
        ha="center",
        fontsize=8.2,
        color=MUTED,
    )

    out_png = ROOT / "assets" / "prodfn_benchmark.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.895, bottom=0.085)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
