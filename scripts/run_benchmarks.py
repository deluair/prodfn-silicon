#!/usr/bin/env python3
"""Parity verification (Class A/B/C), multi-start ACF basin sensitivity analysis,
and randomized-order interleaved equal-rep B=1,000 benchmarks comparing raw ARM64
NEON, NEON-intrinsics C, Scalar C, and a separate Python/NumPy/SciPy reimplementation
on the primary-source Chilean Manufacturing Plants Panel (ENIA 1996-2006).

Writes `data/benchmark_results.json` with LF line endings.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import random
import statistics
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.prodfn_oracle import (
    FLAG_EVAL_ONLY,
    _solve_markov_cubic,
    build_chilean_payload,
    load_chilean_csv,
    read_output_bin,
    run_ols_baseline,
    run_oracle,
    write_payload_bin,
)

ARM64_BIN = ROOT / "dist" / "prodfn_arm64"
NEON_C_BIN = ROOT / "build" / "prodfn_c_simd"
SCALAR_C_BIN = ROOT / "build" / "prodfn_c"
CSV_PATH = ROOT / "data" / "chilean.csv"
OUT_JSON = ROOT / "data" / "benchmark_results.json"


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _classify_parity(err: float) -> str:
    """Dynamically classify parity error (never hardcoded!)."""
    if not np.isfinite(err):
        return "FAIL"
    if err < 1e-12:
        return "A"
    if err < 1e-8:
        return "B"
    if err < 1e-6:
        return "C"
    return "FAIL"


def _check_stata_prodest() -> dict:
    stata = pathlib.Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
    if not stata.exists():
        return {
            "stata_found": False,
            "prodest_installed": False,
            "note": (
                "StataNow SE not installed on host; verification uses our separate Python/NumPy/SciPy "
                "reimplementation matching cran/prodest equations."
            ),
        }
    try:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                [str(stata), "-b", "-e", "which prodest"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            log_file = pathlib.Path(td) / "stata.log"
            txt = log_file.read_text(encoding="utf-8", errors="ignore") if log_file.exists() else ""
            installed = "not found" not in txt and "r(111)" not in txt and len(txt) > 0
            return {
                "stata_found": True,
                "prodest_installed": installed,
                "note": (
                    "StataNow 19.5 SE detected on host; community package `prodest` is not installed, "
                    "so verification uses our separate Python/NumPy/SciPy reimplementation matching cran/prodest equations."
                    if not installed
                    else "StataNow SE with prodest detected."
                ),
            }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"stata_found": True, "prodest_installed": False, "note": f"Stata check skipped: {exc}"}


def _ensure_c_baselines() -> None:
    (ROOT / "build").mkdir(parents=True, exist_ok=True)
    for src, dst in [
        (ROOT / "baselines" / "c" / "prodfn_c.c", SCALAR_C_BIN),
        (ROOT / "baselines" / "c" / "prodfn_c_simd.c", NEON_C_BIN),
    ]:
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror", str(src), "-lm", "-o", str(dst)],
            check=True,
        )


def _run_native(binary: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path, N: int, D: int, B: int) -> dict:
    subprocess.run([str(binary), str(in_path), str(out_path)], check=True, capture_output=True, text=True)
    return read_output_bin(out_path, N, D, B)


def _compute_acf_mean_moments(pl, phi_hat: np.ndarray, beta_hat: np.ndarray) -> list[float]:
    """Compute sample mean ACF orthogonality moments (1/N_lag) * sum_r Z_r * xi_r."""
    X_cur = pl.X_prod[:, pl.lag_cur]
    X_prev = pl.X_prod[:, pl.lag_prev]
    phi_cur = phi_hat[pl.lag_cur]
    phi_prev = phi_hat[pl.lag_prev]
    w_lag = np.ones(pl.N_lag, dtype=np.float64)
    w_tot = float(pl.N_lag)
    omega = phi_cur - beta_hat @ X_cur
    omega_lag = phi_prev - beta_hat @ X_prev
    _, _, g_hat = _solve_markov_cubic(omega, omega_lag, w_lag, w_tot)
    xi = omega - g_hat
    mean_mom = (pl.Z @ xi) / w_tot
    return [float(x) for x in mean_mom]


def main() -> None:
    _ensure_c_baselines()
    if not ARM64_BIN.exists():
        raise FileNotFoundError(f"Missing {ARM64_BIN}; run silicon/build_prodfn.py first.")

    data = load_chilean_csv(CSV_PATH)
    ols = run_ols_baseline(data)

    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    clang_ver = _cmd_out(["clang", "--version"]).splitlines()[0]
    otool_out = _cmd_out(["otool", "-tvj", str(ARM64_BIN)])
    neon_2d_count = sum(1 for ln in otool_out.splitlines() if ".2d" in ln)
    code_insns = sum(1 for ln in otool_out.splitlines() if ln.startswith("00000001"))

    stata_status = _check_stata_prodest()

    parity_results: dict[str, dict] = {}
    empirical_estimates: dict[str, dict] = {
        "OLS": {
            "param_names": ["fX1 (skilled labor)", "fX2 (unskilled labor)", "sX (capital)"],
            "beta_hat": [float(x) for x in ols["beta_hat"]],
            "se": [float(x) for x in ols["se_clustered"]],
            "se_type": "Liang-Zeger firm-clustered (analytic)",
            "tfp_definition": "Y - X*beta_hat (includes transitory error eps)",
            "rts": float(np.sum(ols["beta_hat"])),
            "omega_summary": {
                "mean": float(np.mean(ols["omega_hat"])),
                "std": float(np.std(ols["omega_hat"], ddof=1)),
                "p10": float(np.percentile(ols["omega_hat"], 10)),
                "p50": float(np.percentile(ols["omega_hat"], 50)),
                "p90": float(np.percentile(ols["omega_hat"], 90)),
                "p90_p10": float(np.percentile(ols["omega_hat"], 90) - np.percentile(ols["omega_hat"], 10)),
            },
        }
    }
    benchmarks: dict[str, dict] = {}
    acf_multistart: list[dict] = []

    n_reps = 5  # Randomized-order equal-rep interleaved trials across ALL 4 engines for B=1,000
    rng = random.Random(20261224)
    measured_n_lag_pairs = 0
    measured_cntfrq_arm64 = 0
    measured_cntfrq_c = 0

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)

        for est in ("OP", "LP", "ACF"):
            # --- 1. Class A: Fixed-theta Stage 1 phi_hat + Stage 2 objective & Markov coeffs ---
            pl_ev = build_chilean_payload(data, estimator=est, B=0, flags=FLAG_EVAL_ONLY)
            measured_n_lag_pairs = int(pl_ev.N_lag)
            D = pl_ev.n_free + pl_ev.n_state
            ev_in = td / f"{est}_ev.in"
            write_payload_bin(pl_ev, ev_in)
            arm_ev = _run_native(ARM64_BIN, ev_in, td / f"{est}_ev_arm.out", pl_ev.N, D, 0)
            nc_ev = _run_native(NEON_C_BIN, ev_in, td / f"{est}_ev_nc.out", pl_ev.N, D, 0)
            py_ev = run_oracle(pl_ev, use_scipy=False)

            err_phi_py = float(np.max(np.abs(arm_ev["phi_hat"] - py_ev["phi_hat"])))
            err_eps_py = float(np.max(np.abs(arm_ev["eps_hat"] - py_ev["eps_hat"])))
            err_q_abs_py = float(abs(arm_ev["q_obj"] - py_ev["q_obj"]))
            err_q_rel_py = err_q_abs_py / abs(py_ev["q_obj"])
            err_c_py = float(np.max(np.abs(arm_ev["markov_c"] - py_ev["markov_c"])))
            err_phi_nc = float(np.max(np.abs(arm_ev["phi_hat"] - nc_ev["phi_hat"])))
            err_q_nc = float(abs(arm_ev["q_obj"] - nc_ev["q_obj"]))
            err_q_rel_nc = err_q_nc / abs(nc_ev["q_obj"])
            class_a_max = max(err_phi_py, err_q_rel_py, err_c_py)

            # --- 2. Point estimates + Seeded B=500 firm-clustered bootstrap ---
            pl_500 = build_chilean_payload(data, estimator=est, B=500)
            b500_in = td / f"{est}_b500.in"
            write_payload_bin(pl_500, b500_in)
            arm_500 = _run_native(ARM64_BIN, b500_in, td / f"{est}_b500_arm.out", pl_500.N, D, 500)
            nc_500 = _run_native(NEON_C_BIN, b500_in, td / f"{est}_b500_nc.out", pl_500.N, D, 500)
            sc_500 = _run_native(SCALAR_C_BIN, b500_in, td / f"{est}_b500_sc.out", pl_500.N, D, 500)
            py_500 = run_oracle(pl_500, use_scipy=False)
            py_sp = run_oracle(build_chilean_payload(data, estimator=est, B=0), use_scipy=True)

            err_beta_py = float(np.max(np.abs(arm_500["beta_hat"] - py_500["beta_hat"])))
            err_beta_sp = float(np.max(np.abs(arm_500["beta_hat"] - py_sp["beta_hat"])))
            err_beta_nc = float(np.max(np.abs(arm_500["beta_hat"] - nc_500["beta_hat"])))
            err_beta_sc = float(np.max(np.abs(arm_500["beta_hat"] - sc_500["beta_hat"])))
            err_q_opt_rel_py = float(abs(arm_500["q_obj"] - py_500["q_obj"]) / abs(py_500["q_obj"]))
            err_omega_py = float(np.max(np.abs(arm_500["omega_hat"] - py_500["omega_hat"])))
            err_se_py = float(np.max(np.abs(arm_500["boot_se"] - py_500["boot_se"])))
            err_se_nc = float(np.max(np.abs(arm_500["boot_se"] - nc_500["boot_se"])))
            err_se_sc = float(np.max(np.abs(arm_500["boot_se"] - sc_500["boot_se"])))

            parity_results[est] = {
                "stage1_K1": pl_500.K1,
                "fixed_theta_eval": {
                    "q_obj_fixed_theta": float(py_ev["q_obj"]),
                    "err_phi_vs_python": err_phi_py,
                    "err_eps_vs_python": err_eps_py,
                    "err_q_abs_vs_python": err_q_abs_py,
                    "err_q_rel_vs_python": err_q_rel_py,
                    "err_markov_c_vs_python": err_c_py,
                    "err_phi_vs_neon_c": err_phi_nc,
                    "err_q_abs_vs_neon_c": err_q_nc,
                    "err_q_rel_vs_neon_c": err_q_rel_nc,
                    "parity_class": _classify_parity(class_a_max),
                },
                "point_estimate": {
                    "err_beta_vs_python": err_beta_py,
                    "err_beta_vs_scipy": err_beta_sp,
                    "err_beta_vs_neon_c": err_beta_nc,
                    "err_beta_vs_scalar_c": err_beta_sc,
                    "err_q_opt_rel_vs_python": err_q_opt_rel_py,
                    "err_omega_vs_python": err_omega_py,
                    "parity_class_vs_neon_c": _classify_parity(err_beta_nc),
                    "parity_class_vs_scalar_c": _classify_parity(err_beta_sc),
                    "parity_class_vs_python": _classify_parity(err_beta_py),
                },
                "bootstrap_b500": {
                    "B": 500,
                    "seed": pl_500.seed,
                    "err_se_vs_python": err_se_py,
                    "err_se_vs_neon_c": err_se_nc,
                    "err_se_vs_scalar_c": err_se_sc,
                    "parity_class_vs_neon_c": _classify_parity(err_se_nc),
                    "parity_class_vs_scalar_c": _classify_parity(err_se_sc),
                    "parity_class_vs_python": _classify_parity(err_se_py),
                },
            }

            # --- 3. Randomized-Order Interleaved Equal-Rep B=1,000 Benchmark (all 4 engines!) ---
            pl_1000 = build_chilean_payload(data, estimator=est, B=1000)
            b1000_in = td / f"{est}_b1000.in"
            write_payload_bin(pl_1000, b1000_in)

            # Warmup ALL 4 engines (including Python!) before timed rounds
            _run_native(ARM64_BIN, b1000_in, td / f"{est}_w_arm.out", pl_1000.N, D, 1000)
            _run_native(NEON_C_BIN, b1000_in, td / f"{est}_w_nc.out", pl_1000.N, D, 1000)
            _run_native(SCALAR_C_BIN, b1000_in, td / f"{est}_w_sc.out", pl_1000.N, D, 1000)
            run_oracle(build_chilean_payload(data, estimator=est, B=20), use_scipy=False)

            times_ms: dict[str, list[float]] = {
                "arm64_neon": [],
                "neon_c": [],
                "scalar_c": [],
                "python_numpy": [],
            }
            order_per_rep: list[list[str]] = []
            arm_1000 = None
            nc_1000 = None

            engines = ["arm64_neon", "neon_c", "scalar_c", "python_numpy"]
            for rep in range(n_reps):
                order = list(engines)
                rng.shuffle(order)
                order_per_rep.append(order)
                for eng in order:
                    if eng == "arm64_neon":
                        r_arm = _run_native(ARM64_BIN, b1000_in, td / f"{est}_r{rep}_arm.out", pl_1000.N, D, 1000)
                        times_ms[eng].append(r_arm["elapsed_s"] * 1e3)
                        arm_1000 = r_arm
                    elif eng == "neon_c":
                        r_nc = _run_native(NEON_C_BIN, b1000_in, td / f"{est}_r{rep}_nc.out", pl_1000.N, D, 1000)
                        times_ms[eng].append(r_nc["elapsed_s"] * 1e3)
                        nc_1000 = r_nc
                    elif eng == "scalar_c":
                        r_sc = _run_native(SCALAR_C_BIN, b1000_in, td / f"{est}_r{rep}_sc.out", pl_1000.N, D, 1000)
                        times_ms[eng].append(r_sc["elapsed_s"] * 1e3)
                    else:
                        r_py = run_oracle(pl_1000, use_scipy=False)
                        times_ms[eng].append(r_py["elapsed_s"] * 1e3)

            assert arm_1000 is not None and nc_1000 is not None
            measured_cntfrq_arm64 = int(arm_1000["cntfrq"])
            measured_cntfrq_c = int(nc_1000["cntfrq"])

            med = {k: float(statistics.median(v)) for k, v in times_ms.items()}
            mn = {k: float(min(v)) for k, v in times_ms.items()}
            mx = {k: float(max(v)) for k, v in times_ms.items()}
            iqr = {k: float(np.percentile(v, 75) - np.percentile(v, 25)) for k, v in times_ms.items()}
            boot_per_s = {k: float(1000.0 / (med[k] / 1e3)) for k in med}
            benchmarks[est] = {
                "B": 1000,
                "reps": n_reps,
                "interleaved": True,
                "randomized_order": True,
                "order_per_rep": order_per_rep,
                "python_baseline_note": (
                    "Pure Python/NumPy custom Nelder-Mead (use_scipy=False) without per-firm Gram "
                    "precomputation or active-row compaction (readable reference baseline)."
                ),
                "trials_ms": times_ms,
                "min_ms": mn,
                "median_ms": med,
                "max_ms": mx,
                "iqr_ms": iqr,
                "boot_per_sec": boot_per_s,
                "speedup_arm64_vs_neon_c": float(med["neon_c"] / med["arm64_neon"]),
                "speedup_arm64_vs_scalar_c": float(med["scalar_c"] / med["arm64_neon"]),
                "speedup_arm64_vs_python": float(med["python_numpy"] / med["arm64_neon"]),
                "cntfrq_arm64_hz": int(arm_1000["cntfrq"]),
                "cntfrq_c_hz": int(nc_1000["cntfrq"]),
            }

            om = arm_1000["omega_hat"]
            boot_draws = arm_1000["boot_betas"]
            se_label = (
                "Firm-clustered block bootstrap (B=1,000, basin-conditional on theta0=[0.20, 0.17, 0.12], "
                "SplitMix64 seed=20261224)"
                if est == "ACF"
                else "Firm-clustered block bootstrap (B=1,000, SplitMix64 seed=20261224)"
            )
            empirical_estimates[est] = {
                "param_names": pl_1000.param_names,
                "beta_hat": [float(x) for x in arm_1000["beta_hat"]],
                "se": [float(x) for x in arm_1000["boot_se"]],
                "ci95_normal": [
                    [
                        float(arm_1000["beta_hat"][j] - 1.96 * arm_1000["boot_se"][j]),
                        float(arm_1000["beta_hat"][j] + 1.96 * arm_1000["boot_se"][j]),
                    ]
                    for j in range(D)
                ],
                "ci95_percentile": [
                    [
                        float(np.percentile(boot_draws[:, j], 2.5)),
                        float(np.percentile(boot_draws[:, j], 97.5)),
                    ]
                    for j in range(D)
                ],
                "se_type": se_label,
                "tfp_definition": "phi_hat - X*beta_hat (Stage-1 residual eps purged)",
                "q_obj": float(arm_1000["q_obj"]),
                "markov_c": [float(x) for x in arm_1000["markov_c"]],
                "n_iter_full": int(arm_1000["n_iter_full"]),
                "rts": float(np.sum(arm_1000["beta_hat"])),
                "omega_summary": {
                    "mean": float(np.mean(om)),
                    "std": float(np.std(om, ddof=1)),
                    "p10": float(np.percentile(om, 10)),
                    "p50": float(np.percentile(om, 50)),
                    "p90": float(np.percentile(om, 90)),
                    "p90_p10": float(np.percentile(om, 90) - np.percentile(om, 10)),
                },
            }

            print(
                f"[{est:3s} B=1000 med/{n_reps}r] "
                f"ARM64={med['arm64_neon']:.2f}ms [{mn['arm64_neon']:.2f}-{mx['arm64_neon']:.2f}] "
                f"({boot_per_s['arm64_neon']:.0f}/s) | "
                f"NEON-C={med['neon_c']:.2f}ms ({benchmarks[est]['speedup_arm64_vs_neon_c']:.2f}x) | "
                f"Scalar-C={med['scalar_c']:.2f}ms ({benchmarks[est]['speedup_arm64_vs_scalar_c']:.2f}x) | "
                f"Python={med['python_numpy']:.1f}ms ({benchmarks[est]['speedup_arm64_vs_python']:.1f}x)"
            )

        # --- 4. Multi-Start ACF Basin Sensitivity Table (B=1,000 basin-conditional SEs) ---
        starts = [
            ("LP neighborhood (headline)", [0.20, 0.17, 0.12]),
            ("OP neighborhood", [0.32, 0.26, 0.16]),
            ("Equal weights", [0.33, 0.33, 0.33]),
            ("OLS neighborhood", [0.46, 0.37, 0.32]),
            ("High start [0.5, 0.5, 0.5]", [0.50, 0.50, 0.50]),
        ]
        for idx, (label, th0) in enumerate(starts):
            pl_ms = build_chilean_payload(data, estimator="ACF", B=1000, theta0=th0)
            in_ms = td / f"acf_ms_{idx}.in"
            out_ms = td / f"acf_ms_{idx}.out"
            write_payload_bin(pl_ms, in_ms)
            res_ms = _run_native(ARM64_BIN, in_ms, out_ms, pl_ms.N, 3, 1000)
            mean_mom = _compute_acf_mean_moments(pl_ms, res_ms["phi_hat"], res_ms["beta_hat"])
            basin = "Zero-moment root (high RTS)" if res_ms["q_obj"] < 1e-12 else "Interior local min (non-zero moments)"
            acf_multistart.append(
                {
                    "label": label,
                    "theta0": th0,
                    "beta_hat": [float(x) for x in res_ms["beta_hat"]],
                    "se_basin_conditional": [float(x) for x in res_ms["boot_se"]],
                    "rts": float(np.sum(res_ms["beta_hat"])),
                    "q_obj": float(res_ms["q_obj"]),
                    "mean_moments": mean_mom,
                    "n_iter_full": int(res_ms["n_iter_full"]),
                    "basin": basin,
                }
            )
            print(
                f"  [ACF multi-start] {label:28s} theta0={th0} -> "
                f"beta={np.round(res_ms['beta_hat'], 4)} RTS={np.sum(res_ms['beta_hat']):.3f} "
                f"Q={res_ms['q_obj']:.3e} SE={np.round(res_ms['boot_se'], 4)}"
            )

    out_payload = {
        "hardware": {
            "cpu_brand": cpu_brand,
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "clang": clang_ver,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cntfrq_arm64_hz": measured_cntfrq_arm64,
            "cntvct_arm64_resolution_ns": 1e9 / float(measured_cntfrq_arm64),
            "cntfrq_c_hz": measured_cntfrq_c,
            "cntvct_c_resolution_ns": 1e9 / float(measured_cntfrq_c),
        },
        "binary": {
            "path": "dist/prodfn_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "instruction_count": code_insns,
            "neon_2d_count": neon_2d_count,
            "sha256": hashlib.sha256(ARM64_BIN.read_bytes()).hexdigest(),
        },
        "dataset": {
            "name": "Chilean Manufacturing Plants Panel (ENIA 1996-2006)",
            "source": "CRAN prodest (chilean.rda)",
            "n_obs": len(data["Y"]),
            "n_firms": len(np.unique(data["idvar"])),
            "n_lag_pairs": measured_n_lag_pairs,
        },
        "stata_oracle": stata_status,
        "parity": parity_results,
        "empirical_estimates": empirical_estimates,
        "acf_multistart": acf_multistart,
        "benchmarks_b1000": benchmarks,
    }
    OUT_JSON.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
