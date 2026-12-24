"""Strict parity tests (Class A fixed-theta & ARM64-vs-NEON-C, Class C derivative-free
point estimates & seeded B=500 firm-clustered bootstrap SEs across FP64 summation orders),
multi-start ACF reproduction, NaN SE / stdout Q_OBJ checks, and adversarial malformed /
1e155 overflow / unknown-flag / NaN / singular / non-convergence safety tests across
dist/prodfn_arm64, build/prodfn_c_simd, and build/prodfn_c.
"""

from __future__ import annotations

import pathlib
import re
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from baselines.python.prodfn_oracle import (
    FLAG_EVAL_ONLY,
    MAGIC,
    build_chilean_payload,
    load_chilean_csv,
    read_output_bin,
    run_oracle,
    write_payload_bin,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARM64_BIN = ROOT / "dist" / "prodfn_arm64"
NEON_C_BIN = ROOT / "build" / "prodfn_c_simd"
SCALAR_C_BIN = ROOT / "build" / "prodfn_c"
CSV_PATH = ROOT / "data" / "chilean.csv"


@pytest.fixture(scope="module")
def chilean_data() -> dict[str, np.ndarray]:
    return load_chilean_csv(CSV_PATH)


def _require_all_binaries() -> list[pathlib.Path]:
    for b in (ARM64_BIN, NEON_C_BIN, SCALAR_C_BIN):
        assert b.exists(), f"Required compiled binary missing: {b}"
    return [ARM64_BIN, NEON_C_BIN, SCALAR_C_BIN]


@pytest.mark.parametrize("estimator", ["OP", "LP", "ACF"])
def test_class_a_fixed_theta_stage1_stage2_parity(chilean_data: dict[str, np.ndarray], estimator: str) -> None:
    """Class A parity (< 1e-12) for Stage 1 phi_hat/eps_hat and Stage 2 true relative |ΔQ|/|Q| & Markov coeffs."""
    _require_all_binaries()
    pl = build_chilean_payload(chilean_data, estimator=estimator, B=0, flags=FLAG_EVAL_ONLY)
    D = pl.n_free + pl.n_state
    py = run_oracle(pl, use_scipy=False)
    assert abs(py["q_obj"]) > 0.0

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        in_p = td / "in.bin"
        write_payload_bin(pl, in_p)

        out_arm_p = td / "arm.out"
        res_arm = subprocess.run([str(ARM64_BIN), str(in_p), str(out_arm_p)], capture_output=True, text=True, timeout=5, check=False)
        assert res_arm.returncode == 0 and out_arm_p.exists()
        arm = read_output_bin(out_arm_p, pl.N, D, 0)

        err_phi = float(np.max(np.abs(arm["phi_hat"] - py["phi_hat"])))
        err_eps = float(np.max(np.abs(arm["eps_hat"] - py["eps_hat"])))
        err_q_rel = abs(arm["q_obj"] - py["q_obj"]) / abs(py["q_obj"])
        err_c = float(np.max(np.abs(arm["markov_c"] - py["markov_c"])))

        assert err_phi < 1e-12 and err_eps < 1e-12 and err_q_rel < 1e-12 and err_c < 1e-12

        out_nc_p = td / "nc.out"
        res_nc = subprocess.run([str(NEON_C_BIN), str(in_p), str(out_nc_p)], capture_output=True, text=True, timeout=5, check=False)
        assert res_nc.returncode == 0
        nc = read_output_bin(out_nc_p, pl.N, D, 0)
        assert float(np.max(np.abs(arm["phi_hat"] - nc["phi_hat"]))) < 1e-12
        assert abs(arm["q_obj"] - nc["q_obj"]) / abs(nc["q_obj"]) < 1e-13

        out_sc_p = td / "sc.out"
        res_sc = subprocess.run([str(SCALAR_C_BIN), str(in_p), str(out_sc_p)], capture_output=True, text=True, timeout=5, check=False)
        assert res_sc.returncode == 0
        sc = read_output_bin(out_sc_p, pl.N, D, 0)
        assert float(np.max(np.abs(arm["phi_hat"] - sc["phi_hat"]))) < 1e-12
        assert abs(arm["q_obj"] - sc["q_obj"]) / abs(sc["q_obj"]) < 1e-11


@pytest.mark.parametrize("estimator", ["OP", "LP", "ACF"])
def test_class_a_and_c_point_estimates_and_b500_bootstrap(
    chilean_data: dict[str, np.ndarray], estimator: str
) -> None:
    """Verify Class A ARM64-vs-NEON-C point parity (< 1e-12) and Class C (< 1e-6)
    derivative-free Nelder-Mead point & seeded B=500 bootstrap SE parity across
    FP64 summation orders (ARM64 vs Python/BLAS and ARM64 vs Scalar-C), plus
    relative minimized-objective agreement (< 1e-10).
    """
    _require_all_binaries()
    pl = build_chilean_payload(chilean_data, estimator=estimator, B=500)
    D = pl.n_free + pl.n_state
    py = run_oracle(pl, use_scipy=False)

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        in_p = td / "in.bin"
        write_payload_bin(pl, in_p)

        out_arm_p = td / "arm.out"
        res = subprocess.run([str(ARM64_BIN), str(in_p), str(out_arm_p)], capture_output=True, text=True, timeout=10, check=False)
        assert res.returncode == 0
        arm = read_output_bin(out_arm_p, pl.N, D, 500)

        err_beta = float(np.max(np.abs(arm["beta_hat"] - py["beta_hat"])))
        err_omega = float(np.max(np.abs(arm["omega_hat"] - py["omega_hat"])))
        err_se = float(np.max(np.abs(arm["boot_se"] - py["boot_se"])))
        err_q_opt_rel = abs(arm["q_obj"] - py["q_obj"]) / abs(py["q_obj"])
        assert np.all(np.isfinite(arm["beta_hat"])) and np.all(np.isfinite(arm["boot_se"]))
        assert np.all(arm["boot_se"] > 0.0)
        assert err_beta < 1e-6 and err_omega < 1e-5 and err_se < 1e-6 and err_q_opt_rel < 1e-10

        out_nc_p = td / "nc.out"
        res_nc = subprocess.run([str(NEON_C_BIN), str(in_p), str(out_nc_p)], capture_output=True, text=True, timeout=10, check=False)
        assert res_nc.returncode == 0
        nc = read_output_bin(out_nc_p, pl.N, D, 500)
        assert float(np.max(np.abs(arm["beta_hat"] - nc["beta_hat"]))) < 1e-12
        assert float(np.max(np.abs(arm["boot_se"] - nc["boot_se"]))) < 1e-6

        out_sc_p = td / "sc.out"
        res_sc = subprocess.run([str(SCALAR_C_BIN), str(in_p), str(out_sc_p)], capture_output=True, text=True, timeout=10, check=False)
        assert res_sc.returncode == 0
        sc = read_output_bin(out_sc_p, pl.N, D, 500)
        assert float(np.max(np.abs(arm["beta_hat"] - sc["beta_hat"]))) < 1e-6
        assert float(np.max(np.abs(arm["boot_se"] - sc["boot_se"]))) < 1e-6


def test_bootstrap_se_nan_when_b_le_1_and_stdout_q_obj_full_sample(
    chilean_data: dict[str, np.ndarray],
) -> None:
    """Verify B=0 and B=1 emit NaN for boot_se across all 4 engines, and B>0 stdout Q_OBJ
    reports the full-sample objective (not the last bootstrap draw) across all 3 binaries.
    """
    bins = _require_all_binaries()
    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        for B in (0, 1):
            pl = build_chilean_payload(chilean_data, estimator="ACF", B=B)
            D = pl.n_free + pl.n_state
            py = run_oracle(pl, use_scipy=False)
            assert np.all(np.isnan(py["boot_se"])), f"Python B={B} boot_se must be NaN"

            in_p = td / f"b{B}.in"
            write_payload_bin(pl, in_p)
            for idx, bpath in enumerate(bins):
                out_p = td / f"b{B}_{idx}.out"
                r = subprocess.run([str(bpath), str(in_p), str(out_p)], capture_output=True, text=True, timeout=5, check=False)
                assert r.returncode == 0, f"{bpath.name} failed for B={B}"
                out = read_output_bin(out_p, pl.N, D, B)
                assert np.all(np.isnan(out["boot_se"])), f"{bpath.name} B={B} boot_se must be NaN"
                assert "se=nan" in r.stdout.lower(), f"{bpath.name} B={B} stdout must print SE=nan: {r.stdout}"

        # B=10: stdout Q_OBJ must match full-sample out["q_obj"] across all 3 native binaries
        pl10 = build_chilean_payload(chilean_data, estimator="ACF", B=10)
        in10 = td / "b10.in"
        write_payload_bin(pl10, in10)
        for idx, bpath in enumerate(bins):
            out_p = td / f"b10_{idx}.out"
            r = subprocess.run([str(bpath), str(in10), str(out_p)], capture_output=True, text=True, timeout=10, check=False)
            assert r.returncode == 0
            out = read_output_bin(out_p, pl10.N, 3, 10)
            m = re.search(r"Q_OBJ=([0-9.eE+-]+)", r.stdout)
            assert m is not None, f"Missing Q_OBJ in stdout of {bpath.name}: {r.stdout}"
            printed_q = float(m.group(1))
            assert abs(printed_q - out["q_obj"]) < 1e-8, (
                f"{bpath.name} printed Q_OBJ={printed_q} != full-sample {out['q_obj']}"
            )


def test_acf_multistart_basins_reproducible(chilean_data: dict[str, np.ndarray]) -> None:
    """Reproduce both the LP-initialized interior basin (Q ~ 4.51e-5) and the [0.5, 0.5, 0.5]
    zero-moment basin (Q < 1e-20) on dist/prodfn_arm64.
    """
    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        pl_lp = build_chilean_payload(chilean_data, estimator="ACF", B=0, theta0=[0.20, 0.17, 0.12])
        in_lp, out_lp = td / "lp.in", td / "lp.out"
        write_payload_bin(pl_lp, in_lp)
        assert subprocess.run([str(ARM64_BIN), str(in_lp), str(out_lp)], capture_output=True, timeout=5, check=False).returncode == 0
        res_lp = read_output_bin(out_lp, pl_lp.N, 3, 0)
        assert 4.4e-5 < res_lp["q_obj"] < 4.6e-5
        assert 0.40 < float(np.sum(res_lp["beta_hat"])) < 0.50

        pl_hi = build_chilean_payload(chilean_data, estimator="ACF", B=0, theta0=[0.50, 0.50, 0.50])
        in_hi, out_hi = td / "hi.in", td / "hi.out"
        write_payload_bin(pl_hi, in_hi)
        assert subprocess.run([str(ARM64_BIN), str(in_hi), str(out_hi)], capture_output=True, timeout=5, check=False).returncode == 0
        res_hi = read_output_bin(out_hi, pl_hi.N, 3, 0)
        assert res_hi["q_obj"] < 1e-20
        assert float(np.sum(res_hi["beta_hat"])) > 1.50


def test_stage1_overflow_scaling_and_unknown_flags_rejected_all_binaries(
    chilean_data: dict[str, np.ndarray],
) -> None:
    """Scaling intercept column by 1e155 (Gram overflow to +Inf) or 1e150 (finite but
    condition number > 1e14) must be cleanly rejected with exit code 13 across ALL 3 binaries,
    and unknown header flag bits must be rejected with exit code 10 across ALL 3 binaries.
    """
    bins = _require_all_binaries()
    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        out_p = td / "out.bin"

        for scale in (1e155, 1e150):
            pl_ovf = build_chilean_payload(chilean_data, estimator="LP", B=0)
            pl_ovf.X1[0] *= scale
            in_ovf = td / f"scale_{scale:.0e}.bin"
            write_payload_bin(pl_ovf, in_ovf)
            for bpath in bins:
                r = subprocess.run([str(bpath), str(in_ovf), str(out_p)], capture_output=True, timeout=5, check=False)
                assert r.returncode == 13, f"{bpath.name} accepted {scale:.0e}-scaled intercept (rc={r.returncode})"

        for bad_flag in (2, 3, 0x100):
            pl_fl = build_chilean_payload(chilean_data, estimator="LP", B=0, flags=bad_flag)
            in_fl = td / f"flag_{bad_flag}.bin"
            write_payload_bin(pl_fl, in_fl)
            for bpath in bins:
                r = subprocess.run([str(bpath), str(in_fl), str(out_p)], capture_output=True, timeout=5, check=False)
                assert r.returncode == 10, f"{bpath.name} accepted unknown flags={bad_flag} (rc={r.returncode})"


def test_adversarial_malformed_truncated_overflow_nan_singular_nonconv(
    chilean_data: dict[str, np.ndarray],
) -> None:
    """Every invalid, truncated, overflowing, NaN/Inf, singular, or non-converging input
    must fail cleanly with a non-zero exit code within timeout=5 (never crash or hang)."""
    pl = build_chilean_payload(chilean_data, estimator="ACF", B=0)

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        good_in = td / "good.bin"
        write_payload_bin(pl, good_in)
        good_bytes = good_in.read_bytes()
        out_p = td / "out.bin"

        # 1. Missing CLI args
        r = subprocess.run([str(ARM64_BIN)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 1

        # 2. Missing input file
        r = subprocess.run([str(ARM64_BIN), str(td / "missing.bin"), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 2

        # 3. Tiny truncated file (< 128 B)
        tiny = td / "tiny.bin"
        tiny.write_bytes(b"PRODFN01" + b"\x00" * 16)
        r = subprocess.run([str(ARM64_BIN), str(tiny), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode != 0 and r.returncode > 0

        # 4. Payload truncated by 8 bytes
        trunc = td / "trunc.bin"
        trunc.write_bytes(good_bytes[:-8])
        r = subprocess.run([str(ARM64_BIN), str(trunc), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 10

        # 5. Bad magic
        bad_m = td / "bad_magic.bin"
        bad_m.write_bytes(struct.pack("<Q", 0xDEADBEEF) + good_bytes[8:])
        r = subprocess.run([str(ARM64_BIN), str(bad_m), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 10

        # 6. Integer overflow header (N = 1 << 60)
        ovf = td / "ovf.bin"
        hdr = list(struct.unpack("<16Q", good_bytes[:128]))
        hdr[2] = 1 << 60
        ovf.write_bytes(struct.pack("<16Q", *hdr) + good_bytes[128:])
        r = subprocess.run([str(ARM64_BIN), str(ovf), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 10

        # 7. Out-of-range obs_firm index
        pl_bad_firm = build_chilean_payload(chilean_data, estimator="LP", B=0)
        pl_bad_firm.obs_firm[0] = pl_bad_firm.G + 5
        bf_p = td / "bad_firm.bin"
        write_payload_bin(pl_bad_firm, bf_p)
        r = subprocess.run([str(ARM64_BIN), str(bf_p), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 11

        # 8. Cross-firm lag index mismatch
        pl_bad_lag = build_chilean_payload(chilean_data, estimator="LP", B=0)
        pl_bad_lag.lag_prev[0] = pl_bad_lag.N - 1
        bl_p = td / "bad_lag.bin"
        write_payload_bin(pl_bad_lag, bl_p)
        r = subprocess.run([str(ARM64_BIN), str(bl_p), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 11

        # 9. NaN / +Inf / -Inf in Y and theta0
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            pl_nan = build_chilean_payload(chilean_data, estimator="LP", B=0)
            pl_nan.Y[10] = bad_val
            np_p = td / "nan_y.bin"
            write_payload_bin(pl_nan, np_p)
            r = subprocess.run([str(ARM64_BIN), str(np_p), str(out_p)], capture_output=True, timeout=5, check=False)
            assert r.returncode == 12

            pl_nan_th = build_chilean_payload(chilean_data, estimator="LP", B=0)
            pl_nan_th.theta0[2] = bad_val
            nt_p = td / "nan_th.bin"
            write_payload_bin(pl_nan_th, nt_p)
            r = subprocess.run([str(ARM64_BIN), str(nt_p), str(out_p)], capture_output=True, timeout=5, check=False)
            assert r.returncode == 12

        # 10. Singular collinear Stage 1 design matrix
        pl_sing = build_chilean_payload(chilean_data, estimator="LP", B=0)
        pl_sing.X1[5] = pl_sing.X1[4].copy()
        sg_p = td / "singular.bin"
        write_payload_bin(pl_sing, sg_p)
        r = subprocess.run([str(ARM64_BIN), str(sg_p), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 13

        # 11. Non-convergence guard (max_iter = 2 on ACF)
        pl_nc = build_chilean_payload(chilean_data, estimator="ACF", B=0, max_iter=2)
        nc_p = td / "nonconv.bin"
        write_payload_bin(pl_nc, nc_p)
        r = subprocess.run([str(ARM64_BIN), str(nc_p), str(out_p)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 14

        # Verify magic constant sanity
        assert MAGIC == 0x31304E46444F5250
