"""Strict parity tests (Class A fixed-theta, Class B point estimates, Class C seeded B=500
firm-clustered bootstrap SEs) and adversarial malformed/NaN/singular/non-convergence safety tests
for dist/prodfn_arm64, build/prodfn_c_simd, and build/prodfn_c.
"""

from __future__ import annotations

import pathlib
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


@pytest.mark.parametrize("estimator", ["OP", "LP", "ACF"])
def test_class_a_fixed_theta_stage1_stage2_parity(chilean_data: dict[str, np.ndarray], estimator: str) -> None:
    """Class A parity (< 1e-12) for Stage 1 phi_hat/eps_hat and Stage 2 objective & Markov coeffs."""
    pl = build_chilean_payload(chilean_data, estimator=estimator, B=0, flags=FLAG_EVAL_ONLY)
    D = pl.n_free + pl.n_state
    py = run_oracle(pl, use_scipy=False)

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
        err_q_rel = abs(arm["q_obj"] - py["q_obj"]) / max(1.0, abs(py["q_obj"]))
        err_c = float(np.max(np.abs(arm["markov_c"] - py["markov_c"])))

        assert err_phi < 1e-12 and err_eps < 1e-12 and err_q_rel < 1e-12 and err_c < 1e-12

        if NEON_C_BIN.exists():
            out_nc_p = td / "nc.out"
            res_nc = subprocess.run([str(NEON_C_BIN), str(in_p), str(out_nc_p)], capture_output=True, text=True, timeout=5, check=False)
            assert res_nc.returncode == 0
            nc = read_output_bin(out_nc_p, pl.N, D, 0)
            assert float(np.max(np.abs(arm["phi_hat"] - nc["phi_hat"]))) < 1e-12
            assert abs(arm["q_obj"] - nc["q_obj"]) / max(1.0, abs(nc["q_obj"])) < 1e-13


@pytest.mark.parametrize("estimator", ["OP", "LP", "ACF"])
def test_class_b_and_c_point_estimates_and_b500_bootstrap(
    chilean_data: dict[str, np.ndarray], estimator: str
) -> None:
    """Verify full point estimates, implied TFP omega_hat, and seeded B=500 bootstrap SEs."""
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
        # Strict `and` assertions across every metric (zero weak `or`)
        assert np.all(np.isfinite(arm["beta_hat"])) and np.all(np.isfinite(arm["boot_se"]))
        assert np.all(arm["boot_se"] > 0.0)
        assert err_beta < 1e-7 and err_omega < 2e-6 and err_se < 1e-7

        if NEON_C_BIN.exists():
            out_nc_p = td / "nc.out"
            res_nc = subprocess.run([str(NEON_C_BIN), str(in_p), str(out_nc_p)], capture_output=True, text=True, timeout=10, check=False)
            assert res_nc.returncode == 0
            nc = read_output_bin(out_nc_p, pl.N, D, 500)
            assert float(np.max(np.abs(arm["beta_hat"] - nc["beta_hat"]))) < 1e-12
            assert float(np.max(np.abs(arm["boot_se"] - nc["boot_se"]))) < 1e-7

        if SCALAR_C_BIN.exists():
            out_sc_p = td / "sc.out"
            res_sc = subprocess.run([str(SCALAR_C_BIN), str(in_p), str(out_sc_p)], capture_output=True, text=True, timeout=10, check=False)
            assert res_sc.returncode == 0
            sc = read_output_bin(out_sc_p, pl.N, D, 500)
            assert float(np.max(np.abs(arm["beta_hat"] - sc["beta_hat"]))) < 1e-7
            assert float(np.max(np.abs(arm["boot_se"] - sc["boot_se"]))) < 1e-7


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
