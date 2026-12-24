#!/usr/bin/env python3
"""Separate Python/NumPy/SciPy reference reimplementation and binary payload generator
for Olley-Pakes (1996), Levinsohn-Petrin (2003) & Ackerberg-Caves-Frazer (2015)
production function estimation with firm-clustered block bootstrap.

Primary dataset: Chilean Manufacturing Plants Panel (ENIA 1996-2006, 2,544 obs,
497 firms, 1,944 consecutive lag pairs) from CRAN `prodest`.
"""

from __future__ import annotations

import csv
import pathlib
import struct
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

MAGIC = 0x31304E46444F5250  # b"PRODFN01" little-endian
METHOD_OPLP = 0
METHOD_ACF = 1
FLAG_EVAL_ONLY = 1

DEFAULT_SEED = 20261224
DEFAULT_STEP = 0.05
DEFAULT_XTOL = 1e-10
DEFAULT_FTOL = 1e-12
DEFAULT_MAX_ITER = 600


@dataclass
class PanelPayload:
    method: int
    method_name: str
    param_names: list[str]
    N: int
    G: int
    N_lag: int
    K1: int
    n_free: int
    n_state: int
    B: int
    seed: int
    max_iter: int
    flags: int
    simplex_step: float
    xtol: float
    ftol: float
    theta0: np.ndarray       # (D,) float64
    obs_firm: np.ndarray     # (N,) uint64
    lag_cur: np.ndarray      # (N_lag,) uint64
    lag_prev: np.ndarray     # (N_lag,) uint64
    Y: np.ndarray            # (N,) float64
    X1: np.ndarray           # (K1, N) float64 column-major
    X_prod: np.ndarray       # (D, N) float64 column-major
    Z: np.ndarray            # (D, N_lag) float64 column-major


def splitmix64_next(state: int) -> tuple[int, int]:
    """Exact 64-bit SplitMix64 PRNG step (matches ARM64 and C bit-for-bit)."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def load_chilean_csv(csv_path: pathlib.Path) -> dict[str, np.ndarray]:
    """Read pinned LF-terminated Chilean ENIA panel CSV."""
    rows: list[tuple[int, int, float, float, float, float, float, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                (
                    int(r["idvar"]),
                    int(r["timevar"]),
                    float(r["Y"]),
                    float(r["sX"]),
                    float(r["fX1"]),
                    float(r["fX2"]),
                    float(r["pX"]),
                    float(r["inv"]),
                )
            )
    rows.sort(key=lambda t: (t[0], t[1]))
    arr = np.array(rows, dtype=np.float64)
    return {
        "idvar": arr[:, 0].astype(np.int64),
        "timevar": arr[:, 1].astype(np.int64),
        "Y": arr[:, 2].copy(),
        "sX": arr[:, 3].copy(),
        "fX1": arr[:, 4].copy(),
        "fX2": arr[:, 5].copy(),
        "pX": arr[:, 6].copy(),
        "inv": arr[:, 7].copy(),
    }


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x, ddof=0))
    if sd <= 0.0:
        raise ValueError("Zero variance column cannot be standardized")
    return (x - float(np.mean(x))) / sd


def _poly_cols_ortho(cols: list[np.ndarray], deg: int = 3) -> list[np.ndarray]:
    """Complete multivariate polynomial terms of total degree 1..deg (excluding constant),
    QR-orthonormalized (mean-zero, scaled by sqrt(N)) so span([1, poly]) is mathematically
    invariant while eliminating cubic Vandermonde ill-conditioning."""
    p = len(cols)
    raw: list[np.ndarray] = []
    for i in range(p):
        raw.append(cols[i])
    if deg >= 2:
        for i in range(p):
            for j in range(i, p):
                raw.append(cols[i] * cols[j])
    if deg >= 3:
        for i in range(p):
            for j in range(i, p):
                for m in range(j, p):
                    raw.append(cols[i] * cols[j] * cols[m])
    mat = np.column_stack(raw)
    mat = mat - mat.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(mat, mode="reduced")
    Q = Q * np.sqrt(mat.shape[0])
    return [Q[:, j].copy() for j in range(Q.shape[1])]


def build_chilean_payload(
    data: dict[str, np.ndarray],
    estimator: str = "ACF",
    B: int = 500,
    seed: int = DEFAULT_SEED,
    max_iter: int = DEFAULT_MAX_ITER,
    flags: int = 0,
    theta0: list[float] | None = None,
    simplex_step: float = DEFAULT_STEP,
    xtol: float = DEFAULT_XTOL,
    ftol: float = DEFAULT_FTOL,
) -> PanelPayload:
    """Build standardized column-major payload for OP, LP, or ACF on the Chilean ENIA panel."""
    est = estimator.upper()
    if est not in ("OP", "LP", "ACF"):
        raise ValueError(f"Unsupported estimator: {estimator}")

    ids = data["idvar"]
    ts = data["timevar"]
    Y = data["Y"]
    k = data["sX"]
    f1 = data["fX1"]
    f2 = data["fX2"]
    m = data["pX"]
    inv = data["inv"]
    N = len(Y)

    _, firm_idx = np.unique(ids, return_inverse=True)
    obs_firm = firm_idx.astype(np.uint64)
    G = int(obs_firm.max()) + 1

    lag_cur_list: list[int] = []
    lag_prev_list: list[int] = []
    for i in range(1, N):
        if ids[i] == ids[i - 1] and ts[i] == ts[i - 1] + 1:
            lag_cur_list.append(i)
            lag_prev_list.append(i - 1)
    lag_cur = np.array(lag_cur_list, dtype=np.uint64)
    lag_prev = np.array(lag_prev_list, dtype=np.uint64)
    N_lag = len(lag_cur)

    n_free = 2
    n_state = 1
    param_names = ["fX1 (skilled labor)", "fX2 (unskilled labor)", "sX (capital)"]
    X_prod = np.vstack([f1, f2, k]).astype(np.float64)
    Z = np.vstack([f1[lag_prev], f2[lag_prev], k[lag_cur]]).astype(np.float64)

    if est == "OP":
        method = METHOD_OPLP
        poly = _poly_cols_ortho([_zscore(k), _zscore(inv)], deg=3)
        X1 = np.vstack([np.ones(N), f1, f2, *poly]).astype(np.float64)
        th0 = np.array([0.0, 0.0, 0.20] if theta0 is None else theta0, dtype=np.float64)
    elif est == "LP":
        method = METHOD_OPLP
        poly = _poly_cols_ortho([_zscore(k), _zscore(m)], deg=3)
        X1 = np.vstack([np.ones(N), f1, f2, *poly]).astype(np.float64)
        th0 = np.array([0.0, 0.0, 0.20] if theta0 is None else theta0, dtype=np.float64)
    else:
        method = METHOD_ACF
        poly = _poly_cols_ortho([_zscore(f1), _zscore(f2), _zscore(k), _zscore(m)], deg=3)
        X1 = np.vstack([np.ones(N), *poly]).astype(np.float64)
        # Initialize in LP neighborhood to stay in the economically valid interior basin
        th0 = np.array([0.20, 0.17, 0.12] if theta0 is None else theta0, dtype=np.float64)

    return PanelPayload(
        method=method,
        method_name=est,
        param_names=param_names,
        N=N,
        G=G,
        N_lag=N_lag,
        K1=X1.shape[0],
        n_free=n_free,
        n_state=n_state,
        B=B,
        seed=seed,
        max_iter=max_iter,
        flags=flags,
        simplex_step=simplex_step,
        xtol=xtol,
        ftol=ftol,
        theta0=th0,
        obs_firm=obs_firm,
        lag_cur=lag_cur,
        lag_prev=lag_prev,
        Y=Y.astype(np.float64),
        X1=np.ascontiguousarray(X1, dtype=np.float64),
        X_prod=np.ascontiguousarray(X_prod, dtype=np.float64),
        Z=np.ascontiguousarray(Z, dtype=np.float64),
    )


def write_payload_bin(payload: PanelPayload, path: pathlib.Path) -> int:
    """Serialize PanelPayload to the exact 8-byte-aligned binary format."""
    step_bits = struct.unpack("<Q", struct.pack("<d", payload.simplex_step))[0]
    xtol_bits = struct.unpack("<Q", struct.pack("<d", payload.xtol))[0]
    ftol_bits = struct.unpack("<Q", struct.pack("<d", payload.ftol))[0]
    hdr = struct.pack(
        "<16Q",
        MAGIC,
        payload.method,
        payload.N,
        payload.G,
        payload.N_lag,
        payload.K1,
        payload.n_free,
        payload.n_state,
        payload.B,
        payload.seed,
        payload.max_iter,
        payload.flags,
        step_bits,
        xtol_bits,
        ftol_bits,
        0,
    )
    parts = [
        hdr,
        np.ascontiguousarray(payload.theta0, dtype="<f8").tobytes(),
        np.ascontiguousarray(payload.obs_firm, dtype="<u8").tobytes(),
        np.ascontiguousarray(payload.lag_cur, dtype="<u8").tobytes(),
        np.ascontiguousarray(payload.lag_prev, dtype="<u8").tobytes(),
        np.ascontiguousarray(payload.Y, dtype="<f8").tobytes(),
        np.ascontiguousarray(payload.X1, dtype="<f8").tobytes(),
        np.ascontiguousarray(payload.X_prod, dtype="<f8").tobytes(),
        np.ascontiguousarray(payload.Z, dtype="<f8").tobytes(),
    ]
    raw = b"".join(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw)


def read_output_bin(path: pathlib.Path, N: int, D: int, B: int) -> dict:
    """Parse binary output emitted by ARM64, NEON-C, or Scalar-C kernels."""
    raw = path.read_bytes()
    # Layout:
    # uint64 magic_out (0x313054554F445250 "PRDOUT01")
    # uint64 ticks
    # uint64 cntfrq
    # uint64 n_iter_full
    # float64 q_obj
    # float64 markov_c[4]
    # float64 beta_hat[D]
    # float64 boot_se[D]
    # float64 phi_hat[N]
    # float64 eps_hat[N]
    # float64 omega_hat[N]
    # float64 boot_betas[B * D]
    off = 0
    magic_out, ticks, cntfrq, n_iter = struct.unpack_from("<4Q", raw, off)
    off += 32
    if magic_out != 0x313054554F445250:
        raise ValueError(f"Bad output magic: {hex(magic_out)}")
    (q_obj,) = struct.unpack_from("<d", raw, off)
    off += 8
    markov_c = np.frombuffer(raw, dtype="<f8", count=4, offset=off).copy()
    off += 32
    beta_hat = np.frombuffer(raw, dtype="<f8", count=D, offset=off).copy()
    off += 8 * D
    boot_se = np.frombuffer(raw, dtype="<f8", count=D, offset=off).copy()
    off += 8 * D
    phi_hat = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    eps_hat = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    omega_hat = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    boot_betas = np.frombuffer(raw, dtype="<f8", count=B * D, offset=off).reshape(B, D).copy()
    off += 8 * B * D
    if off != len(raw):
        raise ValueError(f"Output size mismatch: expected {off}, got {len(raw)}")
    return {
        "ticks": int(ticks),
        "cntfrq": int(cntfrq),
        "elapsed_s": float(ticks) / float(cntfrq) if cntfrq > 0 else 0.0,
        "n_iter_full": int(n_iter),
        "q_obj": float(q_obj),
        "markov_c": markov_c,
        "beta_hat": beta_hat,
        "boot_se": boot_se,
        "phi_hat": phi_hat,
        "eps_hat": eps_hat,
        "omega_hat": omega_hat,
        "boot_betas": boot_betas,
    }


def _solve_markov_cubic(
    omega: np.ndarray, omega_lag: np.ndarray, w_lag: np.ndarray, w_tot: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """Weighted cubic Markov projection omega = g(omega_lag - mu) + xi using centered Hankel moments."""
    mu = float(np.dot(w_lag, omega_lag)) / w_tot
    u = omega_lag - mu
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    u5 = u4 * u
    u6 = u3 * u3

    m0 = w_tot
    m1 = float(np.dot(w_lag, u))
    m2 = float(np.dot(w_lag, u2))
    m3 = float(np.dot(w_lag, u3))
    m4 = float(np.dot(w_lag, u4))
    m5 = float(np.dot(w_lag, u5))
    m6 = float(np.dot(w_lag, u6))

    A = np.array(
        [
            [m0, m1, m2, m3],
            [m1, m2, m3, m4],
            [m2, m3, m4, m5],
            [m3, m4, m5, m6],
        ],
        dtype=np.float64,
    )
    wo = w_lag * omega
    rhs = np.array(
        [
            float(np.sum(wo)),
            float(np.dot(wo, u)),
            float(np.dot(wo, u2)),
            float(np.dot(wo, u3)),
        ],
        dtype=np.float64,
    )
    c = np.linalg.solve(A, rhs)
    g_hat = ((c[3] * u + c[2]) * u + c[1]) * u + c[0]
    return c, mu, g_hat


def _nelder_mead_exact(
    obj_fn,
    x0: np.ndarray,
    step: float,
    xtol: float,
    ftol: float,
    max_iter: int,
) -> tuple[np.ndarray, float, int]:
    """Standard deterministic Nelder-Mead simplex (alpha=1, gamma=2, rho=0.5, sigma=0.5)."""
    dim = len(x0)
    simplex = np.zeros((dim + 1, dim), dtype=np.float64)
    fvals = np.zeros(dim + 1, dtype=np.float64)
    simplex[0] = x0.copy()
    fvals[0] = obj_fn(simplex[0])
    for j in range(dim):
        v = x0.copy()
        v[j] += step
        simplex[j + 1] = v
        fvals[j + 1] = obj_fn(v)

    n_iter = 0
    converged = False
    for it in range(max_iter):
        # Insertion/bubble sort simplex vertices by ascending fval (stable)
        order = np.argsort(fvals, kind="mergesort")
        simplex = simplex[order]
        fvals = fvals[order]

        # Convergence check (NaN-safe: fail if any non-finite)
        if not np.all(np.isfinite(fvals)):
            raise FloatingPointError("Non-finite objective in Nelder-Mead")
        f_span = float(np.max(np.abs(fvals[1:] - fvals[0])))
        x_span = float(np.max(np.abs(simplex[1:] - simplex[0])))
        if f_span <= ftol * (1.0 + abs(float(fvals[0]))) and x_span <= xtol:
            n_iter = it
            converged = True
            break

        n_iter = it + 1
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = obj_fn(xr)

        if fvals[0] <= fr < fvals[-2]:
            simplex[-1] = xr
            fvals[-1] = fr
        elif fr < fvals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            fe = obj_fn(xe)
            if fe < fr:
                simplex[-1] = xe
                fvals[-1] = fe
            else:
                simplex[-1] = xr
                fvals[-1] = fr
        else:
            if fr < fvals[-1]:
                # Outside contraction
                xc = centroid + 0.5 * (xr - centroid)
                fc = obj_fn(xc)
                if fc <= fr:
                    simplex[-1] = xc
                    fvals[-1] = fc
                    continue
            else:
                # Inside contraction
                xc = centroid + 0.5 * (simplex[-1] - centroid)
                fc = obj_fn(xc)
                if fc < fvals[-1]:
                    simplex[-1] = xc
                    fvals[-1] = fc
                    continue
            # Shrink toward best vertex
            for i in range(1, dim + 1):
                simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                fvals[i] = obj_fn(simplex[i])

    if not converged:
        raise RuntimeError(f"Nelder-Mead did not converge within max_iter={max_iter}")
    order = np.argsort(fvals, kind="mergesort")
    return simplex[order[0]].copy(), float(fvals[order[0]]), n_iter


def _estimate_single(
    payload: PanelPayload,
    w_obs: np.ndarray,
    w_lag: np.ndarray,
    X_cur: np.ndarray,
    X_prev: np.ndarray,
    Y_cur: np.ndarray,
    use_scipy: bool = False,
) -> dict:
    """Run Stage 1 + Stage 2 for a single weight vector (full sample or bootstrap draw)."""
    w_tot = float(np.sum(w_lag))

    # Stage 1: weighted OLS (X1' W X1) gamma = X1' W Y
    X1_T = payload.X1.T  # (N, K1)
    XtWX = (payload.X1 * w_obs[None, :]) @ X1_T
    XtWY = payload.X1 @ (w_obs * payload.Y)
    gamma = np.linalg.solve(XtWX, XtWY)
    phi_hat = X1_T @ gamma
    eps_hat = payload.Y - phi_hat

    if payload.method == METHOD_OPLP:
        bf = gamma[1 : 1 + payload.n_free]
        fx_lin = payload.X_prod[: payload.n_free].T @ bf
        phi_c = phi_hat - fx_lin
        y_c = payload.Y - fx_lin
        phi_c_cur = phi_c[payload.lag_cur]
        phi_c_prev = phi_c[payload.lag_prev]
        y_c_cur = y_c[payload.lag_cur]
        S_cur = X_cur[payload.n_free :]    # (n_state, N_lag)
        S_prev = X_prev[payload.n_free :]  # (n_state, N_lag)

        def eval_oplp(bs: np.ndarray) -> tuple[float, np.ndarray]:
            ks_cur = bs @ S_cur
            ks_prev = bs @ S_prev
            omega = phi_c_cur - ks_cur
            omega_lag = phi_c_prev - ks_prev
            c, _, g_hat = _solve_markov_cubic(omega, omega_lag, w_lag, w_tot)
            xi = y_c_cur - ks_cur - g_hat
            q = float(np.dot(w_lag, xi * xi))
            return q, c

        th_start = payload.theta0[payload.n_free :].copy()
        if payload.flags & FLAG_EVAL_ONLY:
            bs_hat = th_start
            q_obj, markov_c = eval_oplp(bs_hat)
            n_iter = 0
        elif use_scipy:
            res = minimize(
                lambda x: eval_oplp(x)[0],
                th_start,
                method="Nelder-Mead",
                options={"xatol": payload.xtol, "fatol": payload.ftol, "maxiter": payload.max_iter},
            )
            bs_hat = res.x.copy()
            q_obj, markov_c = eval_oplp(bs_hat)
            n_iter = int(res.nit)
        else:
            bs_hat, _, n_iter = _nelder_mead_exact(
                lambda x: eval_oplp(x)[0],
                th_start,
                payload.simplex_step,
                payload.xtol,
                payload.ftol,
                payload.max_iter,
            )
            q_obj, markov_c = eval_oplp(bs_hat)

        beta_hat = np.concatenate([bf, bs_hat])
        omega_hat = phi_hat - payload.X_prod.T @ beta_hat
        return {
            "beta_hat": beta_hat,
            "q_obj": q_obj,
            "markov_c": markov_c,
            "phi_hat": phi_hat,
            "eps_hat": eps_hat,
            "omega_hat": omega_hat,
            "n_iter": n_iter,
        }

    # METHOD_ACF
    phi_cur = phi_hat[payload.lag_cur]
    phi_prev = phi_hat[payload.lag_prev]
    ZWZ = (payload.Z * w_lag[None, :]) @ payload.Z.T
    W = np.linalg.inv(ZWZ) / w_tot

    def eval_acf(th: np.ndarray) -> tuple[float, np.ndarray]:
        omega = phi_cur - th @ X_cur
        omega_lag = phi_prev - th @ X_prev
        c, _, g_hat = _solve_markov_cubic(omega, omega_lag, w_lag, w_tot)
        xi = omega - g_hat
        mom = payload.Z @ (w_lag * xi)
        q = float(mom @ W @ mom)
        return q, c

    th_start = payload.theta0.copy()
    if payload.flags & FLAG_EVAL_ONLY:
        beta_hat = th_start
        q_obj, markov_c = eval_acf(beta_hat)
        n_iter = 0
    elif use_scipy:
        res = minimize(
            lambda x: eval_acf(x)[0],
            th_start,
            method="Nelder-Mead",
            options={"xatol": payload.xtol, "fatol": payload.ftol, "maxiter": payload.max_iter},
        )
        beta_hat = res.x.copy()
        q_obj, markov_c = eval_acf(beta_hat)
        n_iter = int(res.nit)
    else:
        beta_hat, _, n_iter = _nelder_mead_exact(
            lambda x: eval_acf(x)[0],
            th_start,
            payload.simplex_step,
            payload.xtol,
            payload.ftol,
            payload.max_iter,
        )
        q_obj, markov_c = eval_acf(beta_hat)

    omega_hat = phi_hat - payload.X_prod.T @ beta_hat
    return {
        "beta_hat": beta_hat,
        "q_obj": q_obj,
        "markov_c": markov_c,
        "phi_hat": phi_hat,
        "eps_hat": eps_hat,
        "omega_hat": omega_hat,
        "n_iter": n_iter,
    }


def run_oracle(payload: PanelPayload, use_scipy: bool = False) -> dict:
    """Run full estimation + deterministic SplitMix64 firm-clustered block bootstrap."""
    t0 = time.perf_counter()
    D = payload.n_free + payload.n_state
    X_cur = np.ascontiguousarray(payload.X_prod[:, payload.lag_cur], dtype=np.float64)
    X_prev = np.ascontiguousarray(payload.X_prod[:, payload.lag_prev], dtype=np.float64)
    Y_cur = np.ascontiguousarray(payload.Y[payload.lag_cur], dtype=np.float64)
    lag_firm = payload.obs_firm[payload.lag_cur]

    w_obs_full = np.ones(payload.N, dtype=np.float64)
    w_lag_full = np.ones(payload.N_lag, dtype=np.float64)
    full = _estimate_single(payload, w_obs_full, w_lag_full, X_cur, X_prev, Y_cur, use_scipy=use_scipy)

    boot_betas = np.zeros((payload.B, D), dtype=np.float64)
    state = payload.seed & 0xFFFFFFFFFFFFFFFF
    G = payload.G
    for b in range(payload.B):
        mult = np.zeros(G, dtype=np.float64)
        for _ in range(G):
            state, r = splitmix64_next(state)
            mult[r % G] += 1.0
        w_obs = mult[payload.obs_firm]
        w_lag = mult[lag_firm]
        res_b = _estimate_single(payload, w_obs, w_lag, X_cur, X_prev, Y_cur, use_scipy=use_scipy)
        boot_betas[b] = res_b["beta_hat"]

    if payload.B >= 2:
        boot_se = np.std(boot_betas, axis=0, ddof=1)
    else:
        boot_se = np.full(D, np.nan, dtype=np.float64)

    elapsed_s = time.perf_counter() - t0
    full["boot_betas"] = boot_betas
    full["boot_se"] = boot_se
    full["elapsed_s"] = elapsed_s
    return full


def run_ols_baseline(data: dict[str, np.ndarray]) -> dict:
    """Plain OLS baseline with firm-clustered standard errors for comparison."""
    Y = data["Y"]
    X = np.column_stack([np.ones(len(Y)), data["fX1"], data["fX2"], data["sX"]])
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    resid = Y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    # Liang-Zeger firm-clustered sandwich SE
    ids = data["idvar"]
    uniq = np.unique(ids)
    G = len(uniq)
    N, K = X.shape
    meat = np.zeros((K, K), dtype=np.float64)
    for g in uniq:
        mask = ids == g
        score = X[mask].T @ resid[mask]
        meat += np.outer(score, score)
    scale = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    V = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(V))
    return {
        "beta_hat": beta[1:],
        "se_clustered": se[1:],
        "const": float(beta[0]),
        "omega_hat": Y - X[:, 1:] @ beta[1:],
    }


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parents[2]
    data = load_chilean_csv(root / "data" / "chilean.csv")
    ols = run_ols_baseline(data)
    print(f"OLS: beta={np.round(ols['beta_hat'], 6)}, cluster_se={np.round(ols['se_clustered'], 6)}")
    for est in ("OP", "LP", "ACF"):
        pl = build_chilean_payload(data, estimator=est, B=50)
        out = run_oracle(pl, use_scipy=False)
        out_sp = run_oracle(build_chilean_payload(data, estimator=est, B=0), use_scipy=True)
        diff_sp = float(np.max(np.abs(out["beta_hat"] - out_sp["beta_hat"])))
        print(
            f"{est:3s} (K1={pl.K1:2d}, B={pl.B}): beta={np.round(out['beta_hat'], 6)}, "
            f"se={np.round(out['boot_se'], 6)}, Q={out['q_obj']:.6e}, "
            f"diff_vs_scipy={diff_sp:.2e}, t={out['elapsed_s']:.3f}s"
        )
