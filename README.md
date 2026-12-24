<p align="center">
  <img src="assets/header.jpg" alt="prodfn-silicon — Olley-Pakes, Levinsohn-Petrin & ACF Production Functions in Raw ARM64 NEON" width="100%">
</p>

# `prodfn-silicon`

**Olley–Pakes (1996), Levinsohn–Petrin (2003) & Ackerberg–Caves–Frazer (2015) Structural Production Function Estimation + Firm-Clustered Block Bootstrap in Raw Apple Silicon ARM64 NEON Machine Code.**

`dist/prodfn_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**16,633 bytes**, **2,600 instructions**, **112 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_prodfn.py`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` calls**. All file I/O, anonymous virtual memory allocation, stdout decimal formatting, and process exit invoke XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/prodfn_benchmark.png" alt="Chilean ENIA TFP dispersion, factor elasticities with B=1,000 bootstrap CIs, and B=1,000 throughput on Apple M4" width="100%">
</p>

---

## Primary-Source Dataset & Citations

- **Dataset:** Chilean Manufacturing Plants Panel — *Encuesta Nacional Industrial Anual* (ENIA, 1996–2006), sectoral subsample distributed by CRAN [`prodest`](https://raw.githubusercontent.com/cran/prodest/master/data/chilean.rda).
- **Dimensions (verified directly from `data/chilean.rda`):** **2,544** firm-year observations across **497** unique plants (`1,944` consecutive `(t-1, t)` panel pairs, 1–11 years per plant, zero missing values).
- **Variables:** `Y` (log value added), `fX1` (log skilled labor), `fX2` (log unskilled labor), `sX` (log capital), `pX` (log intermediate materials), `inv` (log investment), `idvar`, `timevar`.
- **Pinned SHA-256 (`data/manifest.json`, verified read-only by Gate 1):**
  - `data/chilean.rda` (`61,756 B`): `bf8795523283d54dced6b8569edae7510fb00c89effdb1890c40fad03a55573e`
  - `data/chilean.csv` (`248,204 B`, LF): `ba3db35eed094522dbdb55332f3bd2ec0299dc903e11773f545356e7582470de`

### Methodological References
1. Olley, G. S., & Pakes, A. (1996). *The Dynamics of Productivity in the Telecommunications Equipment Industry*. Econometrica, 64(6), 1263–1297.
2. Levinsohn, J., & Petrin, A. (2003). *Estimating Production Functions Using Inputs to Control for Unobservables*. Review of Economic Studies, 70(2), 317–341.
3. Ackerberg, D. A., Caves, K., & Frazer, G. (2015). *Identification Properties of Recent Production Function Estimators*. Econometrica, 83(6), 2411–2451.
4. Rovigatti, G., & Mollisi, V. (2018). *Theory and practice of total-factor productivity estimation: The control function approach using Stata*. The Stata Journal, 18(3), 618–662.

---

## Econometric & Numerical Architecture

All three estimators execute inside the single 16.6 KB `dist/prodfn_arm64` binary via the `method` header flag (`0 = OP/LP`, `1 = ACF`):

1. **Stage 1 — Flexible 3rd-Order Polynomial OLS:**
   - **OP (proxy = `inv`) & LP (proxy = `pX`):** $Y_{it} = \beta_{f1} l_{1,it} + \beta_{f2} l_{2,it} + \Phi_3(k_{it}, p_{it}) + \varepsilon_{it}$ ($K_1 = 12$ regressors), identifying $\hat{\beta}_{\text{free}}$, predicted output $\hat{\phi}_{it}$, and measurement error $\hat{\varepsilon}_{it} = Y_{it} - \hat{\phi}_{it}$.
   - **ACF (proxy = `pX`):** $Y_{it} = \Phi_3(l_{1,it}, l_{2,it}, k_{it}, m_{it}) + \varepsilon_{it}$ ($K_1 = 35$ regressors); no input elasticity is identified in Stage 1.
   - Polynomial columns are QR-orthonormalized (mean-zero, scaled by $\sqrt{N}$) in the input payload, leaving $\operatorname{span}(X_1)$, $\hat{\phi}$, $\hat{\varepsilon}$, and $\hat{\beta}_{\text{free}}$ mathematically invariant while lowering $\kappa(X_1'X_1)$ from $1.77 \times 10^6$ (OP) and $3.50 \times 10^3$ (ACF) to $107.6$ and $1.0$, respectively.
   - For $B > 0$, per-firm sufficient statistics $(X_{1g}'X_{1g}, X_{1g}'Y_g)$ are accumulated once before the bootstrap loop; each draw forms $X_1' W X_1 = \sum_{g: w_g > 0} w_g (X_{1g}'X_{1g})$ via 4-way unrolled NEON `.2d` AXPY (`8` doubles/iter), cutting Stage-1 bootstrap FLOPs by $8.1\times$.

2. **Stage 2 — Centered Cubic Markov Projection & GMM / NLLS Optimization:**
   - Given candidate $\theta$, implied productivity $\omega_{it}(\theta)$ and lagged productivity $\omega_{i,t-1}(\theta)$ are computed alongside the weighted mean $\mu_\omega$ in **Fused Pass 1** (specialized NEON `.2d` kernels for `dim=1` OP/LP and `dim=3` ACF).
   - **Fused Pass 2** sweeps active lag pairs once using **10 simultaneous 128-bit NEON `.2d` accumulators (`v16..v25`)** to build the centered cubic Hankel system $M_0 \dots M_6$ and RHS $R_0 \dots R_3$ for $u = \omega_{i,t-1} - \mu_\omega$, solving the $4 \times 4$ projection $\hat{g}(u) = c_0 + c_1 u + c_2 u^2 + c_3 u^3$ via partial-pivoting Gaussian elimination with explicit singular-pivot guards ($|\text{piv}| > 10^{-14}$).
   - **Fused Pass 3** evaluates Horner's rule in NEON `.2d` and directly accumulates either $Q_{\text{OPLP}}(\beta_k) = \sum w_r \xi_r^2$ or ACF moments $m_j = \sum w_r Z_{rj} \xi_r$ with $Z = [l_{1,t-1}, l_{2,t-1}, k_t]$, $W = (Z' \operatorname{diag}(w) Z)^{-1} / \sum w_r$, and $Q_{\text{ACF}}(\theta) = m' W m$.
   - Optimization uses deterministic Nelder–Mead simplex ($\alpha=1, \gamma=2, \rho=0.5, \sigma=0.5$, NaN-propagating `FMAX` + ordered `b.ls`/`b.mi` convergence checks, non-convergence exit code `14`).

3. **High-Throughput Firm-Clustered Block Bootstrap (`SplitMix64`):**
   - Each replication $b \in \{0, \dots, B-1\}$ draws $G = 497$ firms with replacement using an exact 64-bit `SplitMix64` generator (`seed = 20261224`), compacts active ($w_g > 0$) lag observations once (~63% of rows), and runs the full two-stage estimator in one native process invocation.

---

## Empirical Results — Chilean ENIA Manufacturing Panel (1996–2006)

All point estimates and $B = 1{,}000$ firm-clustered bootstrap standard errors (`seed = 20261224`) from `data/benchmark_results.json`:

| Estimator | Skilled Labor (`fX1`) | Unskilled Labor (`fX2`) | Capital (`sX`) | Returns to Scale | Implied Log TFP P90–P10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OLS** (Liang–Zeger firm-clustered SE) | `0.4579` `(0.0379)` | `0.3652` `(0.0310)` | `0.3206` `(0.0290)` | `1.1437` | `1.91` |
| **OP (1996)** (`inv` proxy, $K_1=12$) | `0.3189` `(0.0393)` | `0.2577` `(0.0313)` | `0.1618` `(0.0436)` | `0.7384` | `1.34` |
| **LP (2003)** (`pX` proxy, $K_1=12$) | `0.2011` `(0.0268)` | `0.1696` `(0.0223)` | `0.1200` `(0.0352)` | `0.4908` | `2.20` |
| **ACF (2015)** (`pX` proxy, $K_1=35$, LP-init) | `0.1527` `(0.0895)` | `0.1448` `(0.0586)` | `0.1444` `(0.0636)` | `0.4419` | `2.22` |

Control-function estimators systematically correct the classic upward simultaneity bias in OLS input elasticities (`RTS = 1.14` vs `0.44–0.74`).

---

## Benchmarks — `B = 1,000` Firm-Clustered Bootstrap on Apple M4

Strictly **equal-rep interleaved** benchmark (`reps = 3` rounds of `[ARM64, NEON-C, Scalar-C, Python]` after warmup; compute-only timers with file `mmap`, validation, and workspace allocation **outside** the timer; C baselines compiled with `Apple clang 21.0.0 -O3 -mcpu=native -Wall -Wextra -Werror` using the exact same algorithm):

| Estimator ($B=1{,}000$) | Raw ARM64 NEON (`16.6 KB`, `0 libc`) | NEON-Intrinsics C (`<arm_neon.h>`) | Scalar C (`-O3 -mcpu=native`) | Python NumPy/SciPy Oracle | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OP** ($K_1=12$, `inv`) | **`149.24 ms`** (`6,701 /s`) | `152.02 ms` (`6,578 /s`) | `221.17 ms` (`4,522 /s`) | `2,773.1 ms` (`361 /s`) | `1.02×` (tie) | `1.48×` | **`18.6×`** |
| **LP** ($K_1=12$, `pX`) | **`151.87 ms`** (`6,584 /s`) | `154.89 ms` (`6,456 /s`) | `224.58 ms` (`4,453 /s`) | `2,840.9 ms` (`352 /s`) | `1.02×` (tie) | `1.48×` | **`18.7×`** |
| **ACF** ($K_1=35$, GMM) | **`554.83 ms`** (`1,802 /s`) | `651.62 ms` (`1,535 /s`) | `846.35 ms` (`1,182 /s`) | `9,123.8 ms` (`110 /s`) | **`1.17×`** | **`1.53×`** | **`16.4×`** |

---

## Parity Verification (Dynamic Classification)

*Oracle note:* StataNow 19.5 SE is present on the host machine, but the community `prodest` package is not installed (`which prodest` returns `r(111)`). All parity checks below are computed dynamically against our independent Python NumPy/SciPy oracle matching `cran/prodest` equations, as well as the matched NEON-C and Scalar-C baselines. All computations use pure IEEE-754 FP64 arithmetic and hardware `FSQRT` (no custom transcendental polynomial approximations are required).

| Estimator | Fixed-$\theta$ Stage 1 $\max|\Delta\hat{\phi}|$ (vs Py) | Fixed-$\theta$ Stage 2 Rel $|\Delta Q|$ (vs Py) | Fixed-$\theta$ Class | Point Est $\max|\Delta\hat{\beta}|$ (vs NEON-C / vs Py) | $B=500$ SE $\max|\Delta\text{SE}|$ (vs NEON-C / vs Py) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OP** | `6.54e-13` | `1.46e-14` | **A** (`<1e-12`) | `1.11e-16` (**A**) / `7.15e-08` | `5.04e-10` / `1.63e-10` |
| **LP** | `8.21e-13` | `1.54e-14` | **A** (`<1e-12`) | `2.78e-17` (**A**) / `1.47e-08` | `3.68e-11` / `2.34e-09` |
| **ACF** | `6.75e-14` | `4.90e-17` | **A** (`<1e-12`) | `0.00e+00` (**A**) / `1.37e-08` | `1.53e-08` / `4.23e-08` |

*Why fixed-$\theta$ and NEON-C point estimates reach `0.00`–`10^-16` while derivative-free Nelder–Mead vs Python/SciPy sits at `1.4e-8`–`7.2e-8`:* On a flat quadratic valley ($Q_{\text{ACF}} \approx 4.5 \times 10^{-5}$, curvature $\sim 10^{-3}$; $Q_{\text{OP}} \approx 994$), single-rounding hardware FMA (`fmla.2d`/`fmadd`) vs unfused BLAS multiply-add perturbs $Q(\theta)$ by $\sim 10^{-16}$–$10^{-14}$, shifting derivative-free simplex stopping vertices by $O(\sqrt{\varepsilon_{\text{mach}} Q / Q''}) \approx 10^{-8}$ even when $Q$ agrees to $>12$ significant digits.

---

## Verified Raw ARM64+NEON Machine Code (`otool -tvj dist/prodfn_arm64`)

Selected live disassembly from `dist/prodfn_arm64` (`16,633 B` total, `10,400 B` `__text`, `164 B` `__const`, `112` NEON `.2d` instructions):

| Address | Machine Word | Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001010` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| `0x100001860` | `d53be049` | `mrs x9, CNTVCT_EL0` | Hardware virtual timer start (24 MHz) |
| `0x10000262c` | `3cc10541` | `ldr q1, [x10], #0x10` | Stream 2× FP64 $\omega_{i,t-1}$ (post-inc) |
| `0x100002634` | `4efad421` | `fsub.2d v1, v1, v26` | Center $u = \omega_{i,t-1} - \mu_\omega$ |
| `0x10000263c` | `4e61cc10` | `fmla.2d v16, v0, v1` | Accumulate Hankel moment $M_1 = \sum w u$ |
| `0x10000264c` | `4e63cc11` | `fmla.2d v17, v0, v3` | Accumulate Hankel moment $M_2 = \sum w u^2$ |
| `0x100002658` | `4e64cc12` | `fmla.2d v18, v0, v4` | Accumulate Hankel moment $M_3 = \sum w u^3$ |
| `0x100002664` | `4e65cc13` | `fmla.2d v19, v0, v5` | Accumulate Hankel moment $M_4 = \sum w u^4$ |
| `0x10000266c` | `4e66cc14` | `fmla.2d v20, v0, v6` | Accumulate Hankel moment $M_5 = \sum w u^5$ |
| `0x100002674` | `4e67cc15` | `fmla.2d v21, v0, v7` | Accumulate Hankel moment $M_6 = \sum w u^6$ |
| `0x1000027fc` | `4efccce3` | `fmls.2d v3, v7, v28` | Fused OP/LP target $y_{\text{clean}} - \beta_k k$ |
| `0x100002d28` | `1e634800` | `fmax d0, d0, d3` | NaN-propagating `FMAX` convergence span (0 `fmaxnm`) |

### Mach-O & Timer Technical Notes
- **`LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`:** Present in Mach-O load commands solely to satisfy macOS `dyld`'s main-executable loader contract; **`nm -u dist/prodfn_arm64` is completely empty** (`no symbols`), confirming zero calls to `libc` or `libm`.
- **`CNTVCT_EL0` / `CNTFRQ_EL0` Resolution:** Because `dist/prodfn_arm64` declares `LC_BUILD_VERSION` macOS 14.0, XNU exposes the native **24 MHz** Apple Silicon counter (`CNTFRQ_EL0 = 24,000,000`, `41.67 ns` tick resolution). Native binaries built by Apple clang 21 targeting macOS 26 receive XNU's scaled 1 GHz `CNTFRQ_EL0`; all binaries divide `(t_end - t_start)` by their own live `CNTFRQ_EL0` register read.
- **Safety Invariants:** Full input file size overflow checks (`umulh` + `adds` carry), `mmap` carry-flag (`b.cc`) guards, index bounds & same-firm lag checks, full finite-input validation, singular-pivot guards ($|\text{piv}| > 10^{-14}$), NaN-propagating `fmax` + ordered `b.ls`/`b.mi`, non-convergence exit (`14`), explicit `nan`/`inf`/`-inf`/`overflow` decimal printer guards, zero Darwin `x18` uses, and zero illegal reg-31 (`sp`/`xzr`) encodings.

---

## Scope, Limitations & Where We Lose

- **Where NEON-C matches raw ARM64:** On `dim=1` OP and LP (`K1 = 12`), explicit `<arm_neon.h>` C compiled with `clang -O3 -mcpu=native` effectively ties raw ARM64 (`152.0 ms` vs `149.2 ms`, `1.02×` — within 2%). Raw ARM64 pulls ahead primarily on `ACF` (`1.17×`, `554.8 ms` vs `651.6 ms`) where keeping all 10+ FP64 vector accumulators and 6 streaming pointers simultaneously live avoids compiler spills.
- **ACF finite-sample multimodality:** As documented in Ackerberg, Caves & Frazer (2015) and Rovigatti & Mollisi (2018), the just-identified ACF GMM objective $Q_{\text{ACF}}(\theta)$ on the Chilean ENIA subsample has multiple local minima (an economically plausible interior minimum near `[0.153, 0.145, 0.144]` initialized from the LP neighborhood, and a high-RTS zero-root near `[0.706, 0.749, 0.200]` with $\text{RTS} = 1.66$ reached from `[0.5, 0.5, 0.5]`). Results depend on starting values `theta0`; this kernel exposes `theta0` explicitly in the binary header rather than hiding heuristics.
- **Estimator scope:** Implements value-added Cobb–Douglas OP (1996), LP (2003), and ACF (2015) with cubic Stage-1 and Stage-2 Markov polynomials. OP survival/attrition probit correction, translog specifications, Wooldridge (2009) one-step GMM, and Gandhi–Navarro–Rivers (2020) gross-output identification are outside scope.
- **Platform & bounds:** `dist/prodfn_arm64` targets macOS Apple Silicon (ARM64) exclusively and enforces hard input bounds ($4 \le N \le 10^6$, $2 \le G \le N$, $1 + D \le K_1 \le 64$, $D \le 6$, $B \le 10^5$).

---

## Reproducing Locally

All verification runs strictly locally via 6-gate CI (`scripts/verify.sh`, zero GitHub Actions workflows):

```bash
# Run all 6 verification gates (manifest SHA-256, rebuild ARM64, compile C, pytest, artifacts, cost-guard)
bash scripts/verify.sh

# Re-run full interleaved B=1,000 benchmarks & regenerate figure
python3 scripts/run_benchmarks.py
python3 scripts/plot_benchmarks.py
```

## License

MIT License — see [LICENSE](LICENSE).
