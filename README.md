<p align="center">
  <img src="assets/header.jpg" alt="prodfn-silicon — Olley-Pakes, Levinsohn-Petrin & ACF Production Functions in Raw ARM64 NEON" width="100%">
</p>

# `prodfn-silicon`

**Olley–Pakes (1996), Levinsohn–Petrin (2003) & Ackerberg–Caves–Frazer (2015) Structural Production Function Estimation + Firm-Clustered Block Bootstrap in Raw Apple Silicon ARM64 NEON Machine Code.**

`dist/prodfn_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**16,633 bytes**, **2,664 instructions**, **112 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_prodfn.py`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` calls**. All file I/O, anonymous virtual memory allocation, stdout decimal formatting, and process exit invoke XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/prodfn_benchmark.png" alt="Chilean ENIA TFP dispersion, factor elasticities with 95% CIs, and B=1,000 throughput on Apple M5" width="100%">
</p>

---

## Primary-Source Dataset & Citations

- **Dataset:** Chilean Manufacturing Plants Panel — *Encuesta Nacional Industrial Anual* (ENIA, 1996–2006), sectoral subsample distributed by CRAN [`prodest`](https://raw.githubusercontent.com/cran/prodest/master/data/chilean.rda).
- **Dimensions (verified directly from `data/chilean.rda`):** **2,544** firm-year observations across **497** unique plants (**1,944** consecutive `(t-1, t)` panel pairs, 1–11 years per plant, zero missing values).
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
   - **OP (proxy = `inv`) & LP (proxy = `pX`):** $Y_{it} = \beta_{f1} l_{1,it} + \beta_{f2} l_{2,it} + \Phi_3(k_{it}, p_{it}) + \varepsilon_{it}$ ($K_1 = 12$ regressors), estimating $\hat{\beta}_{\text{free}}$, predicted output $\hat{\phi}_{it}$, and Stage-1 residual $\hat{\varepsilon}_{it} = Y_{it} - \hat{\phi}_{it}$.
   - **ACF (proxy = `pX`):** $Y_{it} = \Phi_3(l_{1,it}, l_{2,it}, k_{it}, m_{it}) + \varepsilon_{it}$ ($K_1 = 35$ regressors); no input elasticity is identified in Stage 1.
   - Polynomial columns are QR-orthonormalized (mean-zero, scaled by $\sqrt{N}$) in the input payload, leaving $\operatorname{span}(X_1)$, $\hat{\phi}$, $\hat{\varepsilon}$, and $\hat{\beta}_{\text{free}}$ mathematically invariant while lowering $\kappa(X_1'X_1)$ from $1.77 \times 10^6$ (OP) and $3.50 \times 10^3$ (ACF) to $107.6$ and $1.0$, respectively.
   - For $B > 0$, per-firm sufficient statistics $(X_{1g}'X_{1g}, X_{1g}'Y_g)$ are accumulated once before the bootstrap loop; each draw forms $X_1' W X_1 = \sum_{g: w_g > 0} w_g (X_{1g}'X_{1g})$ via 4-way unrolled NEON `.2d` AXPY (`8` doubles/iter), cutting Stage-1 bootstrap FLOPs by $8.1\times$.

2. **Stage 2 — Centered Cubic First-Order Markov Projection & GMM / NLLS Optimization:**
   - Given candidate $\theta$, implied productivity $\hat{\omega}_{it}(\theta)$ and lagged productivity $\hat{\omega}_{i,t-1}(\theta)$ are computed alongside the weighted mean $\mu_\omega$ in **Fused Pass 1** (specialized NEON `.2d` kernels for `dim=1` OP/LP and `dim=3` ACF).
   - **Fused Pass 2** sweeps active lag pairs once using **10 simultaneous 128-bit NEON `.2d` accumulators (`v16..v25`)** to build the centered cubic Hankel system $M_0 \dots M_6$ and RHS $R_0 \dots R_3$ for $u = \hat{\omega}_{i,t-1} - \mu_\omega$, fitting the degree-3 polynomial approximation $\hat{g}(u) = c_0 + c_1 u + c_2 u^2 + c_3 u^3$ to the first-order Markov process $E[\omega_{it} \mid \omega_{i,t-1}]$ via partial-pivoting Gaussian elimination with full `NaN`/`±Inf` rejection and scale-aware pivot guards ($|\text{piv}| > 10^{-14} \max|A|$).
   - **Fused Pass 3** evaluates Horner's rule in NEON `.2d` and directly accumulates either the OP/LP composite-residual NLLS objective $Q_{\text{OPLP}}(\beta_k) = \sum w_r (\hat{\xi}_r + \hat{\varepsilon}_r)^2$ (where $\hat{\xi}_r + \hat{\varepsilon}_r = (Y_r - \hat{\beta}_{\text{free}}' l_r - \beta_k k_r) - \hat{g}(u_r)$ retains Stage-1 transitory error $\varepsilon_{it}$) or the ACF GMM moments $m_j = \sum w_r Z_{rj} \hat{\xi}_r$ with $\hat{\xi}_r = \hat{\omega}_r(\theta) - \hat{g}(u_r)$, $Z = [l_{1,t-1}, l_{2,t-1}, k_t]$, $W = (Z' \operatorname{diag}(w) Z)^{-1} / \sum w_r$, and $Q_{\text{ACF}}(\theta) = m' W m$.
   - Optimization uses deterministic Nelder–Mead simplex ($\alpha=1, \gamma=2, \rho=0.5, \sigma=0.5$, NaN-propagating `FMAX` + ordered `b.ls`/`b.mi` convergence checks, non-convergence exit code `14`).

3. **High-Throughput Firm-Clustered Block Bootstrap (`SplitMix64`):**
   - Each replication $b \in \{0, \dots, B-1\}$ draws $G = 497$ firms with replacement using an exact 64-bit `SplitMix64` generator (`seed = 20261224`), compacts active ($w_g > 0$) lag observations once (~63% of rows), and runs the full two-stage estimator in one native process invocation. When $B \le 1$, bootstrap SEs are undefined and emitted as `NaN` across all implementations.

---

## Empirical Results — Chilean ENIA Manufacturing Panel (1996–2006)

All point estimates and uncertainty measures from `data/benchmark_results.json` (`B = 1,000`, `SplitMix64 seed = 20261224` for OP/LP/ACF; Liang–Zeger analytic firm-clustered SEs for OLS):

| Estimator | Skilled Labor (`fX1`) | Unskilled Labor (`fX2`) | Capital (`sX`) | Returns to Scale | Implied Log TFP P90–P10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OLS** (analytic Liang–Zeger clustered SE) | `0.4579` `(0.0379)` | `0.3652` `(0.0310)` | `0.3206` `(0.0290)` | `1.1437` | `1.91` *(incl. $\hat{\varepsilon}$)* |
| **OP (1996)** (`inv` proxy, $K_1=12$, boot SE) | `0.3189` `(0.0393)` | `0.2577` `(0.0313)` | `0.1618` `(0.0436)` | `0.7384` | `1.34` *($\hat{\varepsilon}$ purged)* |
| **LP (2003)** (`pX` proxy, $K_1=12$, boot SE) | `0.2011` `(0.0268)` | `0.1696` `(0.0223)` | `0.1200` `(0.0352)` | `0.4908` | `2.20` *($\hat{\varepsilon}$ purged)* |
| **ACF (2015)**\* (`pX` proxy, $K_1=35$, LP-init, basin-cond. SE) | `0.1527` `(0.0895)` | `0.1448` `(0.0586)` | `0.1444` `(0.0636)` | `0.4419` | `2.22` *($\hat{\varepsilon}$ purged)* |

**Key empirical caveats:**
- **Elasticity attenuation vs. identification:** The control-function estimators yield lower elasticities than OLS (`RTS = 0.44–0.74` vs. `1.14`), consistent with attenuation of upward simultaneity bias, though returns to scale this low could equally reflect weak identification, measurement error in capital/inputs, or sample selection.
- **ACF skilled-labor uncertainty:** Under the LP-initialized ACF basin, the 95% confidence interval for skilled labor (`fX1`) **includes zero** under both normal (`[-0.023, 0.328]`) and percentile (`[-0.009, 0.223]`) bootstrap intervals.
- **TFP dispersion is not strictly like-for-like:** OLS implied log TFP is $Y - X\hat{\beta}$ (which retains transitory shocks and measurement error $\hat{\varepsilon}$), whereas OP, LP, and ACF compute $\hat{\phi} - X\hat{\beta}$ (purging Stage-1 residual $\hat{\varepsilon}$).

### Multi-Start ACF Basin Sensitivity (`B = 1,000` Basin-Conditional SEs)

Because the just-identified 3-moment cubic ACF GMM objective $Q_{\text{ACF}}(\theta)$ on this Chilean ENIA subsample is non-convex, the solution depends on starting values $\theta_0$. The headline row above (`[0.20, 0.17, 0.12]`) converges to a **non-zero local minimum** ($Q = 4.513 \times 10^{-5}$, leaving mean sample moments $(0.0124, 0.0117, 0.0801)$), whereas higher starting values reach an attainable **zero-moment root** ($Q \approx 10^{-23}$) with implausibly high returns to scale ($\text{RTS} = 1.66$) and very wide dispersion across bootstrap draws. Because every bootstrap draw reuses $\theta_0$, all ACF bootstrap SEs are **basin-conditional**, and neither basin warrants unconditional structural interpretation without a defensible economic restriction:

| Starting Vector $\theta_0$ | $\hat{\beta}_{f1}, \hat{\beta}_{f2}, \hat{\beta}_k$ | RTS | GMM Objective $Q_{\text{ACF}}$ | Mean Moments $(\bar{m}_1, \bar{m}_2, \bar{m}_3)$ | Basin-Conditional $B=1{,}000$ SEs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LP neighborhood** `[0.20, 0.17, 0.12]` *(headline)* | `0.1527, 0.1448, 0.1444` | `0.442` | `4.513e-05` | `(0.0124, 0.0117, 0.0801)` | `0.0895, 0.0586, 0.0636` |
| **OP neighborhood** `[0.32, 0.26, 0.16]` | `0.1527, 0.1448, 0.1444` | `0.442` | `4.513e-05` | `(0.0124, 0.0117, 0.0801)` | `0.1331, 0.0986, 0.0854` |
| **Equal weights** `[0.33, 0.33, 0.33]` | `2.2759, -1.7864, 0.3756` | `0.865` | `2.541e-07` | `(-0.0002, 0.0008, 0.0018)` | `1.4972, 1.6517, 0.2965` |
| **OLS neighborhood** `[0.46, 0.37, 0.32]` | `0.7061, 0.7494, 0.2003` | `1.656` | `6.945e-24` | `(-1.4e-12, 2.8e-12, 1.1e-11)` | `1.0800, 1.2826, 0.1146` |
| **High start** `[0.50, 0.50, 0.50]` | `0.7061, 0.7494, 0.2003` | `1.656` | `9.301e-24` | `(-5.8e-13, -6.0e-12, -1.5e-11)` | `0.9674, 1.1770, 0.1090` |

---

## Benchmarks — `B = 1,000` Firm-Clustered Bootstrap on Apple M5

Strictly **equal-rep, randomized-order interleaved** benchmark (`reps = 5` rounds with seeded per-round random permutations of `[ARM64, NEON-C, Scalar-C, Python]` after warming up all 4 engines; compute-only timers with file `mmap`, validation, and workspace allocation **outside** the timer; C baselines compiled with `Apple clang 21.0.0 -O3 -mcpu=native -Wall -Wextra -Werror` using the exact same per-firm Gram and active-row compaction algorithm; timed Python uses our readable uncompacted pure-Python/NumPy Nelder–Mead reference `use_scipy=False`):

| Estimator ($B=1{,}000$) | Raw ARM64 NEON (`16.6 KB`, `0 libc`) median `[min–max]` | NEON-Intrinsics C (`<arm_neon.h>`) median `[min–max]` | Scalar C (`-O3 -mcpu=native`) median `[min–max]` | Python NumPy Ref (uncompacted) median `[min–max]` | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OP** ($K_1=12$, `inv`) | **`136.16 ms`** `[136.0–137.8]` (`7,344 /s`) | `139.36 ms` `[138.5–146.9]` (`7,176 /s`) | `203.18 ms` `[201.5–204.9]` (`4,922 /s`) | `2,728.4 ms` `[2,471–2,792]` (`367 /s`) | `1.02×` (tie) | `1.49×` | **`20.0×`** |
| **LP** ($K_1=12$, `pX`) | **`138.58 ms`** `[138.4–142.8]` (`7,216 /s`) | `141.48 ms` `[140.5–142.6]` (`7,068 /s`) | `205.95 ms` `[205.2–207.7]` (`4,856 /s`) | `2,760.4 ms` `[2,704–2,828]` (`362 /s`) | `1.02×` (tie) | `1.49×` | **`19.9×`** |
| **ACF** ($K_1=35$, GMM) | **`487.38 ms`** `[481.2–514.7]` (`2,052 /s`) | `598.41 ms` `[590.6–627.1]` (`1,671 /s`) | `768.17 ms` `[766.3–797.2]` (`1,302 /s`) | `8,755.1 ms` `[8,394–8,851]` (`114 /s`) | **`1.23×`** | **`1.58×`** | **`18.0×`** |

---

## Parity Verification (Dynamic Classification)

*Reference note:* Stata `prodest` is not installed on this benchmark host. All parity checks below are computed dynamically against our **separate Python/NumPy/SciPy reimplementation** (`baselines/python/prodfn_oracle.py`, matching `cran/prodest` equations and sharing the same QR-orthonormalized design matrix and Hankel/Nelder–Mead specification), as well as the matched NEON-C and Scalar-C baselines. Parity classes are strictly dynamic: **A** (`< 1e-12`), **B** (`< 1e-8`), **C** (`< 1e-6`). Relative objective error is true relative $|\Delta Q| / |Q|$ (not capped by $\max(1, |Q|)$).

| Estimator | Fixed-$\theta$ Stage 1 $\max|\Delta\hat{\phi}|$ (vs Py) | Fixed-$\theta$ Stage 2 Abs $|\Delta Q|$ / True Rel $|\Delta Q|/|Q|$ (vs Py) | Fixed-$\theta$ Class | Point Est $\max|\Delta\hat{\beta}|$ (vs NEON-C / vs Py / vs Scalar-C) | Min $Q$ True Rel $|\Delta Q|/|Q|$ (vs Py) | $B=500$ SE $\max|\Delta\text{SE}|$ (vs NEON-C / vs Py) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OP** | `6.59e-13` | `1.38e-11` / `1.38e-14` | **A** | `5.55e-17` (**A**) / `7.75e-08` (**C**) / `5.96e-08` (**C**) | `6.63e-15` | `8.57e-10` (**B**) / `1.28e-09` (**B**) |
| **LP** | `8.24e-13` | `1.16e-11` / `1.55e-14` | **A** | `8.33e-17` (**A**) / `8.94e-09` (**B**) / `3.13e-08` (**C**) | `8.26e-15` | `2.42e-10` (**B**) / `1.20e-09` (**B**) |
| **ACF** | `6.75e-14` | `7.07e-18` / `7.89e-14` | **A** | `0.00e+00` (**A**) / `1.21e-07` (**C**) / `2.08e-07` (**C**) | `5.33e-12` | `4.20e-08` (**C**) / `2.04e-08` (**C**) |

*Why ARM64 vs NEON-C hits `0.00`–`8.3e-17` (**A**) while derivative-free Nelder–Mead vs Python/BLAS and Scalar-C sits at `8.9e-9`–`2.1e-7` (**B**/**C**):* At the ACF interior local minimum ($Q_{\text{ACF}} \approx 4.51 \times 10^{-5}$), the smallest Hessian eigenvalue is $\lambda_{\min} \approx 1.15 \times 10^{-3}$. Different FP64 summation orders (2-wide NEON FMA vs. BLAS vs. sequential scalar) perturb $Q(\theta)$ by $\delta Q \sim 5 \times 10^{-17}$–$3 \times 10^{-16}$, which mathematically bounds derivative-free minimizer agreement at $O(\sqrt{2\,\delta Q / \lambda_{\min}}) \approx 3 \times 10^{-7}$ even while the minimized objective value agrees to $>11$ significant digits (`5.33e-12` relative).

---

## Verified Raw ARM64+NEON Machine Code (`otool -tvj dist/prodfn_arm64`)

Selected live disassembly from `dist/prodfn_arm64` (`16,633 B` total, `10,656 B` `__text`, `164 B` `__const`, `112` NEON `.2d` instructions):

| Address | Machine Word | Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001010` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| `0x100001878` | `d53be049` | `mrs x9, CNTVCT_EL0` | Hardware virtual timer start (24 MHz) |
| `0x100002710` | `3cc10541` | `ldr q1, [x10], #0x10` | Stream 2× FP64 $\hat{\omega}_{i,t-1}$ (post-inc) |
| `0x100002718` | `4efad421` | `fsub.2d v1, v1, v26` | Center $u = \hat{\omega}_{i,t-1} - \mu_\omega$ |
| `0x100002720` | `4e61cc10` | `fmla.2d v16, v0, v1` | Accumulate Hankel moment $M_1 = \sum w u$ |
| `0x100002730` | `4e63cc11` | `fmla.2d v17, v0, v3` | Accumulate Hankel moment $M_2 = \sum w u^2$ |
| `0x10000273c` | `4e64cc12` | `fmla.2d v18, v0, v4` | Accumulate Hankel moment $M_3 = \sum w u^3$ |
| `0x100002748` | `4e65cc13` | `fmla.2d v19, v0, v5` | Accumulate Hankel moment $M_4 = \sum w u^4$ |
| `0x100002750` | `4e66cc14` | `fmla.2d v20, v0, v6` | Accumulate Hankel moment $M_5 = \sum w u^5$ |
| `0x100002758` | `4e67cc15` | `fmla.2d v21, v0, v7` | Accumulate Hankel moment $M_6 = \sum w u^6$ |
| `0x1000028e0` | `4efccce3` | `fmls.2d v3, v7, v28` | Fused OP/LP target $y_{\text{clean}} - \beta_k k$ |
| `0x100002e0c` | `1e634800` | `fmax d0, d0, d3` | NaN-propagating `FMAX` convergence span (0 `fmaxnm`) |

### Mach-O, Timer & Safety Notes
- **`LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`:** Present in Mach-O load commands solely to satisfy macOS `dyld`'s main-executable loader contract; **`nm -u dist/prodfn_arm64` exits `0` with no symbols**, confirming zero calls to `libc` or `libm`.
- **Live `CNTVCT_EL0` / `CNTFRQ_EL0` Resolution:** Because `dist/prodfn_arm64` declares `LC_BUILD_VERSION` macOS 14.0, XNU exposes the native **24 MHz** counter (`CNTFRQ_EL0 = 24,000,000`, `41.67 ns` resolution). Both C binaries compiled by Apple clang 21 targeting the current macOS SDK read XNU's scaled **1 GHz** counter (`CNTFRQ_EL0 = 1,000,000,000`, `1.0 ns` resolution). Every binary divides `(t_end - t_start)` by its own live `CNTFRQ_EL0` register read.
- **Safety Invariants:** Full input file size overflow checks (`umulh` + `adds` carry), unknown header flag rejection (`flags & ~1 != 0`, rc `10`), `mmap` carry-flag (`b.cc`) guards, index bounds & same-firm lag checks (rc `11`), full finite-input validation (rc `12`), full `NaN`/`±Inf` rejection in `solve_gepp` (`A`, `b`, pivots, factors) with scale-aware pivot threshold ($|\text{piv}| > 10^{-14}\max|A|$) plus Stage-1 fitted $\hat{\phi}$ finiteness verification (rc `13`, verified against `1e155` and `1e150` column-scaling attacks across all 3 native binaries), NaN-propagating `fmax` + ordered `b.ls`/`b.mi`, non-convergence exit (rc `14`), `NaN` emission for undefined $B \le 1$ bootstrap SEs, explicit `nan`/`inf`/`-inf`/`overflow` decimal printer guards, distinct `SP`/`XZR` register-31 sentinels in `silicon/arm64.py`, zero Darwin `x18` uses, and zero illegal reg-31 encodings.

---

## Structural Identification Assumptions, Scope & Limitations

### Structural Identification Assumptions
Interpreting the OP, LP, and ACF coefficients structurally requires standard control-function assumptions that are **not testable from the estimation code alone**:
1. **Scalar unobservable & strict proxy monotonicity (invertibility):** Unobserved productivity $\omega_{it}$ is scalar, and the proxy demand function ($i_{it} = i_t(\omega_{it}, k_{it})$ for OP; $m_{it} = m_t(\omega_{it}, k_{it})$ for LP/ACF) is strictly increasing in $\omega_{it}$ so it can be inverted nonparametrically.
2. **Positive investment (OP):** Strict monotonicity of investment holds only for plants with strictly positive investment ($I_{it} > 0$, i.e. finite log investment `inv`).
3. **Timing & predeterminedness:** Capital $k_{it}$ is chosen at $t-1$ and is predetermined (orthogonal to the period-$t$ productivity innovation $\xi_{it}$). OP and LP treat labor ($l_{1,it}, l_{2,it}$) as perfectly flexible inputs chosen after $\omega_{it}$ is observed; ACF relaxes this by allowing labor to have adjustment costs or dynamic timing and uses lagged labor $(l_{1,i,t-1}, l_{2,i,t-1})$ together with $k_{it}$ as Stage-2 instruments ($E[\xi_{it} \mid l_{1,i,t-1}, l_{2,i,t-1}, k_{it}] = 0$).
4. **First-order Markov productivity & innovation orthogonality:** $\omega_{it} = E[\omega_{it} \mid \omega_{i,t-1}] + \xi_{it}$ with $E[\xi_{it} \mid \mathcal{I}_{i,t-1}] = 0$, approximated here by a centered degree-3 polynomial in $\omega_{i,t-1}$.
5. **ACF (2015) functional-dependence critique:** As Ackerberg, Caves & Frazer (2015) show, if flexible labor is chosen simultaneously with the proxy (e.g., materials in LP) as a function of the same state $(\omega_{it}, k_{it})$, labor is collinear with the Stage-1 control function $\Phi(k_{it}, m_{it})$, rendering OP/LP Stage-1 labor elasticities non-parametrically unidentified without independent labor-variation shocks conditional on controls.
6. **Selection / attrition bias direction:** Estimation conditions on consecutive surviving plant-year pairs `(t-1, t)` (`1,944` of `2,544` rows) without an OP survival probit. Because plants with larger capital stocks can survive worse productivity shocks than smaller plants, omitting the survival correction induces negative correlation between $k_{it}$ and $\xi_{it}$ among surviving plants and typically **biases the estimated capital elasticity $\hat{\beta}_k$ downward**.

### Scope & Where We Lose
- **Where NEON-C matches raw ARM64:** On `dim=1` OP and LP ($K_1 = 12$), explicit `<arm_neon.h>` C compiled with `clang -O3 -mcpu=native` effectively ties raw ARM64 (`139.36 ms` vs `136.16 ms`, `1.02×` — within ~2%). On `ACF` ($K_1 = 35$, `dim=3`), raw ARM64 finishes `1.23×` faster than NEON-C (`487.38 ms` vs `598.41 ms`) and `1.58×` faster than Scalar-C (`768.17 ms`).
- **ACF multimodality:** As quantified in the multi-start table above, the cubic ACF GMM objective on this subsample has multiple local minima (`Q = 4.51e-5` interior minimum vs. `Q ~ 1e-23` high-RTS root); this kernel exposes `theta0` explicitly in the binary header rather than hiding optimizer heuristics.
- **Estimator scope:** Implements value-added Cobb–Douglas OP (1996), LP (2003), and ACF (2015) with cubic Stage-1 and Stage-2 Markov polynomials. OP survival probit correction, translog specifications, Wooldridge (2009) one-step GMM, and Gandhi–Navarro–Rivers (2020) gross-output identification are outside scope.
- **Platform & bounds:** `dist/prodfn_arm64` targets macOS Apple Silicon (ARM64) exclusively and enforces hard input bounds ($4 \le N \le 10^6$, $2 \le G \le N$, $1 + D \le K_1 \le 64$, $D \le 6$, $B \le 10^5$, `flags <= 1`).

---

## Reproducing Locally

All verification runs strictly locally via 6-gate CI (`scripts/verify.sh`, zero GitHub Actions workflows):

```bash
# Run all 6 verification gates (manifest SHA-256, rebuild ARM64, compile C, pytest, artifacts+README sync, local-CI guard)
bash scripts/verify.sh

# Re-run randomized interleaved B=1,000 benchmarks + multi-start ACF & regenerate figure
python3 scripts/run_benchmarks.py
python3 scripts/plot_benchmarks.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (prodfn-silicon):** **Yes for peak single-core kernel speed (`1.23×` faster than matched NEON-C / LLVM) — with standard maintenance caveats.** Raw ARM64+NEON genuinely beats matched NEON-C by 1.23× on ACF GMM (487 vs 598 ms; ties 1.02× on OP/LP) by keeping the 35-term polynomial + Nelder-Mead state register-resident. For cross-platform (`x86_64`/Linux), multi-threaded, or team-maintained deployments, zero-dependency Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) remains the pragmatic default, reserving pure raw ARM64 assembly for this exact inner microkernel.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`ACF GMM Production Function (B=1,000; OP/LP: 1.02×)`) | **`487.38 ms`** (`1.00×`) | `598.41 ms` (**`1.23×`**) | `768.17 ms` (`1.58×`) | 8,755.1 ms (`18.0×` vs Python NumPy (20× OP/LP)) |
| **Binary Footprint & Imports** | **`16,633 B`**, `223` NEON/Q ops, **`0` libc/libm imports** | `51,184 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT License — see [LICENSE](LICENSE).
