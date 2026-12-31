# portrisk-rs

A dependency-free Rust library and command-line tool for portfolio attribution, factor risk, scenario replay and tracking-error budgeting. Inputs are decimal returns and beginning-of-period weights. Keep factor covariance, specific variances and risk limits on the same horizon.

## From returns to risk

The library accepts point-in-time design matrices. Fit each date with its own exposures and weights, then forecast with today's exposures. Keep asset and factor columns aligned throughout.

```rust
use portrisk::{estimation::*, risk::Model, Result};

fn forecast(history: &[Fit], today: Matrix, groups: &[usize],
            lags: usize, prior_df: f64) -> Result<Model> {
    let f: Matrix = history.iter().map(|fit| fit.factors.clone()).collect();
    let e: Matrix = history.iter().map(|fit| fit.residuals.clone()).collect();
    let cov = newey_west(&f, lags)?;
    let specific = specific_variances(&e, groups, prior_df)?;
    Model::new(today, cov, specific)
}

fn tracking_error(model: &Model, w: &[f64], benchmark: &[f64]) -> Result<f64> {
    Ok(model.active(w, benchmark)?.volatility)
}
```

- [Estimation](src/estimation.rs) builds an intercept, country and industry indicators, and supplied style columns. `wls` minimizes Σ wᵢ(rᵢ − Xᵢf)² subject to Cf = 0, using pivoted Householder QR in the constraint null space. The two default constraints impose cap-weighted neutrality within each indicator block.
- Newey-West uses demeaned cross-products divided by T and Bartlett weights 1 − k/(L+1). Group shrinkage returns ((T−1)s² + ν × group mean variance)/(T−1+ν), an empirical Bayes inverse-gamma posterior mean.
- Optional `eigen_adjust` uses seeded Gaussian Wishart draws and Jacobi eigendecomposition. For each ranked mode, it estimates the mean ratio of population to sample variance along the simulated eigenvector. It interpolates the volatility multiplier from one to the square root of that ratio. Null modes remain zero. Supply an effective observation count greater than rank + 2.
- [Risk](src/risk.rs) computes V = XFXᵀ + diag(d) implicitly. For holdings h or active weights w − b, σ² = (Xᵀh)ᵀF(Xᵀh) + Σ dᵢhᵢ². MCTR = Vh/σ and CTRᵢ = hᵢ MCTRᵢ. At zero risk the reported gradient is zero. Signed factor and specific contributions together sum to σ.
- Stress returns are hᵀ(Xs + e) for supplied factor shocks s and residuals e. Historical replay freezes today's positions and exposures. Optimization maximizes αᵀ(w − b) under full investment, bounds and σ(w − b) ≤ TE. A bounded active-set solver works in factor space and bisects the risk tolerance. A feasible greedy maximum handles slack caps. The benchmark must satisfy the bounds and every specific variance must be positive.

## Attribution

[Brinson](src/attribution.rs) returns allocation, selection and interaction per segment. Write Δw = wₚ − wᵦ and Δr = rₚ − rᵦ. BHB uses Δw rᵦ, Brinson-Fachler uses Δw (rᵦ − Rᵦ), where Rᵦ is the overall benchmark return. Both use wᵦ Δr and Δw Δr for the other two effects.

Karnosky-Singer applies Fachler to local log returns less log cash. Independent currency weights allocate log cash plus log FX, centered on the benchmark deposit return. A logarithmic mean of gross wealth converts effects to simple-return units. This weighted-log convention can differ from buy-and-hold wealth.

`link` compounds each side separately. Cariño rescales by log-return slopes, Menchero distributes the smoothing residual in proportion to period active returns, GRAP multiplies prior portfolio wealth by subsequent benchmark growth, and Frongello applies the equivalent recurrence. Effects sum to compounded portfolio minus benchmark return. Call `Period::geometric_effects()` to divide by final benchmark wealth and reconcile to relative wealth minus one.

## CLI

Build with `cargo build --release`. The binary reads whitespace-separated numeric matrices from standard input. Separate blocks with blank lines. Vectors occupy one row. Histories run oldest first. For example, this analytical two-segment case has zero active weights and a single nonzero selection effect.

```sh
printf '0.5 0.5 0.02 0.01\n0.5 0.5 0 0\n' | target/release/portrisk bf
```

| Command | Input blocks in order | Output rows |
|---|---|---|
| `bhb`, `bf` | One block per date, rows wp wb rp rb | Portfolio and benchmark returns, then flattened effects |
| `ks` | Append cash, FX appreciation in base currency, portfolio and benchmark currency weights to each row | Same, with currency allocation fourth per row |
| `exposures` | Country IDs, industry IDs, caps, optional styles matrix | X and C blocks |
| `wls` | X, returns, positive objective weights, optional C | Factor returns, residuals |
| `nw LAGS` | Factor history | Long-run covariance F |
| `eigen OBS SIMS STRENGTH SEED` | F | Adjusted F, strength in [0,1] |
| `estimate LAGS PRIOR_DF` | Fixed X, objective weights, C, asset return history, group IDs | Model blocks X, F, d |
| `risk`, `active` | X, F, d, holdings, plus benchmark for active | σ, σ² and its factor and specific parts on one row, then exposures, MCTR, CTR, factor CTR, specific CTR |
| `stress` | X, F, d, holdings, shock history, residual history | Total, asset, factor and specific contributions per scenario |
| `optimize TE` | X, F, d, alpha, benchmark, lower bounds, upper bounds | Portfolio weights |

Append `carino`, `menchero`, `grap` or `frongello` to any attribution command for multiple dates. Both sides must net to one, including independent currency books. Supply returns even for absent segments. Use dense zero-based group IDs. X is assets by factors. Supply variances for d and explicit zero residuals for pure factor shocks.

## US industry study

[Data manifest and source archives](data/MANIFEST.md) · [Machine-readable results](benchmarks/results.json) · [Study code](benchmarks/study.py)

<!-- timing -->
**2000-01-03 to 2026-10-30** · 6,748 trading days · 322 monthly forecasts

The inverse-volatility portfolio returned **1,199.28%** cumulatively against **1,312.91%** for equal weights. Its ending wealth was **8.04% lower**. Selection within segments accounted for the largest shortfall under every linker.

| Linker | Allocation (pp) | Selection (pp) | Interaction (pp) | Relative return |
|---|---:|---:|---:|---:|
| Cariño | -2.2020 | -6.3530 | +0.5129 | -8.0421% |
| Menchero | -2.2212 | -6.1943 | +0.3733 | -8.0421% |
| GRAP | -2.1822 | -6.3720 | +0.5120 | -8.0421% |
| Frongello | -2.1822 | -6.3720 | +0.5120 | -8.0421% |

Effects are percentage points of relative wealth. Totals use unrounded values.

| Forecast | Median annual TE | Final annual TE | Factor share of final variance | Specific share |
|---|---:|---:|---:|---:|
| FF6 sample | 1.597% | 1.325% | 43.26% | 56.74% |
| FF6 Ledoit-Wolf | 1.565% | 1.317% | 42.60% | 57.40% |
| FF6 EWMA | 1.590% | 1.420% | 50.62% | 49.38% |
| Cross-sectional EWMA | 2.015% | 2.286% | 86.14% | 13.86% |

In the October 2026 FF6 sample forecast, **Coal** had the largest positive asset contribution (28.31 bp of annual TE). Its active weight was -1.224% and its marginal contribution was -23.125% per unit of active weight. The final Ledoit-Wolf shrinkage intensity was 35.43%.

Across 6,497 trailing windows, the highest daily CVaR was 6.236%, first reached in the window ending 2009-03-02. The final window had daily VaR of 1.237%, CVaR of 1.382% and an annualized information ratio of 0.069.

### Same-host kernel timings

macOS 27.3.1 arm64, 2026-12-31 UTC. Medians of 9 samples in milliseconds. Rust used 6 threads for attribution and one for rolling risk. All reference kernels ran serially. Ratios divide reference time by Rust time.

| Engine | Attribution ms | Ratio | Rolling risk ms | Ratio |
|---|---:|---:|---:|---:|
| Rust | 0.011318 | 1.00× | 0.166427 | 1.00× |
| Rust serial attribution | 0.056365 | 4.98× | n/a | n/a |
| Clang -O3 -mcpu=native | 0.095875 | 8.47× | 0.938875 | 5.64× |
| NumPy | 0.310959 | 27.48× | 2.311125 | 13.89× |
| SciPy | 0.302042 | 26.69× | 9.358667 | 56.23× |
| pandas | 0.604625 | 53.42× | n/a | n/a |
| statsmodels | n/a | n/a | 17.640958 | 106.00× |

Maximum absolute difference from NumPy across timed outputs and checksums was 1.847e-13. The largest error in the additional attribution, tail and covariance checks was 5.773e-15.
<!-- end timing -->

### Portfolio and models

The benchmark allocates equally to the 49 value-weighted US industry portfolios in the Kenneth French Data Library. The portfolio weights each industry by the inverse of its trailing 12-month sample volatility, normalized to sum to one. Both books rebalance daily to targets fixed before the month begins. No fees, turnover penalties or taxes are deducted. The exercise uses reconstructed targets and published returns, with no manager holdings or stock-level selection data.

[Eight research segments](benchmarks/study.py) group industries so selection measures the effect of different industry mixes within a segment. Allocation measures shifts across segments. Daily returns determine realized wealth and attribution. The monthly panels supply lagged signals and risk estimates. They are separate source series. The study uses one revised vintage, so it cannot establish what a manager would have seen in real time.

Each monthly forecast uses the prior 60 observations, including pre-2000 history. Risk is for the portfolio minus the benchmark at the start of that month. Annual TE and contributions scale monthly volatility by √12. The receipt includes final industry MCTR, ACTR and signed factor contributions for each model.

- **FF6 time series.** Regress each industry's excess return on an intercept, five-factor market excess return, SMB, HML, RMW, CMA and momentum. The intercept carries no factor risk. Use residual sum of squares divided by 53 for specific variance. Sample covariance uses divisor 59. Ledoit-Wolf shrinks centered maximum-likelihood covariance toward a scaled identity. EWMA uses a weighted mean and normalized exponential weights with a 12-month half-life. Both alternatives retain the same residual estimates.
- **Barra-style cross section.** Each month, regress excess returns across industries on eight segment indicators without an intercept, plus cross-sectionally standardized volatility and compounded momentum. Volatility uses months t−12 through t−1 and momentum uses t−12 through t−2. Equal regression weights avoid inferring capitalization from returns. Apply the current design to lagged factor covariance and diagonal residual variances, both estimated by the same EWMA convention.
- **Historical tail risk.** Each trailing 252-day window uses the worst 5% of daily portfolio returns, expressed as losses. VaR is the 13th largest loss. CVaR averages the worst 12 losses and 0.6 of the next, divided by 12.6. Information ratio is √252 times mean daily active return divided by its sample standard deviation.

### Timing and verification

Run `./scripts/verify.sh` with Rust 1.88+ including rustfmt and Clippy, Clang, Git, Python and uv. On first use, review the [source terms](data/MANIFEST.md). The script restores missing inputs locally from the primary archives, validates the pinned hashes and runs release tests, CLI parity, the study and repository checks. On macOS it verifies and ad hoc signs the Mach-O binaries. Set `PORTRISK_PYTHON` to the Python executable in an existing scientific environment or let uv resolve the pinned packages. No hosted CI is used.

The earlier microbenchmark excluded process startup but compared a validating, allocating Rust API with an unchecked C loop reusing static buffers. The measurements above cover different workloads. They do not measure a change in that original API.

- **Attribution** starts with aligned segment weights and returns. Every engine computes daily Brinson-Fachler effects and both Cariño and Menchero results by segment. [Rust](src/batch.rs) fuses the reductions, accumulating effects, active-return-weighted effects and log-slope-weighted effects. Scoped workers merge contiguous date blocks in a fixed order. [Clang](benchmarks/reference.c) uses a two-pass formula. Python uses vectorized arrays, SciPy BLAS or pandas for the effects and reductions.
- **Rolling risk** includes intercept fitting, sample factor covariance and residual variance estimation, TE, both variance components, all MCTR and ACTR values and factor contributions. [Rust](src/rolling.rs) updates sufficient statistics, rebuilding every 64 forecasts, and solves the small Cholesky system across contiguous asset columns. Use well-conditioned inputs for this normal-equation path. C rebuilds each centered window. NumPy uses batched solves, SciPy uses pivoted QR and statsmodels fits multivariate OLS. The other covariance models, cross-sectional fits, tail statistics and GRAP/Frongello checks run separately.
- **Measurement** excludes input preparation, process and worker startup, serialization and parity checks. Parallel dispatch and merging are timed. Each engine gets one warmup. Native samples average 16 in-process evaluations. Each Python sample times one evaluation, including array temporaries. Ratios compare these implementations on this host. CPU scheduling and BLAS builds affect them. R and StataNow SE were unavailable.
- **Gates** cover every output element and the sum of the flattened output in each sample, with absolute tolerance 1e-12. The receipt includes all measured samples. Publication requires the primary Rust timing to match or beat serial Clang and reach at least 10× each timed Python reference. The parallel attribution ratio includes the effect of extra cores.

## Scope

This is a linear factor model with diagonal specific risk. Provide cleaned data, classifications, style scaling and aligned histories. The core API uses the supplied horizon. There is no market feed, nonlinear repricing, transaction cost model or proprietary vendor calibration. The Gaussian eigenfactor adjustment is a Menchero-style estimator. Results have been checked against analytical and independent numerical references. The PORT-style analysis has not been compared with Bloomberg PORT or calibrated to a proprietary Barra model.

[MIT license](LICENSE)
