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

## Local verification

Run `scripts/verify.sh` with Rust 1.88+ including rustfmt and Clippy, Clang, Git and uv. On macOS the script verifies Mach-O output and signs locally. It runs release tests, numerical comparisons, the timed benchmark and repository checks. It refreshes [results.json](benchmarks/results.json) and the table below.

The benchmark computes all Brinson-Fachler effects for 131,072 deterministic binary-fraction segments. Each implementation runs one warmup and nine measured iterations on the same host. Timing excludes input generation, process startup and checksum calculation. The checked Rust API allocates output, validates funding and reconciliation, and uses compensated sums. C reuses static output. NumPy and SciPy use vectorized NumPy effects with different dot products. The references omit input validation. Ratios below one mean Rust took longer.

<!-- timing -->
| Implementation | Median ms | Reference time / Rust time |
|---|---:|---:|
| Rust release | 1.082708 | 1.000× |
| Clang -O3 | 0.223000 | 0.206× |
| Python / NumPy | 0.351167 | 0.324× |
| Python / SciPy BLAS | 0.284042 | 0.262× |

All runs matched exactly. Weighted effect checksum `5.4121002563078946e-05`.
<!-- end timing -->

## Scope

This is a linear factor model with diagonal specific risk. Provide cleaned data, classifications, style scaling and aligned histories. There is no automatic annualization, market feed, nonlinear repricing, transaction cost model or proprietary vendor calibration. The Gaussian eigenfactor adjustment is a Menchero-style estimator. Results have been checked against analytical and independent numerical references. Agreement with commercial terminals has not been established.

[MIT license](LICENSE)
