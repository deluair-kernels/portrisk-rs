# Codebase ledger

## 2026-12-30 · US industry study (America/New_York)

**VERIFIED** against the [source archives and input hashes](../data/MANIFEST.md). The October 2026 vintage reconstructed all three staged CSVs byte for byte. The source prohibits redistribution. Local inputs are ignored, with a hash-gated restore in `scripts/french.py`. A clean-directory restore reproduced the staged files byte for byte. Revisions to the live archives can prevent exact reconstruction.

| Component | Verification and limits |
|---|---|
| `src/batch.rs` | Segment-level fused Cariño and Menchero reductions, serial and scoped. Check both against direct NumPy outputs. The logarithmic slope uses the atanh series for small relative differences and log differences elsewhere. |
| `src/rolling.rs` | Rolling FF6 normal equations for well-conditioned, full-rank histories. Forecast t uses returns through t−1. Cross-check full covariance and Euler vectors against SciPy QR, NumPy, statsmodels and C. Tail rank uses positive fractional mass with an integer boundary correction. |
| `src/estimation.rs` | Compare scaled-identity Ledoit-Wolf against scikit-learn and half-life EWMA against dense weighted centered products. |
| `examples/measure.rs`, `benchmarks/study.py` | Rust QR fits validate alternative FF6 models. Independent NumPy cross-sectional fits use prior volatility and skip-month momentum. Daily and monthly input units differ. Daily targets reset every trading day. |
| `scripts/verify.sh` | Refresh both tables from the same [receipt](../benchmarks/results.json) after numerical and speed gates. Timings exclude preparation and worker creation. C rebuilds windows, Rust updates them. Serial and parallel attribution are reported separately. |

**COULD NOT CONFIRM** vendor agreement, R or StataNow SE timings. The return panels are a single revised vintage. Input dates are observation dates, with no publication-lag model.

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

## 2026-12-30 · original CLI release (historical)

| Module | Contract and verified invariants |
|---|---|
| src/attribution.rs | Funded segment and currency books. BHB, Fachler and Karnosky-Singer reconcile. Four linkers preserve compounded differences and relative wealth across 100 path prefixes. |
| src/estimation.rs | Pivoted constrained QR, Bartlett HAC, inverse-gamma group pooling, seeded Wishart eigenfactor simulation. Checks cover neutrality, rank rejection, HAC double sums, group means, inverse chi-square moments and null modes. |
| src/risk.rs | Pivoted covariance factorization, Euler attribution, frozen-exposure replay, bounded active-set optimization. Checked against finite differences, analytical frontiers, grids and constructed KKT solutions. |
| src/main.rs | Numeric block protocol. The estimate command uses a fixed design and unadjusted HAC covariance. Apply eigen separately with an explicit effective observation count. |
| benchmarks/check.py | NumPy and SciPy parity through the release CLI. Includes independent null-space least squares, Gaussian sample simulations, dense risk, SLSQP objectives, and component-level Brinson linking. |
| benchmarks/reference.c | Clang -O3 asset-space variance and Fachler kernels. The timing comparison uses examples/measure.rs and requires exact portfolio, benchmark and weighted effect checksums. |

Release receipt on arm64 macOS, 23 Rust unit and property tests and one Rust documentation test passed. Python and C comparisons passed. The historical receipt is available at commit `98ea332`. The industry study supersedes its synthetic timings.

No vendor calibration or commercial-feed comparison was performed. Numerical fixtures are deterministic mathematical test inputs. The original timings covered attribution only.
