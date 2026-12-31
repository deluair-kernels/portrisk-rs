# Codebase ledger

## 2026-12-30 (America/New_York)

| Module | Contract and verified invariants |
|---|---|
| src/attribution.rs | Funded segment and currency books. BHB, Fachler and Karnosky-Singer reconcile. Four linkers preserve compounded differences and relative wealth across 100 path prefixes. |
| src/estimation.rs | Pivoted constrained QR, Bartlett HAC, inverse-gamma group pooling, seeded Wishart eigenfactor simulation. Checks cover neutrality, rank rejection, HAC double sums, group means, inverse chi-square moments and null modes. |
| src/risk.rs | Pivoted covariance factorization, Euler attribution, frozen-exposure replay, bounded active-set optimization. Checked against finite differences, analytical frontiers, grids and constructed KKT solutions. |
| src/main.rs | Numeric block protocol. The estimate command uses a fixed design and unadjusted HAC covariance. Apply eigen separately with an explicit effective observation count. |
| benchmarks/check.py | NumPy and SciPy parity through the release CLI. Includes independent null-space least squares, Gaussian sample simulations, dense risk, SLSQP objectives, and component-level Brinson linking. |
| benchmarks/reference.c | Clang -O3 asset-space variance and Fachler kernels. The timing comparison uses examples/measure.rs and requires exact portfolio, benchmark and weighted effect checksums. |

Release receipt on arm64 macOS, 23 Rust unit and property tests and one Rust documentation test passed. Python and C comparisons passed. The measured samples, compiler versions and UTC timestamp live in [results.json](../benchmarks/results.json). The verification script refreshes that file and its README summary together.

No vendor calibration or commercial-feed comparison was performed. Numerical fixtures are deterministic mathematical test inputs. Timings cover attribution only.
