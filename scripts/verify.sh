#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target" UV_CACHE_DIR="$PWD/target/uv-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
    arm64|aarch64) export CLANGFLAGS="-O3 -mcpu=native" ;;
    *) export CLANGFLAGS="-O3 -march=native" ;;
esac
unset PYTHONOPTIMIZE
if [[ ! -f data/ff6_factors_monthly.csv || ! -f data/portfolios_49_industry_monthly.csv ||
    ( ! -f data/ff49_daily_2000_2026.csv && ! -f data/ff49_daily_2000_2026.csv.gz ) ]]; then
    python3 scripts/french.py
fi
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo build --locked --release --all-targets
clang -std=c11 -Wall -Wextra -Werror $CLANGFLAGS benchmarks/reference.c -lm -o target/reference
if [[ $(uname -s) == Darwin ]]; then
    for bin in target/release/portrisk target/release/examples/measure target/reference; do
        file "$bin" | grep -F 'Mach-O'
        codesign --force --sign - "$bin"
        codesign --verify --strict "$bin"
    done
fi
cargo test --locked --release
if [[ -n "${PORTRISK_PYTHON:-}" ]]; then
    python_cmd=("$PORTRISK_PYTHON")
else
    python_cmd=(uv run --no-project --python 3.12 --with numpy==2.6.0 --with scipy==1.18.1
        --with pandas==3.1.2 --with statsmodels==0.15.0 --with scikit-learn==1.10.0 python)
fi
"${python_cmd[@]}" benchmarks/check.py
"${python_cmd[@]}" benchmarks/study.py
if [[ -d .github/workflows ]] && [[ -n $(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print -quit) ]]; then
    echo 'Hosted workflows are disabled' >&2
    exit 1
fi
if grep -En 'TODO|FIXME|XXX|todo!|unimplemented!|NotImplementedError|placeholder' src/*.rs examples/*.rs benchmarks/*.c benchmarks/*.py scripts/*.py README.md docs/*.md data/*.md; then
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|target/|__pycache__/|[^/]*\.(log|dta)$|data/[^/]*\.csv(\.gz)?$)'; then
    exit 1
fi
git diff --check
git diff --cached --check
echo 'Local verification passed'
