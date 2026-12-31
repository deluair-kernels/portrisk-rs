#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target" UV_CACHE_DIR="$PWD/target/uv-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo build --locked --release --all-targets
clang -std=c11 -Wall -Wextra -Werror -O3 benchmarks/reference.c -o target/reference
if [[ $(uname -s) == Darwin ]]; then
    for bin in target/release/portrisk target/release/examples/measure target/reference; do
        file "$bin" | grep -F 'Mach-O'
        codesign --force --sign - "$bin"
        codesign --verify --strict "$bin"
    done
fi
cargo test --locked --release
uv run --no-project --python 3.12 --with numpy==2.6.0 --with scipy==1.18.1 python benchmarks/check.py
if [[ -d .github/workflows ]] && [[ -n $(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print -quit) ]]; then
    echo 'Hosted workflows are disabled' >&2
    exit 1
fi
if grep -En 'TODO|FIXME|XXX|todo!|unimplemented!|NotImplementedError|placeholder' src/*.rs examples/*.rs benchmarks/*.c benchmarks/*.py README.md docs/*.md; then
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|target/|__pycache__/)'; then
    exit 1
fi
git diff --check
git diff --cached --check
echo 'Local verification passed'
