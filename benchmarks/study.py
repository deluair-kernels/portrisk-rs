"""FF49 study and native/reference parity. All reported numbers originate here."""

import datetime
import gzip
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels.api as sm
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg
from sklearn.covariance import ledoit_wolf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from french import validate

GROUPS = {
    "Consumer": "Agric Food Soda Beer Smoke Toys Fun Books Hshld Clths Txtls",
    "Health": "Hlth MedEq Drugs",
    "Materials": "Chems Rubbr Steel Gold Mines Paper Boxes",
    "Industrials": "BldMt Cnstr FabPr Mach ElcEq Autos Aero Ships Guns Trans",
    "Energy and utilities": "Coal Oil Util",
    "Technology and telecom": "Telcm BusSv Hardw Softw Chips LabEq",
    "Services": "PerSv Whlsl Rtail Meals Other",
    "Finance": "Banks Insur RlEst Fin",
}
FACTORS = ["Mkt-RF_5F", "SMB_5F", "HML", "RMW", "CMA", "Mom"]
W = 60
N = 49
G = len(GROUPS)
K = len(FACTORS)
DAYS = 252
RUNS = 9
LIMIT = 1e-12


def load(name, hashes):
    path = ROOT / "data" / name
    raw = (
        path.read_bytes()
        if path.exists()
        else gzip.decompress(path.with_suffix(".csv.gz").read_bytes())
    )
    hashes[name] = validate(name, raw)
    frame = pd.read_csv(io.BytesIO(raw), index_col="date")
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert np.isfinite(frame.values).all() and frame.values.min() > -99
    return frame


def windows(x, width):
    return np.moveaxis(sliding_window_view(x, width, axis=0), -1, 1)


def inputs():
    hashes = {}
    daily = load("ff49_daily_2000_2026.csv", hashes)
    monthly = load("portfolios_49_industry_monthly.csv", hashes) / 100
    ff = load("ff6_factors_monthly.csv", hashes) / 100
    assert monthly.columns.equals(daily.columns) and daily.shape == (6748, N)
    months = daily.index // 100
    dates = months.unique()
    assert len(dates) == 322 and dates.equals(monthly.loc[200001:].index)
    start = monthly.index.get_loc(dates[0]) - W
    hist = monthly.iloc[start:]
    ff = ff.loc[hist.index]
    assert len(hist) == W + len(dates)
    prior = windows(monthly.values[start - 12 : -1], 12)
    vol = prior.std(axis=1, ddof=1)
    momentum = np.prod(1 + prior[:, :-1], axis=1) - 1

    def standardize(a):
        return (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)

    groups = np.array([daily.columns.isin(names.split()) for names in GROUPS.values()], dtype=float)
    assert (groups.sum(0) == 1).all() and (groups.sum(1) > 1).all()
    design = np.concatenate(
        [
            np.broadcast_to(groups.T, (len(hist), N, G)),
            standardize(vol)[..., None],
            standardize(momentum)[..., None],
        ],
        axis=2,
    )
    weights = 1 / vol
    weights /= weights.sum(1, keepdims=True)
    panel = np.column_stack([ff[FACTORS], hist.values - ff[["RF"]].values, weights - 1 / N])
    w = weights[W:][dates.get_indexer(months)]
    wp = w @ groups.T
    wb = np.broadcast_to(groups.mean(1), wp.shape)
    rp = (daily.values * w) @ groups.T / wp
    rb = daily.values @ groups.T / groups.sum(1)
    books = np.stack([wp, wb, rp, rb], axis=1)
    check("funded portfolio", (wp * rp).sum(1), (daily.values * w).sum(1))
    check("funded benchmark", (wb * rb).sum(1), daily.values.mean(1))
    info = {
        "sha256": hashes,
        "days": len(daily),
        "months": len(dates),
        "first": str(daily.index[0]),
        "last": str(daily.index[-1]),
        "first_forecast": str(dates[0]),
        "last_forecast": str(dates[-1]),
        "window": W,
        "daily_window": DAYS,
        "industries": list(daily.columns),
        "factors": FACTORS,
        "segments": GROUPS,
        "half_life": 12,
        "confidence": 0.95,
    }
    return info, books, np.ascontiguousarray(panel), design, daily.index


def check(name, x, y):
    assert np.shape(x) == np.shape(y), (name, np.shape(x), np.shape(y))
    err = float(np.max(np.abs(np.subtract(x, y))))
    if not err <= LIMIT:
        i = np.unravel_index(np.abs(x - y).argmax(), np.shape(x))
        raise ValueError((name, err, i, np.asarray(x)[i], np.asarray(y)[i]))
    return err


def attribution(columns, method="numpy", detail=False):
    wp, wb, rp, rb = columns
    p, b = (wp * rp).sum(axis=1), (wb * rb).sum(axis=1)
    if method == "pandas":
        p, b = p.to_numpy(), b.to_numpy()
    lp, lb = np.log1p(p).sum(), np.log1p(b).sum()
    delta = p - b
    relative = np.log1p(delta / (1 + b))
    whole = np.exp(lb) * np.expm1(lp - lb) / (lp - lb)
    carino = whole * np.divide(relative, delta, out=1 / (1 + b), where=delta != 0)
    n = len(p)
    m = np.exp(lb - lb / n) * np.expm1(lp - lb) / (n * np.expm1((lp - lb) / n))
    menchero = m + delta * (np.exp(lb) * np.expm1(lp - lb) - m * delta.sum()) / (delta @ delta)
    dw, dr = wp - wb, rp - rb
    if method == "pandas":
        effects = pd.concat([dw * rb.sub(b, axis="index"), wb * dr, dw * dr], axis=1).to_numpy()
    else:
        effects = np.stack([dw * (rb - b[:, None]), wb * dr, dw * dr], axis=1).reshape(n, -1)
    if method == "scipy":
        return np.r_[
            np.expm1([lp, lb]),
            linalg.blas.dgemv(1.0, effects.T, carino),
            linalg.blas.dgemv(1.0, effects.T, menchero),
        ]
    if detail:
        grap = np.r_[1.0, np.cumprod(1 + p[:-1])] * np.r_[np.cumprod(1 + b[:0:-1])[::-1], 1.0]
        return p, b, effects, np.stack([carino, menchero, grap, grap]) @ effects
    return np.r_[np.expm1([lp, lb]), carino @ effects, menchero @ effects]


def decompose(beta, cov, d, h):
    a = np.einsum("tki,ti->tk", beta, h)
    fb = np.einsum("tkj,tj->tk", cov, a)
    common = (a * fb).sum(1)
    specific = (h * h * d).sum(1)
    te = np.sqrt(common + specific)
    mctr = (np.einsum("tki,tk->ti", beta, fb) + d * h) / te[:, None]
    return np.column_stack([te, common, specific, mctr, mctr * h, a * fb / te[:, None]])


def regress(data, method, detail=False):
    f, y, h = data
    x = f - f.mean(1, keepdims=True)
    z = y - y.mean(1, keepdims=True)
    gram = x.transpose(0, 2, 1) @ x
    if method == "numpy":
        beta = np.linalg.solve(gram, x.transpose(0, 2, 1) @ z)
    elif method == "scipy":
        beta = np.stack(
            [
                linalg.lstsq(a, b, lapack_driver="gelsy", check_finite=False)[0]
                for a, b in zip(x, z, strict=True)
            ]
        )
    else:
        beta = np.stack(
            [sm.OLS(b, sm.add_constant(a)).fit().params[1:] for a, b in zip(f, y, strict=True)]
        )
    d = ((z - x @ beta) ** 2).sum(1) / (W - K - 1)
    if detail:
        return beta, d
    cov = gram / (W - 1)
    return np.column_stack([cov.reshape(len(h), -1), decompose(beta, cov, d, h)]).ravel()


def timed(fun, *args):
    samples = []
    results = []
    for _ in range(RUNS + 1):
        start = time.perf_counter_ns()
        value = fun(*args)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        results.append(value)
    return np.array(samples), np.stack(results)


def native(path, payload, months):
    raw = subprocess.check_output([ROOT / path], input=payload)
    values = np.frombuffer(raw, dtype=np.float64)
    risk_width = K * K + 3 + 2 * N + K
    width = 2 + 2 + 6 * G + months * risk_width
    size = (RUNS + 1) * width
    rows = values[:size].reshape(-1, width)
    return rows[:, :2].T, rows[:, 2 : 4 + 6 * G], rows[:, 4 + 6 * G :], values[size:]


def compare(times, outputs):
    truth = outputs["numpy"][0]
    report = {}
    for key, samples in times.items():
        assert samples.shape == (RUNS + 1,) and (samples > 0).all()
        values = outputs[key]
        errors = [check(key, row, truth) for row in values]
        sums = values.sum(1)
        errors.append(check(key + " checksum", sums, np.full_like(sums, truth.sum())))
        report[key] = {
            "samples_ms": samples[1:].tolist(),
            "median_ms": statistics.median(samples[1:].tolist()),
            "checksum": float(sums[0]),
            "max_abs_error": max(errors),
        }
    for engine in report.values():
        engine["rust_speedup"] = engine["median_ms"] / report["rust"]["median_ms"]
    all_values = np.vstack(list(outputs.values()))
    check("all engine outputs", all_values.max(0), all_values.min(0))
    sums = all_values.sum(1)
    check("all engine checksums", sums.max(), sums.min())
    return report


def measure(info, books, panel, design):
    header = np.array([len(books), len(panel)], dtype=np.float64)
    shared = header.tobytes() + books.tobytes() + panel.tobytes()
    times, linked, risk = {}, {}, {}
    for name, path in [("rust", "target/release/examples/measure"), ("clang", "target/reference")]:
        payload = shared + design.tobytes() if name == "rust" else shared
        times[name], linked[name], risk[name], extra = native(path, payload, info["months"])
        if name == "rust":
            diagnostics = extra
        else:
            assert not len(extra)
    columns = tuple(np.ascontiguousarray(c) for c in books.transpose(1, 0, 2))
    ta = {key: t[0] for key, t in times.items()}
    tr = {key: t[1] for key, t in times.items()}
    info["attribution_threads"] = int(diagnostics[0])
    cut = 1 + (RUNS + 1) * (3 + 6 * G)
    parallel = diagnostics[1:cut].reshape(RUNS + 1, -1)
    diagnostics = diagnostics[cut:]
    ta["rust_serial"], linked["rust_serial"] = ta["rust"], linked["rust"]
    ta["rust"], linked["rust"] = parallel[:, 0], parallel[:, 1:]
    for engine in ["numpy", "scipy", "pandas"]:
        args = (
            tuple(pd.DataFrame(c, copy=False) for c in columns) if engine == "pandas" else columns
        )
        ta[engine], linked[engine] = timed(attribution, args, engine)
    data = (windows(panel[:-1, :K], W), windows(panel[:-1, K : K + N], W), panel[W:, K + N :])
    for engine in ["numpy", "scipy", "statsmodels"]:
        tr[engine], risk[engine] = timed(regress, data, engine)
    reports = {"attribution": compare(ta, linked), "rolling": compare(tr, risk)}
    for key, report in reports.items():
        print(
            key,
            {
                k: (round(float(v["median_ms"]), 5), round(float(v["rust_speedup"]), 2))
                for k, v in report.items()
            },
        )
    return reports, diagnostics, data, columns, risk["rust"][0].reshape(info["months"], -1)


def ewma(x):
    weights = 2.0 ** (np.arange(1 - W, 1) / 12)
    weights /= weights.sum()
    z = x - np.einsum("s,tsi->ti", weights, x)[:, None, :]
    return (z.transpose(0, 2, 1) * weights) @ z


def risk_summary(rows, h, industries, labels):
    te, common, specific = rows[:, :3].T
    mctr, actr, ctr = np.split(rows[:, 3:], [N, 2 * N], axis=1)
    errors = [
        check("Euler", actr.sum(1), te),
        check("ACTR", mctr * h, actr),
        check("factor + specific", common + specific, te**2),
        check("factor contributions", ctr.sum(1) + specific / te, te),
    ]
    ann = float(np.sqrt(12))
    return {
        "median_annual_te": float(np.median(te) * ann),
        "last_annual_te": float(te[-1] * ann),
        "last_factor_variance_share": float(common[-1] / te[-1] ** 2),
        "last_specific_variance_share": float(specific[-1] / te[-1] ** 2),
        "last_annual_mctr": dict(zip(industries, (mctr[-1] * ann).tolist(), strict=True)),
        "last_annual_actr": dict(zip(industries, (actr[-1] * ann).tolist(), strict=True)),
        "last_annual_factor_ctr": dict(zip(labels, (ctr[-1] * ann).tolist(), strict=True)),
        "max_reconciliation_error": max(errors),
    }


def diagnostics(info, raw, data, columns, risk, panel, design, dates):
    p, b, effects, expected = attribution(columns, detail=True)
    errors = {"daily_fachler": check("daily effects", effects.sum(1), p - b)}
    totals = np.expm1(np.log1p([p, b]).sum(1))
    linked = {}
    width = 2 + 6 * G
    for i, method in enumerate(["Carino", "Menchero", "GRAP", "Frongello"]):
        values = raw[i * width : (i + 1) * width]
        reference = np.r_[
            totals,
            expected[i].reshape(3, G).T.ravel(),
            expected[i].reshape(3, G).T.ravel() / (1 + totals[1]),
        ]
        errors[method] = check(method, values, reference)
        absolute, relative = values[2:].reshape(2, G, 3)
        check(
            method + " reconciliation",
            np.array([absolute.sum(), relative.sum()]),
            np.array([totals[0] - totals[1], (totals[0] - totals[1]) / (1 + totals[1])]),
        )
        linked[method] = {
            "compounded": absolute.sum(0).tolist(),
            "geometric": relative.sum(0).tolist(),
            "by_segment": dict(zip(GROUPS, absolute.tolist(), strict=True)),
        }
    raw = raw[4 * width :]
    count = len(p) - DAYS + 1
    tail = raw[: 3 * count].reshape(count, 3)
    losses = np.sort(-windows(p, DAYS), axis=1)[:, ::-1]
    mass = DAYS * (1 - info["confidence"])
    k = int(mass)
    es = (losses[:, :k].sum(1) + (mass - k) * losses[:, k]) / mass
    active = windows(p - b, DAYS)
    ir = np.sqrt(DAYS) * active.mean(1) / active.std(1, ddof=1)
    errors["tail"] = check("VaR CVaR IR", tail, np.column_stack([losses[:, k], es, ir]))
    worst = np.flatnonzero(tail[:, 1].max() - tail[:, 1] < 1e-15)[0]
    tail_summary = {
        "windows": count,
        "last_var": float(tail[-1, 0]),
        "last_cvar": float(tail[-1, 1]),
        "last_ir": float(tail[-1, 2]),
        "max_cvar": float(tail[worst, 1]),
        "max_cvar_first_end": str(dates[worst + DAYS - 1]),
    }
    raw = raw[3 * count :].reshape(info["months"], -1)
    f, _, h = data
    beta, d = regress(data, "scipy", detail=True)
    annual = {"FF6 sample": risk_summary(risk[:, K * K :], h, info["industries"], FACTORS)}
    lw, shrinkage = zip(*(ledoit_wolf(x) for x in f), strict=True)
    errors["shrinkage"] = check("shrinkage", raw[:, 0], np.array(shrinkage))
    pos = 1
    for name, cov in [("FF6 Ledoit-Wolf", np.stack(lw)), ("FF6 EWMA", ewma(f))]:
        actual = raw[:, pos : pos + risk.shape[1]]
        pos += risk.shape[1]
        reference = np.column_stack([cov.reshape(len(h), -1), decompose(beta, cov, d, h)])
        errors[name] = check(name, actual, reference)
        annual[name] = risk_summary(actual[:, K * K :], h, info["industries"], FACTORS)
    returns = panel[:, K : K + N]
    style = np.stack(
        [np.linalg.lstsq(x, y, rcond=None)[0] for x, y in zip(design, returns, strict=True)]
    )
    residual = returns - np.einsum("tij,tj->ti", design, style)
    common = ewma(windows(style[:-1], W))
    specific = ewma(windows(residual[:-1], W)).diagonal(axis1=1, axis2=2)
    reference = decompose(design[W:].transpose(0, 2, 1), common, specific, h)
    errors["cross_section"] = check("cross-sectional risk", raw[:, pos:], reference)
    annual["Cross-sectional EWMA"] = risk_summary(
        raw[:, pos:], h, info["industries"], [*GROUPS, "volatility", "momentum"]
    )
    return {
        "portfolio": float(totals[0]),
        "benchmark": float(totals[1]),
        "difference": float(totals[0] - totals[1]),
        "relative": float((totals[0] - totals[1]) / (1 + totals[1])),
        "linked": linked,
        "tail": tail_summary,
        "risk": annual,
        "last_shrinkage": float(raw[-1, 0]),
        "max_abs_errors": errors,
    }


def study():
    info, books, panel, design, dates = inputs()
    reports, raw, data, columns, risk = measure(info, books, panel, design)
    empirical = diagnostics(info, raw, data, columns, risk, panel, design, dates)
    return {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "host": "macOS " + platform.mac_ver()[0] + " " + platform.machine()
        if platform.system() == "Darwin"
        else platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "statsmodels": sm.__version__,
        "sklearn": sklearn.__version__,
        "rust": subprocess.check_output(["rustc", "-V"], text=True).strip(),
        "clang": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
        "rustflags": os.environ.get("RUSTFLAGS"),
        "clangflags": os.environ.get("CLANGFLAGS"),
        "warmups": 1,
        "runs": RUNS,
        "native_repetitions": 16,
        "abs_tolerance": LIMIT,
        "inputs": info,
        "benchmarks": reports,
        "empirical": empirical,
    }


def render(r):
    info, study = r["inputs"], r["empirical"]
    start, end = (datetime.datetime.strptime(info[k], "%Y%m%d").date() for k in ("first", "last"))
    tail = study["tail"]
    worst = datetime.datetime.strptime(tail["max_cvar_first_end"], "%Y%m%d").date()
    sample = study["risk"]["FF6 sample"]
    direction = "lower" if study["relative"] < 0 else "higher"
    interpretation = ""
    if all(
        np.argmin(v["geometric"]) == 1 and v["geometric"][1] < 0 for v in study["linked"].values()
    ):
        interpretation = (
            " Selection within segments accounted for the largest shortfall under every linker."
        )
    leader = max(sample["last_annual_actr"], key=sample["last_annual_actr"].get)
    active = sample["last_annual_actr"][leader] / sample["last_annual_mctr"][leader]
    lines = [
        f"**{start} to {end}** · {info['days']:,} trading days · {info['months']} monthly forecasts",
        "",
        (
            f"The inverse-volatility portfolio returned **{study['portfolio']:,.2%}** cumulatively "
            f"against **{study['benchmark']:,.2%}** for equal weights. Its ending wealth was "
            f"**{abs(study['relative']):.2%} {direction}**.{interpretation}"
        ),
        "",
        "| Linker | Allocation (pp) | Selection (pp) | Interaction (pp) | Relative return |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, link in study["linked"].items():
        effects = " | ".join(f"{100 * v:+.4f}" for v in link["geometric"])
        label = "Cariño" if name == "Carino" else name
        lines.append(f"| {label} | {effects} | {sum(link['geometric']):.4%} |")
    lines.extend(
        [
            "",
            "Effects are percentage points of relative wealth. Totals use unrounded values.",
            "",
            "| Forecast | Median annual TE | Final annual TE | Factor share of final variance | Specific share |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, model in study["risk"].items():
        lines.append(
            f"| {name} | {model['median_annual_te']:.3%} | {model['last_annual_te']:.3%} "
            f"| {model['last_factor_variance_share']:.2%} | {model['last_specific_variance_share']:.2%} |"
        )
    lines.extend(
        [
            "",
            (
                f"In the {end:%B %Y} FF6 sample forecast, **{leader}** had the largest positive asset "
                f"contribution ({sample['last_annual_actr'][leader] * 10000:.2f} bp of annual TE). "
                f"Its active weight was {active:+.3%} and its marginal contribution was "
                f"{sample['last_annual_mctr'][leader]:+.3%} per unit of active weight. "
                f"The final Ledoit-Wolf shrinkage intensity was {study['last_shrinkage']:.2%}."
            ),
            "",
            (
                f"Across {tail['windows']:,} trailing windows, the highest daily CVaR was "
                f"{tail['max_cvar']:.3%}, first reached in the window ending {worst}. "
                f"The final window had daily VaR of {tail['last_var']:.3%}, CVaR of "
                f"{tail['last_cvar']:.3%} and an annualized information ratio of {tail['last_ir']:.3f}."
            ),
            "",
            "### Same-host kernel timings",
            "",
            (
                f"{r['host']}, {r['utc'][:10]} UTC. Medians of {r['runs']} samples in milliseconds. "
                f"Rust used {info['attribution_threads']} threads for attribution and one for rolling risk. "
                "All reference kernels ran serially. Ratios divide reference time by Rust time."
            ),
            "",
            "| Engine | Attribution ms | Ratio | Rolling risk ms | Ratio |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, name in [
        ("rust", "Rust"),
        ("rust_serial", "Rust serial attribution"),
        ("clang", "Clang " + r["clangflags"]),
        ("numpy", "NumPy"),
        ("scipy", "SciPy"),
        ("pandas", "pandas"),
        ("statsmodels", "statsmodels"),
    ]:
        cells = []
        for report in r["benchmarks"].values():
            entry = report.get(key)
            cells.append(
                f"{entry['median_ms']:.6f} | {entry['rust_speedup']:.2f}×" if entry else "n/a | n/a"
            )
        lines.append(f"| {name} | {' | '.join(cells)} |")
    err = max(
        engine["max_abs_error"] for report in r["benchmarks"].values() for engine in report.values()
    )
    lines.extend(
        [
            "",
            (
                f"Maximum absolute difference from NumPy across timed outputs and checksums "
                f"was {err:.3e}. The largest error in the additional attribution, tail and "
                f"covariance checks was {max(study['max_abs_errors'].values()):.3e}."
            ),
        ]
    )
    return "\n".join(lines)


def publish(r):
    for name, report in r["benchmarks"].items():
        for key, row in report.items():
            threshold = 1 if key == "clang" else 10
            if not key.startswith("rust") and row["rust_speedup"] < threshold:
                raise RuntimeError(f"{name} failed {threshold}x target against {key}")
    receipt = json.dumps(r, indent=2, allow_nan=False) + "\n"
    block = render(json.loads(receipt))
    docs = {}
    for file in ["README.md", "docs/CODEBASE_LEDGER.md"]:
        path = ROOT / file
        before, rest = path.read_text().split("<!-- timing -->")
        _, after = rest.split("<!-- end timing -->")
        docs[path] = before + "<!-- timing -->\n" + block + "\n<!-- end timing -->" + after
    (ROOT / "benchmarks/results.json").write_text(receipt)
    for path, text in docs.items():
        path.write_text(text)


if __name__ == "__main__":
    publish(study())
