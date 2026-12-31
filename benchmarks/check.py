"""Independent numerical checks and local Brinson-Fachler benchmark."""
import datetime
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from numpy.testing import assert_allclose
from scipy import linalg, optimize
from scipy.linalg.blas import ddot

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release/portrisk"


def cli(command, *blocks):
    data = "\n\n".join(
        "\n".join(" ".join(map(str, row)) for row in np.atleast_2d(block))
        for block in blocks
    )
    response = subprocess.check_output([BIN, *command.split()], input=data, text=True)
    return [np.array(line.split(), dtype=float)
            for line in response.splitlines() if line.strip()]


def close(x, y):
    assert_allclose(x, y, rtol=2e-10, atol=2e-12, equal_nan=False)


def hac(f, lag):
    z = f - f.mean(axis=0)
    s = z.T @ z
    for k in range(1, lag + 1):
        a = z[k:].T @ z[:-k]
        s += (1 - k / (lag + 1)) * (a + a.T)
    return s / len(f)


def parity():
    rng = np.random.default_rng(1986)
    n = 12
    x = np.column_stack((np.ones(n), np.eye(2)[np.arange(n) % 2], rng.normal(size=n)))
    c = np.array([[0., 2., 3., 0.]])
    weights = rng.uniform(.2, 1, n)
    history = rng.normal(0, .03, (43, n))
    country, industry = np.arange(n) % 2, np.arange(n) % 3
    design = cli("exposures", country, industry, weights, x[:, -1:])
    close(design[:n], np.column_stack((x[:, :3], np.eye(3)[industry], x[:, -1])))
    close(design[-2:], np.array([[0, *np.bincount(country, weights), 0, 0, 0, 0],
                                 [0, 0, 0, *np.bincount(industry, weights), 0]]) / weights.sum())
    z = linalg.null_space(c)
    coef = linalg.lstsq(np.sqrt(weights[:, None]) * (x @ z),
                        np.sqrt(weights[:, None]) * history.T)[0]
    f = (z @ coef).T
    e = history - f @ x.T
    fit, residual = cli("wls", x, history[0], weights, c)
    close(fit, f[0])
    close(residual, e[0])
    cov = hac(f, 4)
    close(cli("nw 4", f), cov)
    adjusted = np.array(cli("eigen 43 4096 1 543", cov))
    values, axes = linalg.eigh(cov)
    positive = values > values.max()*1e-12
    basis = axes[:, positive]
    vals = values[positive]
    draws = np.random.default_rng(94).normal(size=(8192, 42, len(vals))) * np.sqrt(vals)
    samples, rotation = np.linalg.eigh(draws.transpose(0, 2, 1) @ draws / 42)
    bias = ((vals @ (rotation**2)) / samples).mean(axis=0)
    assert_allclose(np.diag(basis.T @ adjusted @ basis), vals*bias, rtol=.025)
    close(adjusted @ axes[:, ~positive], 0)
    raw = e.var(axis=0, ddof=1)
    d = (42 * raw + 6 * raw.mean()) / 48
    model = cli("estimate 4 6", x, weights, c, history, np.zeros(n))
    close(model[:n], x)
    close(model[n:-1], cov)
    close(model[-1], d)
    b, w = rng.dirichlet(np.ones(n), 2)
    sigma = x @ cov @ x.T + np.diag(d)
    for command, args, h in [("risk", [w], w), ("active", [w, b], w - b)]:
        out = cli(command, x, cov, d, *args)
        v = h @ sigma @ h
        packed = np.concatenate((x.ravel(), cov.ravel(), d, h))
        text = f"{n} {len(cov)} " + " ".join(map(str, packed))
        c_var = subprocess.check_output([ROOT/"target/reference", "variance"],
                                        text=True, input=text)
        close(out[0][1], float(c_var))
        sd = np.sqrt(v)
        g = sigma @ h / sd
        a = x.T @ h
        close(out[0], [sd, v, a @ cov @ a, h**2 @ d])
        for actual, ref in zip(out[1:], [a, g, h*g, a*(cov @ a)/sd, h**2*d/sd],
                               strict=True):
            close(actual, ref)
    replay = cli("stress", x, cov, d, w, f, e)
    close(np.ravel(replay[::4]), history @ w)
    close(replay[1::4], history * w)
    alpha = rng.normal(size=n)
    lo, hi = np.zeros(n), np.maximum(b, .15)
    for te in [.0008, .004, .02]:
        result = cli(f"optimize {te}", x, cov, d, alpha, b, lo, hi)[0]
        ref = optimize.minimize(
            lambda p: -p @ alpha, b, jac=lambda p: -alpha, method="SLSQP",
            bounds=list(zip(lo, hi)), constraints=[
                dict(type="eq", fun=lambda p: p.sum()-1, jac=lambda p: np.ones(n)),
                dict(type="ineq", fun=lambda p: 1-(p-b) @ sigma @ (p-b)/te**2,
                     jac=lambda p: -2*sigma @ (p-b)/te**2)],
            options={"ftol": 1e-11, "maxiter": 1000})
        assert ref.success, ref.message
        close(result.sum(), 1.)
        assert np.all(result >= lo-1e-11) and np.all(result <= hi+1e-11)
        assert (result-b) @ sigma @ (result-b) <= te**2 + 1e-14
        assert_allclose(result @ alpha, -ref.fun, atol=1e-8, rtol=1e-8)
    rows = []
    for _ in range(8):
        p, q = rng.dirichlet(np.ones(n), 2)
        r, s = rng.normal(0, .03, (2, n))
        rows.append(np.column_stack((p, q, r, s)))
    p, q, r, s = np.transpose(rows, (2, 0, 1))
    rp, rb = (p*r).sum(1), (q*s).sum(1)
    a, b = np.prod(1+rp)-1, np.prod(1+rb)-1
    delta = rp-rb
    m = (a-b)/(len(rows)*((1+a)**(1/len(rows))-(1+b)**(1/len(rows))))
    for method, scales in {
        "carino": (np.log1p(rp)-np.log1p(rb))/delta*(a-b)/(np.log1p(a)-np.log1p(b)),
        "menchero": m+delta*((a-b)-m*delta.sum())/(delta @ delta),
        "grap": [np.prod(1+rp[:i])*np.prod(1+rb[i+1:]) for i in range(len(rows))],
    }.items():
        for cmd, center in [("bf", rb[:, None]), ("bhb", 0)]:
            effects = np.stack(((p-q)*(s-center), q*(r-s), (p-q)*(r-s)), axis=2)
            ret, out = cli(f"{cmd} {method}", *rows)
            close(ret, [a, b])
            close(out, scales @ effects.reshape(len(rows), -1))
            if method == "grap":
                close(cli(f"{cmd} frongello", *rows)[1], out)
    cash, fx = rng.uniform(0, .01, (2, n))
    cp, cb = rng.dirichlet(np.ones(n), 2)
    ks = np.column_stack((rows[0], cash, fx, cp, cb))
    ret, effects = cli("ks", ks)
    deposit = np.log((1+cash)*(1+fx))
    premium = np.log((1+ks[:, 2:4])/(1+cash[:, None]))
    expected = np.expm1((premium*ks[:, :2]).sum(0) + deposit @ ks[:, 6:])
    close(ret, expected)
    close(effects.sum(), expected[0]-expected[1])


def native(path):
    lines = subprocess.check_output([ROOT/path], text=True).splitlines()
    return [list(map(float, line.split())) for line in lines]


def measure():
    n = 1 << 17
    i = np.arange(n)
    p, q = (1+2*(i % 2))/(2*n), np.full(n, 1/n)
    r, s = (i*17 % 127-63)/1024, (i*11 % 97-48)/1024
    multiplier = np.arange(3*n) % 13 + 1
    results = {"rust": native("target/release/examples/measure"),
               "clang": native("target/reference")}
    for name, dot in [("numpy", np.dot), ("scipy_blas", ddot)]:
        runs = []
        for _ in range(10):
            start = time.perf_counter_ns()
            a, b = dot(p, r), dot(q, s)
            dw, dr = p-q, r-s
            effects = np.column_stack((dw*(s-b), q*dr, dw*dr))
            ms = (time.perf_counter_ns()-start)/1e6
            runs.append([ms, float(effects.ravel() @ multiplier), float(a), float(b)])
            del effects, dw, dr
        results[name] = runs
    checksum = results["numpy"][0][1:]
    for name, runs in results.items():
        assert len(runs) == 10
        assert all(row[1:] == checksum and row[0] > 0 for row in runs), (name, runs)
    times = {name: [r[0] for r in runs[1:]] for name, runs in results.items()}
    med = {k: statistics.median(v) for k, v in times.items()}
    ratios = {k: v/med["rust"] for k, v in med.items()}
    data = dict(kernel="Brinson-Fachler", segments=n, warmups=1, runs=9,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                host=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__,
                rust=subprocess.check_output(["rustc", "-V"], text=True).strip(),
                clang=subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
                checksum=dict(zip(["weighted_effects", "portfolio", "benchmark"], checksum)),
                samples_ms=times, median_ms=med, rust_speedup=ratios)
    (ROOT/"benchmarks/results.json").write_text(json.dumps(data, indent=2)+"\n")
    readme = ROOT/"README.md"
    before, rest = readme.read_text().split("<!-- timing -->")
    _, after = rest.split("<!-- end timing -->")
    table = ["| Implementation | Median ms | Reference time / Rust time |",
             "|---|---:|---:|"]
    for key, label in [("rust", "Rust release"), ("clang", "Clang -O3"),
                       ("numpy", "Python / NumPy"), ("scipy_blas", "Python / SciPy BLAS")]:
        table.append(f"| {label} | {med[key]:.6f} | {ratios[key]:.3f}× |")
    table.extend(["", f"All runs matched exactly. Weighted effect checksum `{checksum[0]}`."])
    readme.write_text(before+"<!-- timing -->\n"+"\n".join(table)+"\n<!-- end timing -->"+after)
    print(med, ratios, checksum)


if __name__ == "__main__":
    parity()
    measure()
