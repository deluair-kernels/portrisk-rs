"""Reconstruct the pinned local inputs from Kenneth French's CSV archives."""

import csv
import gzip
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def panel(name, start, end):
    archive = ROOT / "target" / (name + ".zip")
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True)
        with urlopen(BASE + name + "_CSV.zip", timeout=30) as response:
            archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as z:
        lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
    rows = csv.reader(lines)
    header = next(row for row in rows if row and row[0] == "" and len(row) > 1)
    result = {}
    for row in rows:
        if not row or not row[0].strip().isdigit():
            break
        date = int(row[0])
        if start <= date <= end:
            result[date] = list(map(float, row[1:]))
    return ["date", *(s.strip() for s in header[1:])], result


def encode(header, rows, daily=False):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header)
    for date, values in rows.items():
        writer.writerow([date, *(f"{v / 100:.8f}" if daily else f"{v:.6f}" for v in values)])
    return text.getvalue().encode()


def build():
    daily = panel("49_Industry_Portfolios_daily", 20000103, 20261030)
    monthly = panel("49_Industry_Portfolios", 196907, 202610)
    _, three = panel("F-F_Research_Data_Factors", 196307, 202610)
    _, five = panel("F-F_Research_Data_5_Factors_2x3", 196307, 202610)
    _, mom = panel("F-F_Momentum_Factor", 196307, 202610)
    factors = {
        t: [three[t][0], f[0], three[t][1], f[1], *f[2:5], mom[t][0], f[5]] for t, f in five.items()
    }
    names = ["date", "Mkt-RF_3F", "Mkt-RF_5F", "SMB_3F", "SMB_5F", "HML", "RMW", "CMA", "Mom", "RF"]
    return {
        "ff49_daily_2000_2026.csv": encode(*daily, daily=True),
        "portfolios_49_industry_monthly.csv": encode(*monthly),
        "ff6_factors_monthly.csv": encode(names, factors),
    }


def validate(name, raw):
    digest = hashlib.sha256(raw).hexdigest()
    manifest = (ROOT / "data/MANIFEST.md").read_text()
    if not any(f"`{name}`" in line and digest in line for line in manifest.splitlines()):
        raise ValueError(f"{name}: unexpected SHA-256 {digest}. Supply the pinned vintage.")
    return digest


if __name__ == "__main__":
    files = build()
    for name, raw in files.items():
        print(name, validate(name, raw))
    for name, raw in files.items():
        path = ROOT / "data" / name
        if "daily" in name:
            path = path.with_suffix(".csv.gz")
            raw = gzip.compress(raw, mtime=0)
        if not path.exists():
            path.write_bytes(raw)
