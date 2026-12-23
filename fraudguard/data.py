"""Loading, validation, download and sampling of transaction data."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_SHA256, DATA_URL, RAW_FEATURES, TARGET


class DataValidationError(ValueError):
    """Raised when an input file does not match the expected transaction schema."""


def read_table(source) -> pd.DataFrame:
    """Read a CSV or Excel file from a path or an uploaded file-like object."""
    name = str(getattr(source, "name", source)).lower()
    try:
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(source)
        return pd.read_csv(source)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise DataValidationError(f"Could not read the file: {exc}") from exc


def validate(df: pd.DataFrame, require_label: bool = False) -> pd.DataFrame:
    """Check columns and values, return a clean copy with numeric types.

    Raises DataValidationError with a message that says exactly what is wrong.
    """
    if df is None or len(df) == 0:
        raise DataValidationError("The file has no rows.")
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        shown = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
        raise DataValidationError(f"Missing required columns: {shown}")
    if require_label and TARGET not in df.columns:
        raise DataValidationError(f"Training data needs a '{TARGET}' column (0 = genuine, 1 = fraud).")

    keep = RAW_FEATURES + ([TARGET] if TARGET in df.columns else [])
    extra = [c for c in ("tx_id",) if c in df.columns]
    out = df[extra + keep].copy()
    for col in keep:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    bad = out[keep].isna().any(axis=1)
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy())[:5] + 2).tolist()  # +2: header + 1-based
        raise DataValidationError(
            f"{int(bad.sum())} row(s) have empty or non-numeric values (first file rows: {rows})."
        )
    if (out["Amount"] < 0).any():
        raise DataValidationError("Amount cannot be negative.")
    if (out["Time"] < 0).any():
        raise DataValidationError("Time cannot be negative.")
    if TARGET in out.columns:
        labels = set(out[TARGET].unique().tolist())
        if not labels <= {0, 1}:
            raise DataValidationError(f"'{TARGET}' must contain only 0 and 1, found {sorted(labels)}.")
        out[TARGET] = out[TARGET].astype(int)
    if "tx_id" not in out.columns:
        out.insert(0, "tx_id", [f"TX{i:07d}" for i in range(len(out))])
    out["tx_id"] = out["tx_id"].astype(str)
    return out.reset_index(drop=True)


def load_transactions(source, require_label: bool = False) -> pd.DataFrame:
    return validate(read_table(source), require_label=require_label)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(dest: Path, url: str = DATA_URL, expected_sha256: str = DATA_SHA256) -> Path:
    """Download the full public dataset (about 150 MB) and verify its checksum."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:  # noqa: S310
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    got = sha256_of(tmp)
    if got != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise DataValidationError(f"Checksum mismatch: expected {expected_sha256}, got {got}.")
    tmp.replace(dest)
    return dest


def make_demo_sample(full: pd.DataFrame, n_genuine: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Real rows for the demo: every fraud case plus a random set of genuine ones.

    The fraud share of this sample (about 4.7%) is much higher than in reality
    (0.17%). It exists so the app and CI run fast; reported metrics come from
    the full dataset.
    """
    fraud = full[full[TARGET] == 1]
    genuine = full[full[TARGET] == 0].sample(n=n_genuine, random_state=seed)
    out = pd.concat([fraud, genuine]).sort_values("Time", kind="stable").reset_index(drop=True)
    out.insert(0, "tx_id", [f"ULB{i:06d}" for i in out.index])
    return out


def synthetic_transactions(n: int = 3000, fraud_rate: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Small SYNTHETIC dataset with the same schema, used only by unit tests.

    Fraud rows are shifted on a few components so models have a signal to learn.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(2, int(n * fraud_rate))
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_fraud, replace=False)] = 1
    v = rng.normal(0, 1, size=(n, 28))
    v[y == 1, 13] -= 4.0  # V14
    v[y == 1, 11] -= 3.0  # V12
    v[y == 1, 3] += 2.5  # V4
    amount = np.round(rng.lognormal(3.2, 1.1, n), 2)
    amount[y == 1] = np.round(rng.lognormal(4.0, 1.4, n_fraud), 2)
    time = np.sort(rng.uniform(0, 172_800, n)).round()
    df = pd.DataFrame(v, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df[TARGET] = y
    df.insert(0, "tx_id", [f"SYN{i:06d}" for i in range(n)])
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
