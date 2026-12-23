import io

import numpy as np
import pandas as pd
import pytest

from fraudguard.config import SAMPLE_PATH
from fraudguard.data import DataValidationError, load_transactions, read_table, validate


def test_sample_file_is_real_subset_with_all_frauds():
    df = load_transactions(SAMPLE_PATH, require_label=True)
    assert len(df) == 10_492
    assert int(df["Class"].sum()) == 492
    assert df["Time"].is_monotonic_increasing


def test_missing_columns_named(synth):
    with pytest.raises(DataValidationError, match="V14"):
        validate(synth.drop(columns=["V14"]))


def test_non_numeric_rows_reported_with_line_numbers(synth):
    bad = synth.head(10).copy()
    bad["Amount"] = bad["Amount"].astype(object)
    bad.loc[3, "Amount"] = "abc"
    with pytest.raises(DataValidationError, match=r"first file rows: \[5\]"):
        validate(bad)


def test_negative_amount_rejected(synth):
    bad = synth.head(5).copy()
    bad.loc[0, "Amount"] = -1
    with pytest.raises(DataValidationError, match="negative"):
        validate(bad)


def test_label_must_be_binary(synth):
    bad = synth.head(5).copy()
    bad.loc[0, "Class"] = 2
    with pytest.raises(DataValidationError, match="only 0 and 1"):
        validate(bad)


def test_training_requires_label(synth):
    with pytest.raises(DataValidationError, match="Class"):
        validate(synth.drop(columns=["Class"]), require_label=True)


def test_empty_file_rejected():
    with pytest.raises(DataValidationError, match="no rows"):
        validate(pd.DataFrame())


def test_tx_id_added_when_missing(synth):
    out = validate(synth.drop(columns=["tx_id"]).head(3))
    assert out["tx_id"].tolist() == ["TX0000000", "TX0000001", "TX0000002"]


def test_reads_excel_upload(synth):
    buf = io.BytesIO()
    synth.head(20).to_excel(buf, index=False)
    buf.seek(0)
    buf.name = "upload.xlsx"
    df = validate(read_table(buf))
    assert len(df) == 20 and np.isclose(df["Amount"].sum(), synth.head(20)["Amount"].sum())
