import pytest

from fraudguard.data import synthetic_transactions
from fraudguard.training import train


@pytest.fixture(scope="session")
def synth():
    return synthetic_transactions(n=4000, fraud_rate=0.04, seed=1)


@pytest.fixture(scope="session")
def bundle(tmp_path_factory, synth):
    d = tmp_path_factory.mktemp("model")
    path = d / "data.csv"
    synth.to_csv(path, index=False)
    return train(path, d / "model.joblib", reports_dir=d / "reports", fast=True, log=lambda *_: None)


@pytest.fixture()
def session_factory(tmp_path):
    from fraudguard.db import make_session_factory

    return make_session_factory(f"sqlite:///{tmp_path / 'test.db'}")
