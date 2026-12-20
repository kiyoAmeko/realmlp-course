"""Model contracts and genuine end-to-end smoke test."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from realmlp_course.audit import check_prediction
from realmlp_course.strict import NumericMLP
from realmlp_course.study import CONFIG, Run, read
from realmlp_course.worker import classifier, execute


@pytest.mark.parametrize("eps", [0.0, 0.05, 0.1])
def test_only_smoothing_changes(eps, tmp_path: Path):
    cfg = classifier(
        Run("E3", "car", "real", 0, 42, eps=eps), read(CONFIG), tmp_path
    ).get_config()
    assert cfg["use_ls"] == (eps > 0)
    assert cfg["ls_eps"] == eps and cfg["n_epochs"] == 256
    assert cfg["lr"] == 0.04 and not cfg["use_early_stopping"]


def test_effective_catboost(tmp_path: Path):
    est = classifier(Run("E1", "car", "cat", 0, 42), read(CONFIG), tmp_path)
    assert est.get_config()["early_stopping_rounds"] == 300
    sub = est._create_alg_interface(1).sub_split_interfaces[0]
    effective = sub._preprocess_params(sub._get_params(), 4)
    assert effective["random_strength"] == 0 and effective["od_wait"] == 300


def test_validation_not_in_fit(monkeypatch):
    model = NumericMLP(random_state=42)
    x = np.arange(120, dtype="float32").reshape(60, 2)
    y = np.arange(60) % 2
    val = x + 1000
    from types import SimpleNamespace

    model.inner = SimpleNamespace(
        fit=lambda *args, **kw: None,
        classes_=np.arange(2),
        alg_interface_=None,
    )
    model.fit(x, y, X_val=val, y_val=y, cat_indicator=[False, False])
    assert model.transformer.normalizer_.quantiles_.max() < 200
    with pytest.raises(ValueError):
        model.fit(x, y, X_val=val, y_val=y, cat_indicator=[True, True])


def test_end_to_end_real_reload(tmp_path: Path):
    task = Run("E0", "car", "real", 99, 811, 25)
    execute(task, tmp_path, True)
    frame = pd.read_csv(tmp_path / "predictions.csv")
    idx = read(tmp_path / "indices.json")
    from realmlp_course.data import load

    _, y = load(read(CONFIG)["data"]["car"])
    metrics = check_prediction(frame, idx["test"], y, 4)
    assert metrics["wrong"] == read(tmp_path / "metrics.json")["wrong"]
    assert (tmp_path / "model.pkl").stat().st_size > 0
