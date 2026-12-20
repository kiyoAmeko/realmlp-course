"""Catch metric, probability, missing-pair and data-integrity errors."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from realmlp_course.audit import check_prediction, receipt
from realmlp_course.metrics import scores
from realmlp_course.study import CONFIG, sha, write
from realmlp_course.summary import contrasts, describe


def test_metrics_by_hand():
    s = scores(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3)
    assert s["wrong"] == 1 and s["error"] == 0.25
    assert s["accuracy"] == 0.75
    assert s["recall"] == [1, 0.5, 1]
    assert s["macro_f1"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)


@pytest.mark.parametrize(
    ("y", "p"), [([], []), ([0], []), ([1], [2]), ([1], [-1]), ([1], [0.5])]
)
def test_bad_inputs(y, p):
    with pytest.raises(ValueError):
        scores(np.asarray(y), np.asarray(p), 2)


def test_absent_class():
    assert scores(np.array([1]), np.array([1]), 2)["macro_f1"] == 0.5


def test_pred_and_truth_order():
    f = pd.DataFrame(
        dict(
            row=[1, 0], truth=[1, 0], pred=[1, 0], p0=[0.1, 0.6], p1=[0.9, 0.4]
        )
    )
    y = np.arange(2)
    assert check_prediction(f, [1, 0], y, 2)["accuracy"] == 1
    with pytest.raises(AssertionError):
        check_prediction(f, [0, 1], y, 2)
    with pytest.raises(AssertionError):
        check_prediction(f.assign(pred=0), [1, 0], y, 2)
    with pytest.raises(ValueError):
        check_prediction(f.assign(p0=-0.5), [1, 0], y, 2)


def test_sample_sd_and_ci():
    s = describe(pd.Series([0, 0.01, 0.02]))
    assert s["sd"] == pytest.approx(1)
    assert s["mean"] == pytest.approx(1)
    assert s["half95"] == pytest.approx(2.484138, abs=1e-5)
    with pytest.raises(ValueError):
        describe(pd.Series([0.2]))


def test_pairing_requires_equal_digests():
    d = pd.DataFrame(
        [
            dict(
                data="car",
                split=s,
                seed=s,
                pct=100,
                index_sha=str(s),
                model=m,
                error=e,
            )
            for s in [0, 1]
            for m, e in [("cat", 0.04), ("real", 0.02), ("mlp", 0.01)]
        ]
    )
    _, p = contrasts(d)
    assert p.set_index("baseline").loc["cat", "wins"] == 2
    assert p.set_index("baseline").loc["mlp", "losses"] == 2
    d.loc[1, "index_sha"] = "incorrect"
    with pytest.raises(ValueError):
        contrasts(d)


def test_tampered_record(tmp_path: Path):
    path = tmp_path / "attempt" / "log"
    path.parent.mkdir()
    path.write_text("ok")
    write(
        tmp_path / "done.json",
        dict(
            attempt="attempt",
            exit_code=0,
            study=sha(CONFIG),
            id=tmp_path.name,
            files={"log": sha(path)},
        ),
    )
    receipt(tmp_path)
    path.write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        receipt(tmp_path)
