"""Plan integrity, split reconstruction and leakage guards."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from realmlp_course.data import group_duplicates, load, partition
from realmlp_course.study import CONFIG, Run, design, read

CFG = read(CONFIG)


def test_registered_job_counts():
    jobs = design(CFG)
    assert Counter(r.phase for r in jobs) == dict(
        E0=6, E1=40, E2=20, E3=12, E5=54, D1=4
    )
    assert len({r.name for r in jobs}) == 136
    ref = read(CONFIG.with_name("plan.json"))
    assert [r.name for r in jobs] == [r["id"] for r in ref]


def test_no_repeated_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        design(dict(CFG, epsilon=[0, 0]))


def test_group_conflicting_labels():
    with pytest.raises(ValueError, match="conflicting"):
        group_duplicates(np.zeros((2, 3)), np.array([0, 1]), [np.arange(2)])


def test_invalid_fraction():
    with pytest.raises(ValueError):
        partition(
            np.eye(4), np.arange(4), Run("E5", "car", "real", 0, 42, 0), 100
        )


@pytest.mark.parametrize("data", ["car", "mfeat"])
def test_registered_partitions(data):
    meta = CFG["data"][data]
    x, y = load(meta)
    assert x.shape == (meta["n"], meta["p"])
    assert np.unique(y).size == len(meta["classes"])
    _, groups = np.unique(x, axis=0, return_inverse=True)
    for i, seed in enumerate(CFG["train_seeds"]):
        r = Run("E2", data, "real", i, seed)

        def get(run):
            return partition(x, y, run, CFG["subsample_seed"])

        ref = get(r)
        assert get(replace(r, model="cat", seed=101)) == ref
        tr, val, test = (ref[k] for k in ["train", "validation", "test"])
        assert list(map(len, [tr, val, test])) == (
            [1038, 345, 345] if data == "car" else [1200, 400, 400]
        )
        assert sorted(tr + val + test) == list(range(len(y)))
        assert set(groups[tr]).isdisjoint(groups[val + test])
        assert set(groups[val]).isdisjoint(groups[test])
        if data == "car":
            assert not ref["swaps"]
        last = set()
        for pct in [25, 50, 75, 100]:
            part = get(replace(r, pct=pct))
            subset = set(part["train"])
            assert last < subset <= set(tr)
            assert set(y[part["train"]]) == set(y)
            assert part["validation"] == val and part["test"] == test
            last = subset
