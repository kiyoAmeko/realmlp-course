"""Exercise public commands with genuine inputs and ephemeral output."""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from realmlp_course.cli import main
from realmlp_course.data import source
from realmlp_course.study import CONFIG, read


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["realmlp-course", *args])
    main()


def test_cli_plan_and_cards(monkeypatch, capsys, tmp_path):
    invoke(monkeypatch, "plan")
    assert len(json.loads(capsys.readouterr().out)) == 136
    invoke(monkeypatch, "data", "--cards", str(tmp_path))
    assert read(tmp_path / "car.json")["classes"][0] == "unacc"
    assert len(read(tmp_path / "mfeat.json")["duplicate_groups"]) == 6


@pytest.mark.parametrize(
    "args",
    [
        ["audit", "--split", "55"],
        ["train", "--workers", "0"],
        ["train", "--out", "results"],
        ["evaluate"],
    ],
)
def test_refusal_to_modify_saved_evidence(monkeypatch, args):
    with pytest.raises(SystemExit):
        invoke(monkeypatch, *args)


def test_corrupt_download(tmp_path, monkeypatch):
    monkeypatch.setattr("realmlp_course.data.ROOT", tmp_path)
    d = read(CONFIG)["data"]["car"]
    with pytest.raises(FileNotFoundError):
        source(d)
    file = tmp_path / "data/cache/40975.arff"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="digest"):
        source(d)


def test_checkpoint_and_resume(monkeypatch, capsys):
    with tempfile.TemporaryDirectory(dir=".") as dest:
        out = Path(dest).resolve().relative_to(Path.cwd())
        job = "E0_car_cat_s99_r811_p025"
        args = ["--out", str(out), "--id", job]
        invoke(monkeypatch, "train", *args)
        invoke(monkeypatch, "train", *args)
        assert len(list((out / "raw" / job).glob("try_*"))) == 1
        invoke(monkeypatch, "audit", *args)
        assert "Verified" in capsys.readouterr().out
        invoke(monkeypatch, "evaluate", *args, "--trust-local")
        obj = json.loads(capsys.readouterr().out)
        assert obj[0]["max_abs"] < 3e-6
        assert obj[0]["catboost_effective"]["random_strength"] == 0


@pytest.mark.skipif(
    not Path("results/tables/audit.json").exists(),
    reason="Full evidence bundle is optional in source-only CI",
)
def test_archive_regenerates_report(tmp_path, monkeypatch):
    # Work on a copy. Never replace the tested reference archive.
    for part in ["raw", "strict"]:
        shutil.copytree(Path("results") / part, tmp_path / part)
    invoke(monkeypatch, "report", "--out", str(tmp_path))
    for table in [
        "main",
        "extension",
        "ablation",
        "paired_main",
        "hypotheses",
    ]:
        a = pd.read_csv(tmp_path / "tables" / f"{table}.csv")
        b = pd.read_csv(Path("results/tables") / f"{table}.csv")
        pd.testing.assert_frame_equal(a, b)
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 6
