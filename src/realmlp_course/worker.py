"""Run exactly one isolated CPU experiment in a fresh interpreter."""

import random
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import psutil
import pytabkit
import torch

from .data import load, partition
from .metrics import scores
from .study import CONFIG, Run, design, read, sha, write


def classifier(r: Run, cfg: dict, dest: Path) -> object:
    """Construct one official estimator. The test set is never passed."""
    spec = cfg["models"][r.model]
    kw = dict(
        spec["args"],
        device="cpu",
        n_threads=cfg["threads"],
        random_state=r.seed,
        n_cv=1,
        n_refit=0,
    )
    if r.model == "real":
        kw.update(use_ls=r.eps > 0, ls_eps=r.eps)
    if r.model == "mlp":
        kw.update(tmp_folder=str(dest / "scratch"))
    if r.phase == "E0":
        kw.update(cfg["smoke"][r.model])
    if r.model == "mlp" and r.data == "mfeat":
        from .strict import NumericMLP

        return NumericMLP(**kw)
    return getattr(pytabkit, spec["class"])(**kw)


def selection(est: object, key: str, dest: Path) -> dict:
    """Inspect the selected epoch or tree count and save available history."""
    alg = est.alg_interface_
    params = alg.fit_params[0]
    if key == "real":
        return dict(
            selected=int(params["stop_epoch"]),
            steps=int(alg.trainer.current_epoch),
        )
    model = alg.sub_split_interfaces[0].model
    if key == "cat":
        trace = pd.DataFrame(model.get_evals_result()["validation"])
        chosen = int(params["n_estimators"])
    else:
        trace = pd.DataFrame(
            [
                {k: v for k, v in row.items() if k not in ("batches",)}
                for row in model.history
            ]
        )
        chosen = int(trace["valid_acc"].argmax()) + 1
    trace.to_csv(dest / "history.csv", index=False)
    return dict(selected=chosen, steps=len(trace))


def execute(run: Run, dest: Path, save: bool) -> None:
    """Train and store predictions, resources and a verifiable receipt."""
    cfg = read(CONFIG)
    if version("pytabkit") != cfg["pytabkit"]:
        raise ValueError("Expected PyTabKit " + cfg["pytabkit"])
    torch.set_num_threads(cfg["threads"])
    random.seed(run.seed)
    np.random.seed(run.seed)
    torch.manual_seed(run.seed)
    meta = cfg["data"][run.data]
    x, y = load(meta)
    idx = partition(x, y, run, cfg["subsample_seed"])
    write(dest / "indices.json", idx)
    a, b, t = (idx[k] for k in ["train", "validation", "test"])
    if "codes" in meta:
        for j, codes in enumerate(meta["codes"]):
            if len(np.unique(x[a, j])) != len(codes):
                raise ValueError("Categorical level not covered by train")
    est = classifier(run, cfg, dest)
    setup = dict(
        run=asdict(run),
        input_sha256=meta["sha256"],
        resolved=est.get_config(),
        sub_seed=int(np.random.RandomState(run.seed).randint(0, 2**31 - 1)),
        study_sha256=sha(CONFIG),
        indices_sha256=sha(dest / "indices.json"),
    )
    write(dest / "config.json", setup)
    print(
        "start",
        run.name,
        datetime.now(UTC).isoformat(),
        len(a),
        len(b),
        len(t),
        flush=True,
    )
    base = psutil.Process().memory_info().rss
    tic = time.perf_counter()
    est.fit(
        x[a],
        y[a],
        X_val=x[b],
        y_val=y[b],
        cat_indicator=["codes" in meta] * x.shape[1],
    )
    elapsed = time.perf_counter() - tic
    selected = selection(est, run.model, dest)
    k = len(meta["classes"])
    np.testing.assert_array_equal(est.classes_, np.arange(k))
    val = est.predict_proba(x[b])
    start = time.perf_counter()
    prob = est.predict_proba(x[t])
    inference = time.perf_counter() - start
    np.testing.assert_allclose(prob.sum(axis=1), 1, atol=2e-6)
    result = scores(y[t], prob.argmax(1), k)
    for name, ids, arr in [("validation", b, val), ("predictions", t, prob)]:
        table = pd.DataFrame(dict(row=ids, truth=y[ids], pred=arr.argmax(1)))
        for j in range(k):
            table[f"p{j}"] = arr[:, j]
        table.to_csv(dest / f"{name}.csv", index=False)
    result.update(
        selected,
        fit_s=elapsed,
        predict_s=inference,
        rss_before_mib=base / 2**20,
        val_error=float(np.mean(val.argmax(1) != y[b])),
        prediction_sha256=sha(dest / "predictions.csv"),
    )
    if save:
        file = dest / "model.pkl"
        file.write_bytes(cloudpickle.dumps(est))
        restored = cloudpickle.loads(file.read_bytes()).predict_proba(x[t])
        np.testing.assert_allclose(restored, prob, atol=2e-6)
        np.testing.assert_array_equal(restored.argmax(1), prob.argmax(1))
        result["checkpoint_sha256"] = sha(file)
    print(
        "complete", run.name, datetime.now(UTC).isoformat(), result, flush=True
    )
    write(dest / "metrics.json", result)


if __name__ == "__main__":
    job = next(r for r in design(read(CONFIG)) if r.name == sys.argv[1])
    execute(job, Path(sys.argv[2]), sys.argv[3] == "save")
