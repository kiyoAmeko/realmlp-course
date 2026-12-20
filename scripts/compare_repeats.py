"""Quantify replication differences against saved primary predictions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from realmlp_course.audit import locate, receipt
from realmlp_course.study import CONFIG, design, read


def main() -> None:
    """Verify input row identity, then compare labels and probabilities."""
    cli = ArgumentParser()
    cli.add_argument("--reference", type=Path, default=Path("results"))
    cli.add_argument("--repeat", type=Path, default=Path("work/check"))
    cli.add_argument("--write", type=Path, default=Path("work/repeat.csv"))
    opt = cli.parse_args()
    rows = []
    for r in design(read(CONFIG)):
        if r.phase not in ("E1", "E2") or r.split:
            continue
        a, b = (receipt(locate(p, r))[0] for p in [opt.reference, opt.repeat])
        if read(a / "indices.json") != read(b / "indices.json"):
            raise ValueError("Mismatched split")
        ref, test = (pd.read_csv(p / "predictions.csv") for p in [a, b])
        np.testing.assert_array_equal(
            ref[["row", "truth"]], test[["row", "truth"]]
        )
        prob = [k for k in ref if k.startswith("p") and k != "pred"]
        rows.append(
            dict(
                id=r.name,
                test_rows=len(ref),
                disagree=int((ref.pred != test.pred).sum()),
                max_abs_probability=float(
                    (ref[prob] - test[prob]).abs().max().max()
                ),
                error_ref=(ref.truth != ref.pred).mean(),
                error_new=(test.truth != test.pred).mean(),
            )
        )
    opt.write.parent.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(opt.write, index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
