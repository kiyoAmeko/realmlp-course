"""Reproducible batch scheduling and out-of-process memory sampling."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import psutil

from .study import CONFIG, ROOT, Run, design, read, sha, write


def train(r: Run, out: Path, workers: int, save_all: bool = False) -> bool:
    """Never overwrite a failed attempt. Resume only matching results."""
    root = out / "raw" / r.name
    if (root / "done.json").exists():
        receipt = read(root / "done.json")
        dest = root / receipt["attempt"]
        if sha(CONFIG) != receipt["study"] or any(
            sha(dest / f) != v for f, v in receipt["files"].items()
        ):
            raise ValueError("Existing result mismatch " + r.name)
        return True
    i = len(list(root.glob("try_*"))) + 1
    dest = root / f"try_{i:02d}"
    dest.mkdir(parents=True)
    save = (
        save_all
        or r.phase == "E0"
        or (r.split == 0 and r.phase in ("E1", "E2"))
    )
    args = [
        sys.executable,
        "-u",
        "-m",
        "realmlp_course.worker",
        r.name,
        str(dest),
        "save" if save else "skip",
    ]
    env = os.environ.copy()
    for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
        env[name + "_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = "src"
    rec = dict(
        id=r.name,
        attempt=dest.name,
        study=sha(CONFIG),
        workers=workers,
        start=datetime.now(UTC).isoformat(),
        command=["python", *args[1:]],
    )
    write(dest / "invocation.json", rec)
    print("START", r.name, flush=True)
    t0 = time.monotonic()
    peak = 0
    with (dest / "train.log").open("wb") as log:
        with subprocess.Popen(
            args, stdout=log, stderr=subprocess.STDOUT, env=env
        ) as proc:
            ps = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    peak = max(peak, ps.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.05)
            code = proc.wait()
    log = dest / "train.log"
    s = log.read_text(encoding="utf-8", errors="replace")
    for p, alias in (
        (str(ROOT.parent), "<workspace>"),
        (sys.prefix, "<venv>"),
        (str(Path.home()), "<home>"),
    ):
        s = s.replace(p, alias)
    log.write_text(s, encoding="utf-8")
    rec.update(
        exit_code=code,
        wall_s=time.monotonic() - t0,
        peak_mib=peak / 2**20,
        end=datetime.now(UTC).isoformat(),
    )
    rec["files"] = {p.name: sha(p) for p in dest.iterdir() if p.is_file()}
    ok = code == 0 and (dest / "metrics.json").exists()
    write(root / "done.json" if ok else dest / "failure.json", rec)
    print(
        "PASS" if ok else "FAIL",
        r.name,
        round(rec["wall_s"], 2),
        round(rec["peak_mib"]),
        flush=True,
    )
    return ok


def launch(
    runs: list[Run], out: Path, workers: int, save_all: bool = False
) -> None:
    """Use independent processes for each fit. Include package provenance."""
    if out.is_absolute() or ".." in out.parts or not runs:
        raise ValueError("Pass a relative path and a nonempty job list")
    out.mkdir(parents=True, exist_ok=True)
    import platform
    from importlib.metadata import distributions

    info = dict(
        cpu=platform.processor(),
        os=platform.platform(),
        python=platform.python_version(),
        logical_cores=psutil.cpu_count(),
        ram_mib=round(psutil.virtual_memory().total / 2**20),
        packages={d.name: d.version for d in distributions()},
        sources={
            f.name: sha(f)
            for f in (ROOT / "src/realmlp_course").glob("*.py")
            if f.name
            in [
                "study.py",
                "strict.py",
                "data.py",
                "worker.py",
                "batch.py",
                "metrics.py",
            ]
        },
    )
    if Path("/proc/cpuinfo").exists():
        info["cpu"] = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "CPU",
        )
    if Path(".git").exists():
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    if not (out / "environment.json").exists():
        write(out / "environment.json", info)
    elif any(
        read(out / "environment.json")[k] != info[k]
        for k in ("sources", "packages", "python")
    ):
        raise ValueError(
            "Changed source or runtime. Use a new output directory."
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = list(pool.map(lambda r: train(r, out, workers, save_all), runs))
    if not all(ok):
        raise SystemExit("Some fits failed, see train.log and failure.json")


if __name__ == "__main__":
    tasks = design(read(CONFIG))
    chosen = [r for r in tasks if r.phase in sys.argv[1].split(",")]
    chosen.sort(
        key=lambda r: (
            r.data != "mfeat",
            r.model != "cat",
            r.model != "real",
            r.phase,
            r.split,
        )
    )
    launch(chosen, Path(sys.argv[2]), int(sys.argv[3]))
