"""Run one 32-bead i-PI architecture matrix sequentially on a GPU."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import monotonic
import shutil
import subprocess
import sys
import tempfile
import traceback

import numpy as np
from architecture_models import PRESETS, digest

HERE = Path(__file__).resolve().parent
MODES = ("nvt", "npt", "trpmd")
BEADS = 32
FIELDS = ("energy", "forces", "virial")
# Absolute errors in eV/atom, eV/angstrom, eV/angstrom^3.
ATOL = (1e-6, 8e-5, 5e-7)
RTOL = (0, 1e-4, 1e-4)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def coverage(matrix):
    for key, shape in PRESETS.items():
        spec = matrix[key]
        if (
            tuple(spec["shape"]) != shape
            or spec.get("method", "foundation") != "foundation"
        ):
            raise ValueError(f"{key} must exercise the {shape} Foundation preset")
    custom = [
        cfg for k, cfg in matrix.items() if k not in PRESETS or cfg.get("fixture")
    ]
    if not {64, 96, 128, 256} <= {s["shape"][0] for s in custom}:
        raise ValueError("Missing custom widths")
    if not any(c.get("method") == "port" for c in custom):
        raise ValueError("Missing generic backend")
    if not any(c.get("checkpoint") for c in custom):
        raise ValueError("Supply at least one trained custom checkpoint")


def compare(prediction, reference, cell, natoms):
    """Retain maxima and failing component counts, even when a gate fails."""
    volume = abs(np.linalg.det(cell))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Invalid cell")
    maxima, counts = [], []
    for i, key in enumerate(FIELDS):
        a, b = (np.asarray(v[key]) for v in (prediction, reference))
        expected = ((BEADS,), (BEADS, natoms, 3), (BEADS, 3, 3))[i]
        if a.shape != expected or b.shape != expected:
            raise ValueError(f"{key}: expected {expected}, got {a.shape}, {b.shape}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Nonfinite {key}")
        if key == "virial":
            # i-PI retains only the upper triangle of the potential virial.
            a, b = -np.triu(a) / volume, -np.triu(b) / volume
        diff = abs(a - b)
        if key == "energy":
            diff /= natoms
        maxima.append(float(diff.max()))
        bad = diff >= ATOL[i] if i == 0 else diff > ATOL[i] + RTOL[i] * abs(b)
        counts.append(int(np.count_nonzero(bad)))
    return dict(maxima=maxima, violations=counts)


def replay(provider, frame, batch):
    """Call the opposite path at every final bead's exact position."""
    from driver import ANG, HA

    x = frame["x"] * ANG
    h = frame["cell"].T * ANG
    if batch == 1:
        replies = [provider(h, pos) for pos in x]
    else:
        replies = provider(np.repeat(h[None], BEADS, axis=0), x)
    e, f, w, _ = zip(*replies, strict=True)
    return dict(
        energy=np.asarray(e) / HA,
        forces=np.asarray(f) * ANG / HA,
        virial=np.asarray(w) / HA,
    )


def check_timing(t, mode, batch, method):
    expect = dict(
        mode=mode,
        batch=batch,
        method=method,
        potential="mace",
        beads=BEADS,
        fallbacks=0,
        atoms=384,
    )
    for k, v in expect.items():
        if t[k] != v:
            raise ValueError(f"{k}: {t[k]} != {v}")
    count = (t["steps"] + t["warmup"] + 2) * BEADS // batch
    if t["sizes"] != {str(batch): count}:
        raise ValueError(f"Unexpected i-PI calls {t['sizes']}")
    if t["pile_lambda"] != (0.5 if mode == "trpmd" else 1.0) or (
        (t["centroid_T"] == 1 and t["centroid_S"] == 0) != (mode == "trpmd")
    ):
        raise ValueError("Wrong thermostat")
    times = np.asarray(t["times_ms"])
    if times.shape != (t["steps"],) or not np.isfinite(times).all() or times.min() <= 0:
        raise ValueError("Invalid timings")
    np.testing.assert_allclose(t["ms_step"], times.mean(), rtol=1e-12)
    np.testing.assert_allclose(t["ps_day"], 21600 / times.mean(), rtol=1e-12)


def check_pair(provider, folder, mode):
    scalar, batched = [folder / f"{mode}-{b}" for b in (1, BEADS)]
    a, b = [load(p / "timing.json") for p in (scalar, batched)]
    check_timing(a, mode, 1, provider.method)
    check_timing(b, mode, BEADS, provider.method)
    if any(a[k] != b[k] for k in ("job", "steps", "warmup")):
        raise ValueError("Different timing protocols")
    with np.load(scalar / "initial.npz") as x, np.load(batched / "initial.npz") as y:
        for key in ("x", "cell", "p", "m"):
            np.testing.assert_allclose(
                x[key], y[key], atol=1e-10, rtol=1e-10, equal_nan=False
            )
        if mode == "trpmd":
            with np.load(folder / "nvt-1/evolved.npz") as restart:
                for key in ("x", "cell", "p", "m"):
                    np.testing.assert_allclose(
                        x[key], restart[key], atol=1e-8, rtol=1e-7, equal_nan=False
                    )
    errors = {}
    for p, batch in [(scalar, BEADS), (batched, 1)]:
        with np.load(p / "evolved.npz") as frame:
            if not np.any(np.ptp(frame["x"], axis=0) > 1e-6):
                raise ValueError("Identical beads")
            result = replay(provider, frame, batch)
            pred, ref = (frame, result) if batch == 1 else (result, frame)
            errors[p.name] = compare(pred, ref, frame["cell"], a["atoms"])
    return dict(
        mode=mode,
        scalar_ms=a["ms_step"],
        batch_ms=b["ms_step"],
        scalar_ps_day=a["ps_day"],
        batch_ps_day=b["ps_day"],
        speedup=a["ms_step"] / b["ms_step"],
        errors=errors,
        passed=not any(sum(e["violations"]) for e in errors.values()),
    )


def run_case(
    a, model, method, structure, folder, mode, batch, *, walls=None, pressure_bar=None
):
    dest = folder / f"{mode}-{batch}"
    dest.mkdir()
    cmd = [
        sys.executable,
        str(HERE / "run.py"),
        "--mode",
        mode,
        "--method",
        method,
        "--mace",
        str(model),
        "--batch",
        str(batch),
        "--beads",
        str(BEADS),
        "--warmup",
        str(a.warmup),
        "--steps",
        str(a.steps),
        "--record",
    ]
    if a.inputs is not None:
        cmd.extend(["--inputs", str(a.inputs), "--state", "associated"])
    if pressure_bar is not None:
        cmd.extend(["--pressure-bar", str(pressure_bar)])
    if walls is not None:
        cmd.extend(["--walls", str(walls)])
        if a.inputs is None:
            cmd.extend(["--wall-interpolation", "spline"])
    if structure:
        cmd.extend(["--structure", str(structure)])
    if mode == "trpmd":
        cmd.extend(["--restart", str(folder / "nvt-1/RESTART")])
    print(folder.name, mode, batch, flush=True)
    with tempfile.TemporaryDirectory() as tmp, (dest / "log").open("w") as log:
        # i-PI may keep waiting if the force-field thread raises. Preserve
        # its traceback and avoid holding a GPU until the process timeout.
        with subprocess.Popen(
            cmd, cwd=tmp, stdout=log, stderr=subprocess.STDOUT
        ) as proc:
            deadline = monotonic() + 300
            try:
                while True:
                    try:
                        code = proc.wait(timeout=1)
                        if code:
                            raise subprocess.CalledProcessError(code, cmd)
                        break
                    except subprocess.TimeoutExpired:
                        if "Exception in thread poll_" in (dest / "log").read_text(
                            errors="replace"
                        ):
                            raise RuntimeError(f"Force thread failed in {dest}")
                        if monotonic() > deadline:
                            raise subprocess.TimeoutExpired(cmd, 300)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        files = ["input.xml", "initial.npz", "evolved.npz", "timing.json"]
        if mode == "npt-xy":
            files.extend(["lateral.csv", "RESTART"])
        if mode == "nvt" and batch == 1:
            files.append("RESTART")
        for filename in files:
            shutil.copyfile(Path(tmp) / filename, dest / filename)


def one_model(a, name, spec):
    folder = a.output / name
    folder.mkdir()
    src = a.exports / name
    info = load(src / "info.json")
    model = src / "model.json"
    if (
        info["request"]["config"] != spec
        or info["shape"] != spec["shape"]
        or info["model_sha256"] != digest(model)
        or info["method"] != spec.get("method", "foundation")
    ):
        raise ValueError(f"{name}: mismatched export or metadata")
    save(folder / "info.json", info)
    structure = src / "probe.xyz" if spec.get("fixture") else None
    template = structure or a.inputs / "associated/y_1.0/initial.xyz"
    save(
        folder / "inputs.json",
        dict(
            template=digest(template),
            xml=digest(a.inputs / "associated/y_1.0/input.xml"),
        ),
    )
    for mode in MODES:
        try:
            order = (1, BEADS) if mode != "npt" else (BEADS, 1)
            for batch in order:
                run_case(a, model, info["method"], structure, folder, mode, batch)
        except Exception:
            traceback.print_exc()
            if mode == "nvt" and not (folder / "nvt-1/RESTART").is_file():
                return
    from driver import SymmetrixBeads

    provider = SymmetrixBeads(mace=model, template=template, method=info["method"])
    for mode in MODES:
        try:
            result = check_pair(provider, folder, mode)
            save(folder / f"{mode}.json", result)
            print(name, result, flush=True)
        except Exception:
            traceback.print_exc()


def summarize(output, matrix):
    rows = []
    for name in matrix:
        for mode in MODES:
            path = output / name / f"{mode}.json"
            row = dict(model=name, mode=mode, status="INCOMPLETE")
            if path.exists():
                result = load(path)
                row["status"] = "PASS" if result["passed"] else "FAIL"
                for key in (
                    "scalar_ms",
                    "batch_ms",
                    "speedup",
                    "scalar_ps_day",
                    "batch_ps_day",
                ):
                    row[key] = result[key]
                maxima = [e["maxima"] for e in result["errors"].values()]
                row.update(
                    zip(
                        ("energy", "force", "stress"),
                        np.max(maxima, axis=0),
                        strict=True,
                    )
                )
            rows.append(row)
    keys = (
        "model",
        "mode",
        "status",
        "scalar_ms",
        "batch_ms",
        "speedup",
        "scalar_ps_day",
        "batch_ps_day",
        "energy",
        "force",
        "stress",
    )
    tmp = output / "results.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output / "results.csv")
    return all(r["status"] == "PASS" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "exports", "inputs", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument(
        "--retry",
        type=Path,
        help="Reuse completed model directories from a previous identical run",
    )
    a = parser.parse_args()
    a.inputs, a.exports, a.output = (
        p.resolve() for p in (a.inputs, a.exports, a.output)
    )
    matrix = load(a.config)
    coverage(matrix)
    if a.worker:
        one_model(a, a.worker, matrix[a.worker])
        return
    if not __debug__:
        parser.error("run.py needs Python assertions enabled")
    a.output.mkdir(parents=True)
    meta = dict(
        matrix=matrix,
        steps=a.steps,
        warmup=a.warmup,
        inputs=str(a.inputs),
        dtype="float32",
        beads=BEADS,
        scripts={
            p.name: digest(p)
            for p in (
                HERE / "run.py",
                HERE / "driver.py",
                Path(__file__),
                HERE / "architecture_models.py",
            )
        },
    )
    save(a.output / "manifest.json", meta)
    if a.retry and load(a.retry / "manifest.json") != meta:
        parser.error("Changed campaign. Run without --retry.")
    for name in matrix:
        print("Starting", name, flush=True)
        prev = a.retry.resolve() / name if a.retry else None
        if prev and all(
            (prev / f"{m}.json").exists() and load(prev / f"{m}.json")["passed"]
            for m in MODES
        ):
            if (
                load(prev / "info.json") == load(a.exports / name / "info.json")
                and digest(a.exports / name / "model.json")
                == load(prev / "info.json")["model_sha256"]
            ):
                (a.output / name).symlink_to(prev, target_is_directory=True)
                summarize(a.output, matrix)
                continue
        with (a.output / f"{name}.log").open("w") as stream:
            # Release all CUDA and Kokkos state between architectures.
            subprocess.run(
                [sys.executable, *sys.argv, "--worker", name],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                check=False,
            )
        summarize(a.output, matrix)
    if not summarize(a.output, matrix):
        raise SystemExit(
            "Failed or incomplete comparisons. Inspect results.csv and the per-model logs."
        )


if __name__ == "__main__":
    main()
