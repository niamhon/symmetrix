"""Lightweight guard tests and opt-in acceptance of the full i-PI matrix."""

import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from architecture_models import PRESETS, shape
from architecture_suite import BEADS, MODES, check_timing, compare, coverage, load


def test_native_preset_coverage():
    header = (
        Path(__file__).resolve().parents[3]
        / "libsymmetrix/source/mace_foundation_tables.hpp"
    )
    aliases = header.read_text().split("using Presets = ", 1)[1].split(";", 1)[0]
    triples = []
    for args in re.findall(r"Shape<([^>]+)>", aliases):
        vals = args.split(",")
        triples.append(
            (int(vals[0]), int(vals[1]), int(vals[2] if len(vals) > 2 else vals[0]))
        )
    assert sorted(triples) == sorted(PRESETS.values())


def test_example_matrix():
    config = load(Path(__file__).with_name("architecture_matrix.json"))
    coverage(config)
    assert all(config[name].get("checkpoint") for name in PRESETS)
    with pytest.raises(ValueError):
        coverage(dict(config, **{"off-large": dict(shape=[128, 2, 128])}))
    with pytest.raises(ValueError):
        coverage({name: config[name] for name in PRESETS})


def test_node_width_selects_distinct_kernel():
    data = dict(format_version=3, l_max=3, L_max=1, num_channels=128)
    assert shape(data) == PRESETS["mp-medium"]
    assert shape(dict(data, num_channels_node=512)) == PRESETS["mh-1"]
    with pytest.raises(ValueError):
        shape(dict(data, l_max=2))


def test_component_gates():
    empty = dict(
        energy=np.zeros(BEADS),
        forces=np.zeros((BEADS, 2, 3)),
        virial=np.zeros((BEADS, 3, 3)),
    )
    altered = {k: v.copy() for k, v in empty.items()}
    altered["virial"][0, 2, 0] = 1.0
    cell = np.eye(3) * 10
    assert compare(altered, empty, cell, 2)["violations"] == [0, 0, 0]
    altered["energy"][3] = 2.1e-6
    altered["forces"][6, 1, 1] = 8.1e-5
    altered["virial"][17, 1, 2] = 5.1e-4
    assert compare(altered, empty, cell, 2)["violations"] == [1, 1, 1]
    altered["forces"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(altered, empty, cell, 2)


def test_partial_batch_rejected():
    sample = dict(
        mode="trpmd",
        method="foundation",
        potential="mace",
        atoms=384,
        steps=3,
        warmup=1,
        sizes={"32": 6},
        beads=32,
        batch=32,
        centroid_T=1,
        centroid_S=0,
        pile_lambda=0.5,
        times_ms=[9.0, 10.0, 11.0],
        ms_step=10,
        ps_day=2160,
        fallbacks=0,
    )
    check_timing(sample, "trpmd", 32, "foundation")
    for failure in [dict(sizes={"16": 12}), dict(fallbacks=1), dict(centroid_T=0.9)]:
        with pytest.raises(ValueError):
            check_timing(dict(sample, **failure), "trpmd", 32, "foundation")


def check_protocol(root, mode):
    """Match the actual i-PI inputs, allowing only the call size to change."""
    xml = []
    for size in (1, BEADS):
        config = ET.parse(root / f"{mode}-{size}/input.xml").getroot()
        force = config.find("ffdirect")
        assert force.findtext("pes") == "custom"
        assert int(force.findtext("batch_size")) == size
        force.remove(force.find("batch_size"))
        assert config.find("ffplumed") is None
        system = config.find("system")
        assert int(system.find("initialize").get("nbeads")) == BEADS
        temperature = system.find("ensemble/temperature")
        assert temperature.get("units") == "kelvin" and float(temperature.text) == 300
        dyn = system.find("motion/dynamics")
        dt = dyn.find("timestep")
        assert dt.get("units") == "femtosecond" and float(dt.text) == 0.25
        assert dyn.find("thermostat").get("mode") == "pile_l"
        assert dyn.get("mode") == ("npt" if mode == "npt" else "nvt")
        if mode == "npt":
            pressure = system.find("ensemble/pressure")
            assert pressure.get("units") == "bar" and float(pressure.text) == 1
            assert dyn.find("barostat").get("mode") == "isotropic"
        else:
            assert dyn.find("barostat") is None
        assert (system.find("initialize/file").get("mode") == "chk") == (
            mode == "trpmd"
        )
        xml.append(ET.tostring(config))
    assert xml[0] == xml[1]


ROOT = os.getenv("MACE_BEAD_RESULTS")
SPEC = load(Path(ROOT) / "manifest.json") if ROOT else {}


@pytest.mark.skipif(
    not ROOT, reason="Set MACE_BEAD_RESULTS to a completed architecture suite output"
)
@pytest.mark.parametrize("name", sorted(SPEC.get("matrix", {})) or [None])
@pytest.mark.parametrize("mode", MODES)
def test_architecture_result(name, mode):
    coverage(SPEC["matrix"])
    root = Path(ROOT) / name
    check_protocol(root, mode)
    info = load(root / "info.json")
    assert info["request"]["config"] == SPEC["matrix"][name]
    assert info["shape"] == SPEC["matrix"][name]["shape"]
    r = load(root / f"{mode}.json")
    assert r["mode"] == mode
    assert set(r["errors"]) == {f"{mode}-1", f"{mode}-32"}
    for size, key in [(1, "scalar_ms"), (BEADS, "batch_ms")]:
        t = load(root / f"{mode}-{size}/timing.json")
        check_timing(t, mode, size, info["method"])
        assert (t["steps"], t["warmup"]) == (SPEC["steps"], SPEC["warmup"])
        assert r[key] == t["ms_step"]
        assert r["errors"][f"{mode}-{size}"]["violations"] == [0, 0, 0]
    assert r["passed"] and r["speedup"] == pytest.approx(r["scalar_ms"] / r["batch_ms"])


@pytest.mark.parametrize("species", [[1, 8], [1, 6, 8]])
def test_probe_geometry(tmp_path, species):
    from ase.io import read
    from architecture_models import probe_box

    path = tmp_path / "probe.xyz"
    probe_box(path, species)
    atoms = read(path)
    assert len(atoms) == 384 and set(atoms.numbers) == set(species)
    assert atoms.pbc.all() and atoms.cell.lengths().min() > 10
    pairs = atoms.get_all_distances(mic=True)
    np.fill_diagonal(pairs, np.inf)
    assert pairs.min() > 2 and np.all(pairs.min(axis=0) < 5)
    probe_box(path, species)
    assert read(path) == atoms


@pytest.mark.skipif(
    not os.getenv("MACE_REJECTED_EXPORT"),
    reason="Optional GPU check for the unsupported first-residual tensor export",
)
@pytest.mark.parametrize("size", [1, BEADS])
def test_first_residual_rejected(tmp_path, size):
    """Ensure both i-PI routes report the precise loader guard, before timing."""
    from argparse import Namespace
    import subprocess
    from architecture_models import digest
    from architecture_suite import run_case

    root = Path(os.environ["MACE_REJECTED_EXPORT"]).resolve()
    info = load(root / "info.json")
    expected = load(Path(__file__).with_name("architecture_rejected.json"))[
        "mp-tensor-port"
    ]
    assert info["checkpoint_sha256"] == expected["sha256"]
    assert info["shape"] == expected["shape"] and info["method"] == "port"
    assert digest(root / "model.json") == info["model_sha256"]
    args = Namespace(inputs=Path(os.environ["INPUTS"]).resolve(), warmup=0, steps=3)
    with pytest.raises(subprocess.CalledProcessError):
        run_case(args, root / "model.json", "port", None, tmp_path, "nvt", size)
    trial = tmp_path / f"nvt-{size}"
    error = (trial / "log").read_text()
    assert "ValueError: Unsupported residual shape for batched scalar delta" in error
    assert not (trial / "timing.json").exists()
