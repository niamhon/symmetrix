"""CPU checks for the bounded i-PI runner. No dynamics or package writes."""

import ast
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
import run


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write("water.xyz", Atoms("HHO", cell=[15, 15, 15], pbc=True), format="extxyz")
    path = tmp_path / "standalone.json"
    path.touch()

    def prepare_input(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run.py",
                "--prepare",
                "--structure",
                "water.xyz",
                "--mode",
                "nvt",
                *args,
            ],
        )
        run.main()
        return ET.parse("input.xml").getroot()

    return path, prepare_input


@pytest.mark.parametrize("beads,batch", [(1, 1), (8, 8), (32, 1), (32, 32), (64, 64)])
def test_xml(prepare, beads, batch):
    path, make = prepare
    root = make(
        "--mace",
        str(path),
        "--beads",
        str(beads),
        "--batch",
        str(batch),
        "--method",
        "foundation",
    )
    assert root.find("system/initialize").get("nbeads") == str(beads)
    assert root.find("system/forces/force").get("nbeads") == str(beads)
    assert root.findtext("ffdirect/batch_size") == str(batch)
    params = root.findtext("ffdirect/parameters")
    assert (
        f"mace: {path}" in params
        and "baseline:" not in params
        and "delta:" not in params
    )
    assert root.find("system/ensemble/bias") is None and root.find("ffplumed") is None
    assert root.find("ffsocket") is None


def test_structure(prepare):
    path, make = prepare
    atoms = Atoms("HHO", cell=[15, 15, 15], pbc=True)
    write("other.xyz", atoms, format="extxyz")
    root = make("--mace", str(path), "--structure", "other.xyz")
    np.testing.assert_allclose(
        ast.literal_eval(root.findtext("system/initialize/masses")), atoms.get_masses()
    )
    assert "method: foundation" in root.findtext("ffdirect/parameters")
    assert "other.xyz" in root.findtext("ffdirect/parameters")
    assert root.findtext("system/initialize/file").endswith("other.xyz")


@pytest.mark.parametrize(
    "opts",
    [
        ("--lsc-only",),
        ("--models", "."),
        ("--method", "compact"),
        ("--engine", "cuda"),
        ("--beads", "4", "--batch", "8"),
    ],
)
def test_invalid(prepare, opts):
    path, make = prepare
    with pytest.raises(SystemExit) as exc:
        make("--mace", str(path), *opts)
    assert exc.value.code == 2
    assert not Path("input.xml").exists()


def test_existing_lsc(prepare):
    _, make = prepare
    root = make("--models", "models", "--method", "compact")
    params = root.findtext("ffdirect/parameters")
    assert (
        "mace:" not in params and "baseline.json" in params and "delta.json" in params
    )
    assert root.findtext("ffdirect/batch_size") == "32"


@pytest.mark.parametrize("mode", ["nvt", "trpmd", "npt"])
def test_slab_input(prepare, mode):
    path, make = prepare
    a = Atoms("HHO", cell=[15, 15, 8], pbc=[True, True, False])
    write("slab.xyz", a, format="extxyz")
    args = (
        "--mace",
        str(path),
        "--structure",
        "slab.xyz",
        "--mode",
        mode,
        "--walls",
        str(path),
    )
    if mode == "npt":
        with pytest.raises(ValueError, match="fixed-cell"):
            make(*args)
        return
    root = make(*args)
    assert f"walls: {path}" in root.findtext("ffdirect/parameters")
    assert root.find("system/motion/dynamics/barostat") is None


def test_lateral_pressure(prepare):
    import json

    path, make = prepare
    a = Atoms("H", positions=[[0, 0, 7.5]], cell=[10, 10, 15], pbc=[True, True, False])
    write("slab.xyz", a, format="extxyz")
    np.savetxt("table", [[0, 0, 0], [5, 0, 0]])
    Path("walls.json").write_text(
        json.dumps(dict(zlo=5, zhi=10, tables={"H": "table"}))
    )
    root = make(
        "--mace",
        str(path),
        "--structure",
        "slab.xyz",
        "--mode",
        "npt-xy",
        "--walls",
        "walls.json",
        "--pressure-bar",
        "4000000",
    )
    dyn = root.find("system/motion/dynamics")
    assert dyn.get("mode") == "npt"
    assert dyn.find("barostat").get("mode") == "lateral"
    assert float(dyn.findtext("barostat/gap")) == 5
    assert float(root.findtext("system/ensemble/pressure")) == 4.0e6
    assert root.findtext("system/motion/fixcom") == "False"
    assert "wall_interpolation: spline" in root.findtext("ffdirect/parameters")


@pytest.mark.parametrize(
    "opts", [[], ["--pressure-bar", "nan"], ["--pressure-bar", "-1"]]
)
def test_lateral_invalid_pressure(prepare, opts):
    path, make = prepare
    with pytest.raises(SystemExit):
        make("--mace", str(path), "--mode", "npt-xy", *opts)


def test_legacy_template(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "associated/y_1.0"
    base.mkdir(parents=True)
    tree = ET.parse(run.HERE / "template.xml")
    tree.find("system/initialize/masses").text = "[2,2,16]"
    ET.SubElement(tree.getroot(), "ffsocket")
    ET.SubElement(tree.find("system/ensemble"), "bias")
    tree.write(base / "input.xml")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--prepare",
            "--inputs",
            ".",
            "--state",
            "associated",
            "--models",
            ".",
            "--mode",
            "npt",
        ],
    )
    run.main()
    root = ET.parse("input.xml")
    assert root.findtext("system/initialize/file") == str(base / "initial.xyz")
    assert root.findtext("system/initialize/masses") == "[2,2,16]"
    assert root.find("ffsocket") is None
    assert root.find("system/ensemble/bias") is None


@pytest.mark.parametrize("opts", [[], ["--inputs", "."], ["--state", "associated"]])
def test_incomplete_inputs(tmp_path, monkeypatch, opts):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--prepare", "--models", ".", "--mode", "npt", *opts]
    )
    with pytest.raises(SystemExit):
        run.main()
    assert not Path("input.xml").exists()
