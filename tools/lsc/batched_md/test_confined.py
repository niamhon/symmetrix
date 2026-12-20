"""Portable examples must never unpickle modified inputs."""

import numpy as np
from ase import Atoms
from ase.io import write
import pytest

import prepare_confined
from prepare_confined import MODEL, fetch, slab


def test_reject_modified_checkpoint(tmp_path):
    path = tmp_path / MODEL
    path.parent.mkdir()
    path.write_bytes(b"unexpected content")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch(MODEL, tmp_path)


def test_make_slab(tmp_path):
    path = tmp_path / "source.xyz"
    unit = Atoms(
        "OHH", positions=[[2, 2, 7], [3, 2, 7], [2, 3, 7]], cell=[5, 5, 15], pbc=True
    )
    write(path, unit.repeat((4, 2, 1)), format="extxyz")
    a = slab(path, (4, 4, 1))
    np.testing.assert_array_equal(a.pbc, [True, True, False])
    np.testing.assert_allclose(
        a.get_masses().reshape(128, 3),
        np.tile([15.9994, 2.0141018, 2.0141018], (128, 1)),
    )
    np.testing.assert_allclose(a.cell.lengths(), [80, 40, 15])


def test_stage_nested_files(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_confined, "fetch", lambda name, source: name.encode())
    out = tmp_path / "example"
    prepare_confined.stage_inputs(out, None)
    for name in prepare_confined.FILES:
        assert (out / name).read_text() == name
    with pytest.raises(FileExistsError):
        prepare_confined.stage_inputs(out, None)
