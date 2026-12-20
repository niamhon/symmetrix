"""Fixed-cell slab input, two-wall interpolation and optional CUDA parity."""

import json
import os

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from driver import SlabWalls


def test_slab_walls(tmp_path):
    a = Atoms("HOH")
    for sym, factor in [("H", 1), ("O", 2)]:
        np.savetxt(tmp_path / sym, [[1, 2 * factor, 4 * factor], [3, 0, 0]])
    spec = tmp_path / "walls.json"
    spec.write_text(json.dumps(dict(zlo=5, zhi=9, tables={"H": "H", "O": "O"})))
    w = SlabWalls(spec, a)
    x = np.zeros((2, 3, 3))
    x[:, :, 2] = [[6, 7.5, 8], [7, 7, 7]]
    f = np.ones_like(x)
    e = np.ones(2)
    w.apply(x, e, f)
    np.testing.assert_allclose(e, [9, 9])
    np.testing.assert_allclose(f[:, :, :2], 1)
    np.testing.assert_allclose(f[:, :, 2], [[5, -3, -3], [1, 1, 1]])
    x[0, 1, 2] = 5.99
    with pytest.raises(ValueError, match="outside"):
        w.apply(x, e, f)


@pytest.mark.skipif(
    "SLAB_MODEL" not in os.environ,
    reason="Set SLAB_MODEL to a CUDA Foundation H/O export",
)
def test_slab_cuda(tmp_path):
    from driver import SymmetrixBeads

    a = Atoms(
        "OHH",
        positions=[[0, 0, 1], [0.94, 0, 1.08], [0, 0.96, 1.1]],
        cell=[5, 5, 4],
        pbc=[True, True, False],
    )
    path = tmp_path / "slab.xyz"
    write(path, a, format="extxyz")
    p = SymmetrixBeads(
        mace=os.environ["SLAB_MODEL"], method="foundation", template=path
    )
    x = np.stack([a.positions, a.positions])
    x[1, 2, 2] += 0.12
    h = np.array([[[5, 0, 0], [1.3, 4.5, 0], [0, 0, 4]], np.diag([6.0, 5.0, 4.0])])
    x[1, 0] += h[1, 1]
    bulk = np.stack([np.eye(3) * 18] * 2)
    for cells in (h, bulk, h):
        for j, r in enumerate(p.physical(x, cells)):
            e, f, w, _ = p.base.compute(x[j], p.z, cells[j], a.pbc)
            np.testing.assert_allclose(r["energy"] / 3, e / 3, atol=1e-6, rtol=0)
            np.testing.assert_allclose(r["forces"], f, atol=8e-5, rtol=1e-4)
            v = np.linalg.det(cells[j])
            np.testing.assert_allclose(
                r["virial"] / v,
                w[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]] / v,
                atol=5e-7,
                rtol=1e-4,
            )
    y = p.base.compute_beads(x, p.z, bulk)
    z = p.base.compute_beads(x, p.z, bulk, slab=True)
    for large, small in zip(y, z, strict=True):
        np.testing.assert_allclose(large, small, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="orthorhombic"):
        p.base.compute_beads(x, p.z, h)
    h[0, 0, 2] = 1
    with pytest.raises(ValueError, match="xy cell"):
        p.base.compute_beads(x, p.z, h, slab=True)
