"""Prepare the published confined-water examples in a new directory."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from ase.io import read, write
from ase.neighborlist import neighbor_list
import numpy as np

REVISION = "02cc0dc94889b61f7b2c5c18ff4bf7ff1b4ec090"
URL = f"https://raw.githubusercontent.com/fast-group-cam/high-p-phase-transitions/{REVISION}"
MODEL = "model/h2o_mace.model"
LOW = "ice-structures/low-pressure/f-Sq-10bar.xyz"
HIGH = "ice-structures/high-pressure/a-Rh-BI-400GPa.xyz"
FILES = {
    MODEL: "c76a764a4cf8059bc6fa590c3cb37a970fb8c2714d11fffb676636a6bd61c8c5",
    LOW: "8ad850ec743d68ad648baaaacb5777e5fd49cf5c60a3e58b4467333db801d1e8",
    HIGH: "84ed16e2939e1bb3cf642ff5252980cbe271ac846650a336c7d319adbda0e7da",
    "wall_potential/H_graphene_EF.dat": "5fb7b79b9e21272288349ebdef73747813ec324e10c951b57cc9f65ae93aa818",
    "wall_potential/O_graphene_EF.dat": "175d6fa26e0bf94a04db3eedf8d8bd55a281a3af4e68fead99baaaec72826e1b",
}


def fetch(name, source):
    if source is None:
        with urlopen(f"{URL}/{name}", timeout=60) as response:
            data = response.read(8 * 1024**2)
    else:
        data = (source / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"SHA-256 mismatch for {name} at {REVISION}")
    return data


def slab(path, repeats):
    atoms = read(path)
    atoms.calc = None
    atoms.pbc = [True, True, False]
    # Rotate coordinates with the lattice into the i-PI cell convention.
    cell, rotation = atoms.cell.standard_form()
    np.testing.assert_allclose(cell[2], [0, 0, 15], atol=1e-10)
    atoms.positions[:] = atoms.positions @ rotation.T
    cell[2, :2] = 0
    atoms.cell = cell
    atoms.wrap()
    atoms.set_masses(np.where(atoms.numbers == 1, 2.0141018, 15.9994))
    atoms = atoms.repeat(repeats)
    np.testing.assert_allclose(atoms.cell[1, 0], 0, atol=1e-8)
    atoms.cell[1, 0] = 0
    atoms.wrap()
    if atoms.symbols.formula.count() != {"H": 256, "O": 128}:
        raise ValueError("Expected 128 waters")
    if not np.all((5 < atoms.positions[:, 2]) & (atoms.positions[:, 2] < 10)):
        raise ValueError("Atoms must lie inside the slit")
    if neighbor_list("d", atoms, 6.0).min() <= 0.5:
        raise ValueError("Distance below the spline lower bound")
    return atoms


def stage_inputs(out, source):
    files = {name: fetch(name, source) for name in FILES}
    out.mkdir(parents=True)
    for name, data in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for all inputs")
    parser.add_argument(
        "--source", type=Path, help="Offline checkout of the pinned upstream project"
    )
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error("Choose a new directory to preserve previous inputs")
    stage_inputs(out, args.source)
    for name, repeats in ((LOW, (4, 4, 1)), (HIGH, (4, 8, 1))):
        write(
            out / Path(name).name,
            slab(out / name, repeats),
            format="extxyz",
            columns=["symbols", "positions", "masses"],
        )
    walls = dict(
        zlo=5.0,
        zhi=10.0,
        tables={s: f"wall_potential/{s}_graphene_EF.dat" for s in ("H", "O")},
    )
    (out / "walls.json").write_text(json.dumps(walls, indent=2))

    # Only open the trusted checkpoint after verifying the pinned bytes.
    import torch

    torch.set_default_dtype(torch.float64)
    from symmetrix.extract_mace_data import extract_mace_data

    model = extract_mace_data(out / MODEL, [1, 8], num_spline_points=1024, r_min=0.5)
    if tuple(model[k] for k in ("num_channels", "L_max", "l_max", "r_cut")) != (
        128,
        0,
        3,
        6.0,
    ):
        raise ValueError("Unexpected MACE architecture")
    export = out / "model.json"
    with export.open("w") as stream:
        json.dump(model, stream, separators=(",", ":"), allow_nan=False)
    manifest = dict(
        revision=REVISION,
        inputs=FILES,
        export_sha256=hashlib.sha256(export.read_bytes()).hexdigest(),
    )
    (out / "provenance.json").write_text(json.dumps(manifest, indent=2))
    print("Prepared", out.resolve(), manifest["export_sha256"])


if __name__ == "__main__":
    main()
