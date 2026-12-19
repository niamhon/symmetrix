"""Prepare small, shape-checked exports for the batched short-range i-PI matrix."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import traceback

# (edge channels, hidden L_max, node channels), matching with_preset in
# libsymmetrix/source/mace_foundation_tables.hpp.
PRESETS = {
    "off-small": (96, 0, 96),
    "mp-small": (128, 0, 128),
    "mp-medium": (128, 1, 128),
    "off-large": (224, 2, 224),
    "mp-large": (256, 1, 256),
    "mh-1": (128, 1, 512),
}


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shape(data):
    if data["format_version"] != 3 or data["l_max"] != 3 or "model_type" in data:
        raise ValueError("Expected a v3 short-range MACE export with l_max=3")
    c = data["num_channels"]
    return c, data["L_max"], data.get("num_channels_node", c)


def fixture(path, width, angular, species):
    """Untrained architecture probes, never physical validation potentials."""
    import numpy as np
    import torch
    from e3nn import o3
    from mace.modules import blocks
    from mace.modules.models import ScaleShiftMACE

    torch.manual_seed(1729 + width)
    model = ScaleShiftMACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=blocks.RealAgnosticResidualInteractionBlock,
        interaction_cls_first=blocks.RealAgnosticInteractionBlock,
        num_interactions=2,
        num_elements=len(species),
        hidden_irreps=o3.Irreps(
            [(width, (degree, (-1) ** degree)) for degree in range(angular + 1)]
        ),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=np.zeros(len(species)),
        avg_num_neighbors=48.0,
        atomic_numbers=species,
        correlation=3,
        gate=torch.nn.functional.silu,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    )
    torch.save(model.eval(), path)


def probe_box(path, species):
    # Randomly initialized networks do not bind molecular water. Use a
    # perturbed periodic array with nontrivial forces and no short bonds.
    from ase import Atoms
    from ase.io import write
    import numpy as np

    rng = np.random.default_rng(180)
    grid = np.array([8, 8, 6])
    count = int(grid.prod())
    numbers = np.resize([1, 1, 8] if species == [1, 8] else species, count)
    rng.shuffle(numbers)
    points = 2.3 * (np.indices(grid).reshape(3, -1).T + 0.5)
    points += rng.uniform(-0.07, 0.07, size=points.shape)
    write(path, Atoms(numbers, positions=points, cell=2.3 * grid, pbc=True))


def prepare(name, config, root, points):
    from symmetrix.extract_mace_data import extract_mace_data

    out = root / name
    out.mkdir(exist_ok=True)
    spec = list(config["shape"])
    if name in PRESETS and spec != list(PRESETS[name]):
        raise ValueError(f"{name} must exercise {PRESETS[name]}")
    species = config.get("species", [1, 8])
    stamp = dict(config=config, points=points)
    info = out / "info.json"
    target = out / "model.json"
    if info.exists():
        old = json.loads(info.read_text())
        if old["request"] == stamp and digest(target) == old["model_sha256"]:
            if config.get("fixture"):
                probe_box(out / "probe.xyz", species)
            return
        raise RuntimeError(f"Stale files in {out}. Choose a fresh directory.")
    if config.get("fixture"):
        checkpoint = out / "fixture.model"
        fixture(checkpoint, spec[0], spec[1], species)
    else:
        checkpoint = Path(config["checkpoint"])
        if digest(checkpoint) != config["sha256"]:
            raise ValueError(f"Unverified checkpoint for {name}")
    data = extract_mace_data(
        checkpoint,
        species,
        head=config.get("head"),
        num_spline_points=points,
        r_min=0.5,
    )
    found = list(shape(data))
    if found != spec or data["atomic_numbers"] != species:
        raise ValueError(
            f"{name}: got {found} and species {data['atomic_numbers']}, expected {spec} and {species}"
        )
    if config.get("fixture"):
        probe_box(out / "probe.xyz", species)
    temp = out / "model.tmp"
    with temp.open("w") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
    temp.replace(target)
    meta = dict(
        request=stamp,
        shape=found,
        method=config.get("method", "foundation"),
        cutoff=data["r_cut"],
        species=species,
        model_sha256=digest(target),
        checkpoint_sha256=digest(checkpoint),
    )
    info.write_text(json.dumps(meta, indent=2))
    print(name, meta, flush=True)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("exports", type=Path)
    p.add_argument("--points", type=int, default=256)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    config = json.loads(a.config.read_text())
    a.exports.mkdir(exist_ok=True, parents=True)
    errors = []
    for name in a.only or config:
        try:
            print("Preparing", name, flush=True)
            prepare(name, config[name], a.exports, a.points)
        except Exception:
            errors.append(name)
            traceback.print_exc()
        gc.collect()
    if errors:
        raise SystemExit(f"Failed exports: {errors}")


if __name__ == "__main__":
    main()
