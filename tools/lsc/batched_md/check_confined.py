"""One-GPU correctness and throughput checks for the two published water slabs."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from ase.io import read
from ase.neighborlist import neighbor_list
import numpy as np
from ipi.engine.simulation import Simulation
from ipi.utils.units import unit_to_user

from architecture_suite import ATOL, RTOL, check_pair, run_case, save
from driver import ANG, HA, SymmetrixBeads
from lateral import LateralBZP, lateral_input
from prepare_confined import HIGH, LOW, MODEL, fetch


def check_native(data):
    """Compare just the neural potential with FP64 ASE before adding the walls."""
    import torch

    torch.set_default_dtype(torch.float64)
    from mace.calculators import MACECalculator

    fetch(MODEL, data)
    calc = MACECalculator(
        model_paths=str(data / MODEL),
        device="cpu",
        default_dtype="float64",
        enable_cueq=False,
    )
    results = {}
    for case in (LOW, HIGH):
        path = data / Path(case).name
        atoms = read(path)
        # MACE may expand the open axis internally. Use the actual 15 A
        # cell for stress normalization, checking there are no z images.
        atoms.pbc = True
        if np.any(neighbor_list("S", atoms, 6.0)[:, 2]):
            raise ValueError("Periodic reference would see spurious z images")
        atoms.calc = calc
        ref = (
            atoms.get_potential_energy() / len(atoms),
            atoms.get_forces(),
            atoms.get_stress(voigt=False),
        )
        provider = SymmetrixBeads(
            mace=data / "model.json", template=path, method="foundation"
        )
        frame = provider.physical(atoms.positions[None], atoms.cell.array[None])[0]
        pred = (
            frame["energy"] / len(atoms),
            frame["forces"],
            -frame["virial"] / atoms.get_volume(),
        )
        errors = []
        for x, y, atol, rtol in zip(pred, ref, ATOL, RTOL, strict=True):
            np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, equal_nan=False)
            errors.append(float(np.max(np.abs(x - y))))
        results[path.stem] = errors
    return results


def check_lateral(folder, target):
    trace = np.loadtxt(folder / "lateral.csv", skiprows=1, delimiter=",")
    np.testing.assert_allclose(trace[:, 2], 15, rtol=0, atol=1e-11)
    if np.ptp(trace[:, 1]) <= 1e-6:
        raise ValueError("Lateral area did not move")
    with np.load(folder / "initial.npz") as start, np.load(
        folder / "evolved.npz"
    ) as end:
        h0, h = start["cell"], end["cell"]
        area = np.linalg.det(h[:2, :2])
        scale = np.sqrt(area / np.linalg.det(h0[:2, :2]))
        np.testing.assert_allclose(
            h[:2, :2], h0[:2, :2] * scale, rtol=1e-12, atol=1e-10
        )
        np.testing.assert_allclose(area, trace[-1, 1], rtol=1e-12)
        x = end["x"]
        if x[:, :, 2].min() <= 5 or x[:, :, 2].max() >= 10:
            raise ValueError("Bead outside the slit")
        # Independent centroid-virial pressure from the raw final frame.
        pc = end["p"].reshape(32, -1, 3).mean(0)
        kin = np.sum(pc[:, :2] ** 2 / end["m"][:, None]) / HA
        fluct = np.sum((x - x.mean(0))[:, :, :2] * end["forces"][:, :, :2]) / 32
        vir = np.trace(end["virial"].mean(axis=0)[:2, :2])
        pressure = unit_to_user(
            "pressure", "bar", (kin - fluct + vir) * HA / (2 * area * 5 * ANG**3)
        )
        np.testing.assert_allclose(pressure, trace[-1, 3], rtol=2e-10, atol=1e-6)
    # Reload the complete state, including the lateral piston.
    root = ET.parse(folder / "RESTART").getroot()
    root.find("total_steps").text = str(int(root.findtext("step")) + 1)
    with lateral_input():
        sim = Simulation.load_from_xml(
            ET.tostring(root, encoding="unicode"), read_only=True
        )
    s = sim.syslist[0]
    piston = s.motion.barostat
    if not isinstance(piston, LateralBZP):
        raise TypeError("Unexpected checkpoint barostat")
    np.testing.assert_allclose(piston.gap / ANG, 5)
    np.testing.assert_allclose(unit_to_user("pressure", "bar", piston.pext), target)
    np.testing.assert_allclose(s.cell.h.T / ANG, h, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        s.beads.q.reshape(x.shape) / ANG, x, rtol=1e-10, atol=1e-10
    )
    return dict(
        max_height_change_A=float(np.ptp(trace[:, 2])),
        area_range_A2=float(np.ptp(trace[:, 1])),
        pressure_error_bar=float(abs(pressure - trace[-1, 3])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Directory created by prepare_confined.py"
    )
    parser.add_argument("output", type=Path, help="New directory for all checks")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    args.inputs = None
    data = args.data.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True)
    model, walls = data / "model.json", data / "walls.json"
    results = {"native_maxima": check_native(data)}
    save(out / "results.json", results)
    for case, target, modes in [
        (LOW, 10, ("npt-xy", "nvt", "trpmd")),
        (HIGH, 4000000, ("npt-xy",)),
    ]:
        xyz = data / Path(case).name
        folder = out / xyz.stem
        folder.mkdir()
        provider = SymmetrixBeads(
            mace=model,
            template=xyz,
            method="foundation",
            walls=walls,
            wall_interpolation="spline",
        )
        for mode in modes:
            for batch in (1, 32):
                run_case(
                    args,
                    model,
                    "foundation",
                    xyz,
                    folder,
                    mode,
                    batch,
                    walls=walls,
                    pressure_bar=target if mode == "npt-xy" else None,
                )
            row = check_pair(provider, folder, mode)
            if mode == "npt-xy":
                row["lateral"] = [
                    check_lateral(folder / f"{mode}-{b}", target) for b in (1, 32)
                ]
            results[f"{xyz.stem}/{mode}"] = row
            save(out / "results.json", results)
            if not row["passed"]:
                raise RuntimeError(f"Replay failed for {xyz.stem} {mode}")
            print(
                f"{xyz.stem} {mode} scalar {row['scalar_ms']:.3f} ms, batched {row['batch_ms']:.3f} ms, {row['speedup']:.2f}x"
            )
    print("All checks passed", out / "results.json")


if __name__ == "__main__":
    main()
