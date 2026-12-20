"""Bounded unbiased i-PI benchmark. Run inside an empty working directory."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET
import numpy as np
from ipi.engine.simulation import Simulation
from driver import HA, ANG, SlabWalls

HERE = Path(__file__).resolve().parent


def xml(args):
    # Retain the bead counts, mass vector, integration and PRNG settings only.
    if args.inputs is None:
        tree = ET.parse(HERE / "template.xml")
        template = args.structure
    else:
        src = args.inputs / args.state / "y_1.0"
        tree = ET.parse(src / "input.xml")
        template = args.structure or src / "initial.xyz"
    root = tree.getroot()
    if root.find("system/initialize").get("nbeads") != "32":
        raise ValueError("Expected the physical-mass 32-bead input")
    init = root.find("system/initialize")
    init.set("nbeads", str(args.beads))
    root.find("system/forces/force").set("nbeads", str(args.beads))
    lateral = args.mode == "npt-xy"
    slab = False
    if args.structure:
        from ase.io import read

        atoms = read(template)
        slab = np.array_equal(atoms.pbc, [True, True, False])
        if not len(atoms) or not np.all(atoms.get_masses() > 0):
            raise ValueError("A nonempty structure with physical masses is required")
        if not atoms.pbc.all() and not (
            slab
            and args.mace is not None
            and args.method == "foundation"
            and args.mode != "npt"
        ):
            raise ValueError(
                "Partial PBC requires an xy slab with Foundation MACE and fixed-cell NVT, TRPMD or npt-xy"
            )
        init.find("masses").text = str(atoms.get_masses().tolist())
    if lateral and (not slab or not args.walls):
        raise ValueError("npt-xy requires --structure with xy periodicity and --walls")
    for path in ("ffsocket", "ffplumed", "smotion", "system/ensemble/bias"):
        node = root.find(path)
        if node is not None:
            root.find(path.rpartition("/")[0] or ".").remove(node)
    root.find("total_steps").text = str(args.steps + args.warmup + 1)
    root.find("total_time").text = "3600"
    ff = ET.Element("ffdirect", name="pes", threaded="True", pbc="False")
    root.insert(list(root).index(root.find("system")), ff)
    ET.SubElement(ff, "pes").text = "custom"
    ET.SubElement(ff, "pes_path").text = str(HERE / "driver.py")
    pars = dict(template=template, method=args.method, skin=args.skin)
    if args.mace is not None:
        pars["mace"] = args.mace
    if args.walls:
        if not slab:
            raise ValueError("--walls requires an xy-periodic slab")
        pars["walls"] = args.walls.resolve(strict=True)
        if args.wall_interpolation == "spline":
            pars["wall_interpolation"] = "spline"
    if args.mace is None:
        pars["baseline"] = args.models / "baseline.json"
        if not args.lsc_only:
            pars["delta"] = args.models / "delta.json"
    ET.SubElement(ff, "parameters").text = (
        "{" + ", ".join(f"{k}: {v}" for k, v in pars.items()) + "}"
    )
    ET.SubElement(ff, "batch_size").text = str(args.batch)
    ET.SubElement(ff, "latency").text = "0.0001"
    root.find("system/initialize/file").text = str(template)
    out = root.find("output")
    for traj in out.findall("trajectory"):
        if traj.get("filename") == "S":
            out.remove(traj)
    out.find(
        "properties"
    ).text = "[step,time{picosecond},temperature{kelvin},kinetic_cv{electronvolt},potential{electronvolt},volume{angstrom3},pressure_cv{bar}]"
    dyn = root.find("system/motion/dynamics")
    t = dyn.find("thermostat")
    if lateral:
        from lateral import validate_cell

        walls = SlabWalls(args.walls, atoms, interpolation=args.wall_interpolation)
        gap = walls.hi - walls.lo
        validate_cell(atoms.cell.array, gap)
        # Fail before starting a polling thread if the initial structure is invalid.
        if not args.restart:
            walls.apply(
                atoms.positions[None], np.zeros(1), np.zeros((1, len(atoms), 3))
            )
        ens = root.find("system/ensemble")
        ens.find("pressure").set("units", "bar")
        ens.find("pressure").text = str(args.pressure_bar)
        for tag in [ens.find("temperature"), init.find("velocities")]:
            tag.set("units", "kelvin")
            tag.text = str(args.temperature_k)
        # z momentum is physical for an externally confined slab.
        motion = root.find("system/motion")
        fix = motion.find("fixcom")
        if fix is None:
            fix = ET.SubElement(motion, "fixcom")
        fix.text = "False"
        piston = dyn.find("barostat")
        piston.set("mode", "lateral")
        ET.SubElement(piston, "gap", units="angstrom").text = str(gap)
        for tag, value in [
            (t.find("tau"), 100),
            (piston.find("tau"), 500),
            (piston.find("thermostat/tau"), 500),
        ]:
            tag.set("units", "femtosecond")
            tag.text = str(value)
        prop = out.find("properties")
        prop.text = prop.text.replace("pressure_cv{bar}", "stress_cv{bar}")
    elif args.mode != "npt":
        dyn.set("mode", "nvt")
        dyn.remove(dyn.find("barostat"))
        ens = root.find("system/ensemble")
        ens.remove(ens.find("pressure"))
    if args.mode == "trpmd":
        # i-PI 3.3.1 PILE-L. exp(-dt/tau) rounds to exactly 1.0 for k=0.
        t.find("tau").text = "1e30"
        ET.SubElement(t, "pile_lambda").text = "0.5"
    if args.restart:
        init = root.find("system/initialize")
        init.clear()
        init.set("nbeads", str(args.beads))
        ET.SubElement(init, "file", mode="chk").text = str(args.restart.resolve())
    assert float(dyn.find("timestep").text) == 0.25
    assert root.find("system/ensemble/bias") is None and root.find("ffplumed") is None
    return ET.tostring(root, encoding="unicode")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        type=Path,
        help="Optional legacy water template tree (requires --state)",
    )
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument(
        "--models",
        type=Path,
        help="Directory containing the LSC baseline and optional delta",
    )
    models.add_argument(
        "--mace", type=Path, help="Standalone short-range Symmetrix MACE JSON"
    )
    p.add_argument("--state", choices=["associated", "dissociated"])
    p.add_argument("--mode", choices=["npt", "npt-xy", "nvt", "trpmd"], required=True)
    p.add_argument(
        "--pressure-bar",
        type=float,
        help="Physical lateral pressure in bar, required for npt-xy",
    )
    p.add_argument(
        "--temperature-k",
        type=float,
        help="Lateral PIMD target temperature in K (default 300)",
    )
    p.add_argument(
        "--wall-interpolation",
        choices=["spline", "linear"],
        help="Default spline for npt-xy, linear otherwise",
    )
    p.add_argument("--method", help="Default foundation for --mace, port for --models")
    p.add_argument("--engine", choices=["ipi", "cuda"], default="ipi")
    p.add_argument(
        "--seed", type=int, default=83931, help="Independent CUDA thermostat seed"
    )
    p.add_argument(
        "--walls", type=Path, help="Fixed slab wall JSON (zlo, zhi, tables by symbol)"
    )
    p.add_argument("--skin", type=float, default=0.0)
    p.add_argument(
        "--structure",
        type=Path,
        help="Alternate periodic ASE structure with physical masses",
    )
    p.add_argument(
        "--beads", type=int, default=32, help="Physical beads in the ring polymer"
    )
    p.add_argument(
        "--batch",
        type=int,
        help="Maximum beads per call (default all, use 1 for scalar)",
    )
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--lsc-only", action="store_true")
    p.add_argument(
        "--restart", type=Path, help="Start from a previous ring-polymer checkpoint"
    )
    p.add_argument(
        "--record",
        action="store_true",
        help="Save phase space and a checkpoint after timing",
    )
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    if a.mode == "npt-xy":
        if (
            a.pressure_bar is None
            or not np.isfinite(a.pressure_bar)
            or a.pressure_bar <= 0
        ):
            p.error("npt-xy requires a positive finite --pressure-bar")
        if a.temperature_k is None:
            a.temperature_k = 300.0
        if not np.isfinite(a.temperature_k) or a.temperature_k <= 0:
            p.error("Expected positive finite --temperature-k")
    elif a.pressure_bar is not None or a.temperature_k is not None:
        p.error("--pressure-bar and --temperature-k apply only to npt-xy")
    if a.wall_interpolation and not a.walls:
        p.error("--wall-interpolation requires --walls")
    if not a.wall_interpolation:
        a.wall_interpolation = "spline" if a.mode == "npt-xy" else "linear"
    if a.method is None:
        a.method = "foundation" if a.mace is not None else "port"
    if a.batch is None:
        a.batch = a.beads
    if not (1 <= a.batch <= a.beads <= 256):
        p.error("Require 1 <= batch <= beads <= 256")
    if a.steps < 3 or a.warmup < 0:
        p.error("Use at least three timed steps and nonnegative warmup")
    if a.engine == "cuda" and (a.beads != 32 or a.structure):
        p.error(
            "The optional CUDA integrator requires the original 32-bead water input"
        )
    if a.structure:
        a.structure = a.structure.resolve(strict=True)
    if Path("input.xml").exists():
        raise FileExistsError("Use an empty working directory")
    if (a.inputs is None) != (a.state is None):
        p.error("Supply --inputs and --state together")
    if a.inputs is None and a.structure is None:
        p.error("Supply --structure or the legacy --inputs and --state pair")
    if a.inputs is not None:
        a.inputs = a.inputs.resolve(strict=True)
    if a.mace is not None:
        if (
            a.lsc_only
            or a.method not in ("port", "foundation")
            or a.skin != 0
            or a.engine != "ipi"
        ):
            p.error(
                "--mace requires i-PI, port or foundation, zero skin and no --lsc-only"
            )
        a.mace = a.mace.resolve(strict=True)
    else:
        a.models = a.models.resolve()
    inp = xml(a)
    Path("input.xml").write_text(inp)
    if a.prepare:
        return
    if a.mode == "npt-xy":
        from lateral import lateral_input

        with lateral_input():
            return simulate(a, inp)
    return simulate(a, inp)


def simulate(a, inp):
    sim = Simulation.load_from_xml(inp)
    s, driver = sim.syslist[0], sim.fflist["pes"].driver
    assert s.beads.nbeads == a.beads and s.beads.natoms == len(driver.z)
    if not a.structure:
        assert s.beads.natoms == 384
    lateral = a.mode == "npt-xy"
    if lateral:
        from lateral import LateralBZP

        piston = s.motion.barostat
        if not isinstance(piston, LateralBZP) or not np.isclose(
            piston.gap / ANG, driver.walls.hi - driver.walls.lo
        ):
            raise RuntimeError("Lateral barostat and wall geometry disagree")
        # Save scalar values now. The i-PI cell array changes in place.
        height0 = float(s.cell.h[2, 2])
        area0 = float(s.cell.V / height0) / ANG**2
        history = []
    thermostat = s.motion.thermostat
    centroid = thermostat._thermos[0]
    assert (centroid.T == 1 and centroid.S == 0) == (a.mode == "trpmd")
    assert thermostat.pilescale == (0.5 if a.mode == "trpmd" else 1.0)
    assert np.allclose(
        thermostat.tauk * s.nm.dynomegak[1:], 1 / (2 * thermostat.pilescale)
    )
    assert np.allclose(s.nm.dynomegak, s.nm.omegak)
    if a.engine == "cuda":
        from ring import benchmark

        benchmark(sim, a)
        return
    if a.restart or a.record:
        np.savez(
            "initial.npz",
            x=np.array(s.beads.q).reshape(a.beads, -1, 3) / ANG,
            cell=np.asarray(s.cell.h).T / ANG,
            p=np.array(s.beads.p),
            m=np.array(s.beads.m),
        )
    starts, service = [], []
    original = sim.run_step

    def step(i):
        starts.append(perf_counter())
        original(i)
        if lateral:
            history.append((i, *piston.sample()))
        service.append(sum(driver.durations))
        driver.durations.clear()

    sim.run_step = step
    sim.run()
    durations = np.diff(starts)[a.warmup :] * 1000
    assert len(durations) == a.steps
    assert sum(k * v for k, v in driver.sizes.items()) == a.beads * (
        len(starts) + 1
    ), driver.sizes
    if a.record:
        sim.chk.store()
        sim.chk.status.step.store(int(sim.step) + 1)
        sim.chk.write(store=False)
    arrays = dict(
        p=np.array(s.beads.p),
        m=np.array(s.beads.m),
        x=np.array(s.beads.q).reshape(a.beads, -1, 3) / ANG,
        cell=np.asarray(s.cell.h).T / ANG,
        energy=np.array(s.forces.pots) / HA,
        forces=np.array(s.forces.f).reshape(a.beads, -1, 3) * ANG / HA,
        virial=np.array(s.forces.virs) / HA,
    )
    for k, v in arrays.items():
        assert np.isfinite(v).all(), k
    np.savez("evolved.npz", **arrays)
    ms = float(durations.mean())
    r = dict(
        beads=a.beads,
        atoms=s.beads.natoms,
        state=a.state,
        mode=a.mode,
        method=a.method,
        batch=a.batch,
        potential="mace" if a.mace else ("lsc" if a.lsc_only else "lsc+delta"),
        lsc_only=a.lsc_only,
        steps=len(durations),
        warmup=a.warmup,
        sizes=driver.sizes,
        captures=getattr(driver.ws, "captures", 0),
        fallbacks=driver.fallbacks,
        rebuilds=driver.ws.rebuild_count if driver.ws else None,
        ms_step=ms,
        ps_day=21600 / ms,
        median_ms=float(np.median(durations)),
        provider_ms=float(np.mean(service[a.warmup : -1]) * 1000),
        centroid_T=float(centroid.T),
        centroid_S=float(centroid.S),
        pile_lambda=float(thermostat.pilescale),
        job=os.environ.get("SLURM_JOB_ID"),
    )
    if lateral:
        hist = np.asarray(history)
        if (
            not np.isfinite(hist).all()
            or np.any(hist[:, 1] <= 0)
            or not np.all(hist[:, 2] == hist[0, 2])
        ):
            raise RuntimeError(
                "Nonfinite lateral pressure, invalid area or changed height"
            )
        np.savetxt(
            "lateral.csv",
            hist,
            delimiter=",",
            header="step,area_A2,height_A,pressure_parallel_bar",
            comments="",
        )
        r.update(
            pressure_bar=a.pressure_bar,
            temperature_k=a.temperature_k,
            gap_A=piston.gap / ANG,
            height_A=height0 / ANG,
            box_equivalent_bar=a.pressure_bar * piston.gap / height0,
            initial_area_A2=area0,
            final_area_A2=hist[-1, 1],
            wall_interpolation=a.wall_interpolation,
        )
    print(json.dumps(r), flush=True)
    r.update(
        times_ms=durations.tolist(),
        block_ms=[float(np.mean(b)) for b in np.array_split(durations, 3)],
    )
    Path("timing.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
