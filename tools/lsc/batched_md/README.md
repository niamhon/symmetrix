# Batched, unbiased i-PI dynamics with LSC and short-range MACE

For a fresh installation and standalone water examples, start with the [quickstart](QUICKSTART.md).

For regular MACE, see [Standalone short-range MACE](#standalone-short-range-mace).

The original setup is a one-GPU example for Gen-5 water using the custom FFDirect interface in i-PI 3.3.1. i-PI evolves the ring polymer. One Symmetrix call returns the physical energies, forces and potential virials for up to 32 independent bead geometries. There are 384 atoms per bead and 12,288 atom instances per full call. Do not concatenate these into one periodic box. The neural graph is disconnected and each bead has its own electrostatic field. i-PI alone applies the springs and thermostat.

## Implementation sequence

1. Start with clean LSC at 81de681. Bring over the native and Python batching changes from a61f553 and bd71275. The source tree and native libraries used to run ongoing simulations stay separate.
2. Use i-PI's direct, in-process Python driver. Retain the physical masses, 0.25 fs step, temperature and original initial structures. Remove PLUMED, the socket driver and the restraint. The two endpoint names indicate initial geometry only. Neither protonation state is held in place.
3. Run the scalar and batched force calls against the same references. The original generic Kokkos evaluator rejected the Gen-5 correction because its first interaction has a residual connection. The exported H1 and H2 constants depend on the species. Include both in the forward pass so that nonlinear downstream force derivatives see the correct states. Their direct coordinate derivatives are zero. The generic reader still rejects unsupported residual architectures.
4. For small orthorhombic cells build the minimum-image neighbors on the GPU. Limit each row to its bead. For other cells the driver uses the original host neighbor finder.
5. Optionally reuse a larger candidate list. Recompute distances at each step and filter at each model's exact cutoff. Rebuild when compression and nonaffine displacement can move an excluded pair inside the cutoff. A zero skin always rebuilds.
6. For equal cells and bead sizes use a single double-precision cuFFT plan with a separate grid per bead. Recalculate the cell-dependent kernel when the barostat moves. Different cells or sizes retain independent solves.
7. Share candidate neighbors and coordinates with the short-range correction. Reduce its forces, energy and virial on device, then return the sum to i-PI. No change to the exported model or its cutoffs is needed.

8. For this Gen-5 export, use the 64-channel scalar foundation kernels for delta. Sort the nodes and neighbors by species within their mapped rows. Invert both permutations before summing the energy, forces and virial by bead. The shape selection is explicit and leaves the LAMMPS presets alone. The capture option records only the foundation neural kernels and invalidates the graph when the species layout or required capacity changes.
9. The optional fixed-volume CuPy stepper reads i-PI's physical masses, free-ring propagator, normal-mode transform and PILE-L noise coefficients. Before each timing it takes five i-PI steps and replays their exact force inputs and thermostat random draws one step at a time. The measured trajectory starts from the original state with an independent random stream. The force call still crosses a host array boundary.
10. Check real i-PI trajectories at the final bead coordinates with independent scalar force calls. Save the raw blocks and separate short timing checks from equilibrium sampling.

## Running a short check

Use a CUDA build with Kokkos and the Python extension from this branch. Use a fresh directory on node-local disk for each invocation. Set DEV to the absolute path of this directory. GEN5 points to the benchmark tree containing models and validation. INPUTS points to the directory with associated/y_1.0 and dissociated/y_1.0, each containing input.xml and initial.xyz.

```bash
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export METHOD=compact SKIN=0
python -m pytest -qs "$DEV/test_beads.py" -k 'not evolved'
python "$DEV/run.py" --inputs "$INPUTS" --models "$GEN5/models" \
  --state associated --mode npt --batch 32 --method "$METHOD" --skin "$SKIN" \
  --steps 60 --warmup 10 --record
```

The reference route is `--method port --batch 1`. With batch 32, port uses both original neighbor builders, graph moves the LSC neighbors to the GPU, mesh adds batched electrostatics, shared uses device neighbors for both models with individual mesh solves, and full combines both optimizations. For the two-species unscaled C64 Gen-5 correction, compact uses the specialized foundation implementation and capture additionally records a CUDA graph for delta. Use the same models and step count when measuring ratios.

Select npt or nvt for thermostatted PIMD. Choose trpmd for fixed-volume dynamics with physical ring-polymer frequencies. The PILE-L centroid has exactly zero noise and unit damping factor in double precision, checked at startup. Each internal mode has friction equal to its free frequency. For physical correlation functions first equilibrate with PIMD, then initialize separate TRPMD segments from equilibrium checkpoints. Short runs from replicated positions measure performance only.

Neural evaluation is FP32, with double-precision coordinates, electrostatic mesh, accumulations and i-PI dynamics. Mesh spacing is 0.7 Å and order is 8. A benchmark step includes i-PI integration and output. At 0.25 fs, throughput in ps/day is 21,600 divided by mean ms/step. This already accounts for all beads.


## From a PIMD checkpoint to TRPMD

In the first directory use `--mode nvt --record`. In another empty directory use the same arguments with `--mode trpmd --restart /absolute/path/to/RESTART`. This copies the bead coordinates, momenta, masses and cell and initializes a new thermostat. It starts a new dynamics segment, with its own simulation clock and RNG initialization. To resume a complete i-PI simulation with exactly the same stochastic state, use the native i-PI checkpoint facilities.

The default engine is i-PI. Use `--engine cuda --batch 32` without `--record` only for the experimental fixed-cell benchmark. It writes a final snapshot and timing blocks. Use i-PI for NPT, full trajectories, checkpointing and physical estimators. For production correlation functions configure the i-PI trajectory outputs and independent seeds explicitly. The sample output stride is intended for timing tests.

## Verification

The pytest suite runs against the saved model outputs for the associated, dissociated, cell-scaled and stretched structures. For evolving configurations, compare at identical geometries. Run the following from a directory whose immediate subdirectories contain the individual runs and their evolved.npz snapshots.

```bash
python -m pytest -qs "$DEV/test_beads.py" -k evolved
```

The checks use 1e-6 eV per atom for energy, an absolute tolerance of 8e-5 eV/Å with relative tolerance 1e-4 for force, and 5e-7 eV/Å³ with relative tolerance 1e-4 for stress. The upper triangle of the potential virial is used for i-PI snapshots. Atomic charge tolerances are 2e-6 e absolute and 1e-5 relative. The diagnostic dipole check compares the whole disconnected batch with the sum of scalar physical polarizations to 3e-5 eÅ. The native scalar path can have tiny floating-point variation on repeat evaluation.

## Standalone short-range MACE

Use an exported short-range MACE JSON as the entire potential. A difference model
trained as a correction needs its baseline and should stay on the LSC plus delta
path. The short-range driver evaluates neither Coulomb nor a dispersion add-back.
The word `foundation` selects the optimized CUDA evaluator. It does not change
the input weights or require a pretrained foundation model.

Use the standard CUDA Python build from this branch. Set `DEV` to the directory
containing this file and `STRUCTURE` to an absolute path to your periodic extended XYZ. Convert a
trusted H/O training checkpoint once in the MACE environment.

```bash
python -m symmetrix.cli.extract_mace --model /path/to/water.model \
  --chemical-symbols H O --num-spline-points 4096 --r-min 0.5 \
  --output "$PWD/water.json"
export SHORT_MODEL="$PWD/water.json"
mkdir nvt trpmd
(cd nvt && python "$DEV/run.py" --mace "$SHORT_MODEL" --method foundation \
  --structure "$STRUCTURE" --mode nvt --beads 32 --batch 32 \
  --warmup 8 --steps 60 --record)
(cd trpmd && python "$DEV/run.py" --mace "$SHORT_MODEL" --method foundation \
  --structure "$STRUCTURE" --mode trpmd --beads 32 --batch 32 \
  --warmup 8 --steps 60 --record --restart ../nvt/RESTART)
```

For an NPT check choose `--mode npt`. These short checks do not establish
equilibrium. TRPMD samples used for correlation functions need equilibrated starts.
The optional GPU integrator in ring.py remains specific to LSC.

i-PI 3.3.1 uses an in-process FFDirect force field. It loads the custom driver
from driver.py. On each request the driver converts the cells and coordinates
from bohr to Å and transposes the cells into row-vector convention. Symmetrix
evaluates all graphs in that request and returns separate energies, forces and
symmetric virials for i-PI in atomic units. The PILE thermostat, integrator,
barostat and random stream belong to i-PI. There is no socket or LAMMPS process.

* `--beads` changes the simulated polymer. `--batch` controls the number of
  structures sent per call. Leave it out to batch the entire polymer. Set
  `--batch 1` for a scalar comparison with the same potential and kernel.
* `--structure` overrides the template positions, species, masses and periodic
  cell for size tests. The template still supplies the dynamics settings.
  Reuse a restart only with its matching structure, bead count and atom order.
* `--method foundation` accepts FP32 CUDA foundation presets. The dense GPU
  search is for small cells with at most 1024 atoms, at most 256 beads per
  call and a shared species order. Fully periodic cells must be diagonal with
  sides longer than twice the cutoff. See below for the separate xy-slab mode.
  Neighbors never cross between beads. The virial uses the minimum-image edge
  vectors and is accumulated per bead after mapping sorted rows to atoms.
* `--method port` uses the generic Kokkos MACE evaluator with a CPU-built
  graph for each periodic cell. This is a separate backend with its own
  architecture checks. Neither path turns an unsupported LSC into local MACE.

The input tests use the bundled `template.xml`. For `test_short_mace.py`, set GEN5 to the
water fixture directory, SHORT_METHOD to foundation, SHORT_MODEL to the JSON
and SHORT_REF to a directory containing independent FP64 PyTorch predictions.
Each named NPZ contains x, cell, z, energy, forces and virial in Å and eV.
Run the evolved test in a directory containing only short-range runs using
the same template and species order. The test compares at each bead's actual
coordinates. Never use agreement between independent thermostat trajectories
as a substitute for comparing force predictions at identical coordinates.


## Short-range architecture regression

Use this opt-in matrix to check **batching** on one CUDA GPU. The scalar
reference is the same FP32 Symmetrix force provider called once per bead by
i-PI 3.3.1. Both simulations have 32 beads. This comparison cannot catch an
export or kernel error shared by both routes. Use the independent PyTorch
checks above when validating a new potential.

The test reads the exported edge width, hidden angular order and node width.
The preset keys follow the CUDA dispatch table. Model names alone do not
establish which kernel runs.

| Matrix key | Edge width | Hidden L | Node width | Example input |
|---|---:|---:|---:|---|
| off-small | 96 | 0 | 96 | OFF23 small |
| mp-small | 128 | 0 | 128 | MP-0 small |
| mp-medium | 128 | 1 | 128 | MP-0b3 medium |
| off-large | 224 | 2 | 224 | OFF23 large |
| mp-large | 256 | 1 | 256 | MACE_MPtrj_2022.9 |
| mh-1 | 128 | 1 | 512 | MH-1, omat_pbe head |

The MP-0 large file named `2024-01-07-mace-128-L2_epoch-199.model` is
128/2/128 with a first-layer residual. It falls outside the Foundation
presets. The generic `port` loader also rejects this residual shape. A
separate negative test checks that rejection explicitly. The positive
matrix uses the 128/2/128 density-based MP-0b2 large model. The example
also includes two trained short-range water checkpoints, a 64-channel
generic probe, a 96-channel H/C/O probe and a 256-channel vector probe.
The generated models exercise code paths only. Never use them for production science.

### Prepare on CPU

Copy [architecture_matrix.json](architecture_matrix.json) to a work directory
as `matrix.json`. Provide the trusted checkpoint files listed there under
`models/`. The public files are in [MACE-OFF](https://github.com/ACEsuit/mace-off/tree/main/mace_off23)
and the [ACEsuit releases](https://github.com/ACEsuit/mace-foundations/releases).
Fill in both custom water checkpoint paths and SHA-256 values. They can
refer to the same compatible model for cross-backend coverage. The generic
backend has separate restrictions on models with first-layer residuals.
The extractor loads Python objects, so verify their origin before export.

Set `DEV` to the absolute path of this directory and `INPUTS` to the
existing physical-mass 32-bead input tree used by `run.py`. Use the 128-water,
300 K, 1 bar, 0.25 fs template. The driver strips bias and uses a single
standalone MACE model. The trained rows use water. The untrained probes use 384-atom periodic
H/O or H/C/O arrays with a small random perturbation. Untrained networks
can allow water bonds to collapse inside the spline minimum. Exports use 256 spline points from 0.5 Å by
default. Comparisons always share one export within a row.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
python "$DEV/architecture_models.py" matrix.json exports
```

MACE 0.3.14 can rebuild the MH-1 head with the wrong edge width. For that
row use a compatible exporter such as 0.3.17 and run the same command with
`--only mh-1`. No change to the i-PI environment is required.

### Run and inspect

In the CUDA-enabled Symmetrix environment on one GPU, use a fresh output
path and node-local temporary storage.

```bash
python "$DEV/architecture_suite.py" matrix.json exports "$INPUTS" results
MACE_BEAD_RESULTS="$PWD/results" python -m pytest -q "$DEV/test_architectures.py"
```

Each row runs NVT and NPT PIMD and then TRPMD from the same scalar NVT
restart for both routes. The suite checks that the two XML inputs differ only in batch size. It also
checks initial positions, momenta, masses and cells, the thermostat and
every batch size. A scalar
call contains one bead and a full batch contains 32. Each final frame is
replayed with the opposite call size at identical positions and cell.
This gives 64 bead comparisons per mode. The energy, force and stress
thresholds above apply to every bead. Numerical failures are retained.

`results.csv` contains mean whole-step times after six warm-up steps and
30 timed steps, ps/day, scalar time divided by batched time, and maximum
absolute energy-per-atom, force and stress errors. The per-mode JSON files
retain component violation counts and both replay directions. Inspect
per-model and per-run logs for incomplete cases. Timings are descriptive
and include i-PI integration. These short runs test dispatch and numerical
consistency. Equilibrium sampling needs longer runs. After interruption, supply a new
output directory and `--retry PREVIOUS_RESULTS` with the same environment,
inputs, scripts and exports. Completed passing model directories are linked
from the previous results. Keep their source directory available.


### Check the unsupported residual model separately

With the January 2024 MP-0 large checkpoint in `models/`, run the
following opt-in check. It requires the exact loader error on both i-PI
routes before integration. No timing or accuracy claim follows from a
successful rejection test.

```bash
python "$DEV/architecture_models.py" "$DEV/architecture_rejected.json" exports
INPUTS="$INPUTS" MACE_REJECTED_EXPORT="$PWD/exports/mp-tensor-port" \
  python -m pytest -q "$DEV/test_architectures.py" -k test_first_residual_rejected
```


## Confined water with a short-range Foundation model

A structure with `pbc="T T F"` selects open z and periodic xy for standalone
FP32 Foundation MACE. Set these flags explicitly even if an input crystal
uses three periodic directions. Use a right-handed cell with the first two
vectors in xy and the third along positive z. The CUDA search includes all
in-plane images within the cutoff, even in tilted and small cells. It does
not wrap z. The number of candidates grows with the required image count.

The [confined-water model](https://github.com/fast-group-cam/high-p-phase-transitions/tree/02cc0dc94889b61f7b2c5c18ff4bf7ff1b4ec090/model)
fits the 128-channel scalar preset. Convert it with the command above using
the H and O species in that order. The validation used 1024 spline points.
The optional `--walls walls.json` adds two external planes, with file paths
relative to the JSON. For the 15 Å cells centred on z = 7.5 Å use

```json
{
  "zlo": 5.0, "zhi": 10.0,
  "tables": {
    "H": "wall_potential/H_graphene_EF.dat",
    "O": "wall_potential/O_graphene_EF.dat"
  }
}
```

Each table contains distance in Å, energy in eV and force away from one
plane in eV/Å. Fixed-cell runs default to linear interpolation, as in the
repository's ASE calculator. Lateral NPT defaults to splines. The lower and upper energies add, and the upper force changes
sign. The tables contribute no cell stress. An out-of-range distance is an
error. Without `--walls` only the MACE energy and its derivatives are used.
The walls do not model explicit carbon atoms.

Set `STRUCTURE` to your slab and add `--walls /absolute/path/walls.json`
to **both** of the commands above, including the TRPMD restart. Preserve
the desired isotope masses in the extended XYZ. Use a fixed cell with
`--mode nvt` or `--mode trpmd`. For classical in-plane NPT use the LAMMPS
`boundary p p f` input with `symmetrix/mace/foundation/float32/kk` and
the two pairs of `fix wall/table` commands. LAMMPS uses splines and shifts
each table to zero at its cutoff. Compare wall energies with this shift
accounted for. A full three-dimensional pressure is not an in-plane pressure.

Set `SLAB_MODEL` to an exported water JSON and run
`python -m pytest -q "$DEV/test_slabs.py" "$DEV/test_inputs.py"` to check
interpolation, allowed ensembles, multiple images and agreement with
the independent scalar neighbour search.

### Lateral PIMD with the i-PI runner

Use `--mode npt-xy` with the above slab and wall inputs. The pressure
argument is the **physical lateral pressure in bar**. Here 4,000,000 bar
means 400 GPa. Work in a fresh directory on one GPU.

```bash
python "$DEV/run.py" \
  --mace "$SHORT_MODEL" --method foundation --structure "$SLAB" --walls "$WALLS" \
  --mode npt-xy --pressure-bar 4000000 --temperature-k 300 \
  --beads 32 --batch 32 --warmup 20 --steps 100 --record
```

The runner uses the bundled `template.xml`. The slab file supplies
the cell, positions and isotope masses. Both `--structure` and `--walls`
are required. The runner removes the original PLUMED and bias inputs.
Set `--batch 1` for scalar i-PI at the same bead count. The ordinary
`--mode npt` remains restricted to fully periodic boxes.

The [paper's pressure definition](https://borowiecki.dev/pdf/2611.41780#page=10)
uses in-plane area A times the wall separation w. For fixed height Lz,
the pressure is the mean of the xx and yy full-box centroid-virial
components multiplied by Lz/w. No z component enters the piston. For a
15 Å cell with a 5 Å wall gap, the equivalent full-box target is one
third of the physical target. The runner handles the conversion.

The i-PI 3.3.1 extension in `lateral.py` couples x and y through one
log-length variable. A common scale updates both in-plane vectors,
preserving their angle and length ratio. The underlying BZP propagator
scales the ring-polymer centroid only. Its work is proportional to
P × A × w and the area measure contributes the two-dimensional Jacobian
term. The barostat retains i-PI's fictitious piston mass. Internal modes
are propagated by i-PI. The two planes stay fixed while atoms move in z.
The centroid thermostat uses PILE-L with 100 fs damping. The piston
timescale and its Langevin damping are 500 fs. These settings implement
the [lateral pressure constraint](https://borowiecki.dev/pdf/2611.41780#page=11)
with a 0.25 fs quantum integration step at a fixed target temperature.
The paper uses a classical 1 fs Nosé–Hoover protocol.

Spline walls use the tabulated distances and forces, a uniform resampling
with as many points as input rows and an energy offset at the wall gap.
Use `--wall-interpolation spline` also for fixed-cell follow-ups to retain
the same wall Hamiltonian. For comparison with the ASE wall helper use
`--wall-interpolation linear`. The external planes contribute no lateral work.

Read `lateral.csv` for physical pressure in bar, area in Å² and box height
in Å. The ordinary i-PI `stress_cv` tensor uses the full cell. The timing
file includes the target and its full-box equivalent. This is a bounded
benchmark with a fresh thermostat initialization. Use the runner for
these simulations. The custom XML barostat is registered only during the
run and a stock i-PI invocation cannot parse it. To read full XML
checkpoints in Python, use `with lateral.lateral_input():` around
`Simulation.load_from_xml` and the run, and extend the total step count.
The runner's `--restart` loads bead and cell initialization data only.

Run `python -m pytest -q "$DEV/test_lateral.py" "$DEV/test_inputs.py" "$DEV/test_slabs.py"`
with `SLAB_MODEL` pointing to the exported H/O JSON.
