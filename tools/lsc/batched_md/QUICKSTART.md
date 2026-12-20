# Batched PIMD and TRPMD on one GPU

Run 32 beads of 128 confined water molecules with the published short-range
MACE model. i-PI advances the ring polymer and controls the ensemble. Its
in-process FFDirect driver calls the Symmetrix Foundation CUDA evaluator for
one or more beads at once. There is no LAMMPS process or socket server.

These are short checks of the code and throughput. They do not measure an
equilibrium pressure, a phase boundary or a diffusion coefficient.

## 1. Build on Linux

This example targets an H100 (SM90), CUDA Toolkit 12.8 with `nvcc`, GCC/G++ 13,
Python 3.12 with development headers, Git and [uv](https://docs.astral.sh/uv/).
Use a path without spaces, commas or colons for the checkout and runs.
Run the commands in Bash. If the checkout already exists, first check its
branch, revision and submodules.

```bash
git clone --branch symmetrix/confined-water-pimd --single-branch \
  --recurse-submodules https://github.com/niamhon/symmetrix.git pimd
cd pimd
git rev-parse HEAD
git submodule status
export DEV="$PWD/tools/lsc/batched_md"
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "cmake>=3.27,<4" ninja "scikit-build-core==1.1.2" pybind11
export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=90 -DSYMMETRIX_NATIVE_ARCH=OFF -DSYMMETRIX_KOKKOS=OFF -DKokkos_ENABLE_CUDA=OFF"
export CMAKE_BUILD_PARALLEL_LEVEL=4
uv build --wheel --python "$VIRTUAL_ENV/bin/python" --no-build-isolation \
  --out-dir wheels ./symmetrix
uv pip install --torch-backend=cpu "torch==2.14.0" "mace-torch==0.3.14" \
  "ipi==3.3.1" "ase==3.29.0" "numpy==2.5.3" "scipy==1.18.1" pytest
uv pip install wheels/*.whl
uv pip check
python -c 'from symmetrix import _mace_foundation as m; print(m.__file__); assert "slab" in m.MACEFoundation.compute_beads.__doc__'
```

The Python wheel contains the native evaluator. **Keep the checkout** for the
runner, i-PI extension, examples and tests. The CPU PyTorch wheel is sufficient
for conversion and the independent FP64 reference. Simulation uses Symmetrix
CUDA in plain FP32 with i-PI integration in FP64.

This compact build targets the standalone Foundation path. For bulk LSC or
generic Kokkos MACE, use a separate [Kokkos CUDA build](../../../symmetrix/README.md)
and the [bulk instructions](README.md). Only short-range Foundation MACE
supports the confined slabs in this guide.

## 2. Prepare both structures and the model

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export DATA="$PWD/water"
python "$DEV/prepare_confined.py" "$DATA"
```

The script verifies the SHA-256 of five files from the
[pinned public water project](https://github.com/fast-group-cam/high-p-phase-transitions/tree/02cc0dc94889b61f7b2c5c18ff4bf7ff1b4ec090)
before opening the PyTorch checkpoint. Only load checkpoints you trust.
For offline use, add `--source /path/to/high-p-phase-transitions` pointing
to that revision. See the upstream project for attribution and data terms.

It exports H and O in that order using 1,024 spline points starting at 0.5 Å.
The verified source checkpoint has SHA-256
`c76a764a4cf8059bc6fa590c3cb37a970fb8c2714d11fffb676636a6bd61c8c5`.
The example export on Linux has SHA-256
`9d34f0a8345b1436706c7b147fd2ded3d9797977f1f0a30e4b2943f3379bb354`.
Numerical differences across software stacks can change the export checksum.
The output includes `model.json`, `provenance.json`, `walls.json`, two wall
tables and two extended XYZ files. The flat square and rhombic cells are
replicated 4 × 4 and 4 × 8 respectively. Both contain 384 atoms with deuterium
and oxygen masses of 2.0141018 and 15.9994 Da. The element labels remain H and
O. The resulting boundary flags are `T T F` with walls at z = 5 and 10 Å.

## 3. Verify on a single GPU

On a compute node with one visible H100, activate the environment and restore
`DEV`, `DATA` and the thread settings above if you opened a new shell.

```bash
nvidia-smi -L
SLAB_MODEL="$DATA/model.json" python -m pytest -q \
  "$DEV"/test_{inputs,lateral,slabs,confined}.py
python "$DEV/check_confined.py" "$DATA" "$PWD/checks" > checks.log && \
  grep -E "scalar [0-9]|All checks passed" checks.log
```

`check_confined.py` runs the full example suite. It compares
the starting neural energy, forces and stress against uncompiled FP64
MACE/ASE without walls. A 15 Å cell isolates the slab. The script checks
that no z images enter the 6 Å cutoff before using the full volume for stress.
It then runs the wall-confined trajectories with both one and 32 beads **per
call**, always simulating 32 beads. It replays every final geometry with
the opposite batch size, checks the cell and lateral pressure, and reloads the
lateral checkpoint. Read `checks/results.json` and the individual run logs.

| Quantity | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| Energy per atom | 1e-6 eV | 0 |
| Force component | 8e-5 eV/Å | 1e-4 |
| Potential stress component | 5e-7 eV/Å³ | 1e-4 |

### Reference results on one H100 PCIe

The fresh Linux build passed 38 targeted pytest checks. The values below
are means over 100 complete step intervals after 20 warm-up steps on one
H100 PCIe 80 GB and one CPU thread. Both columns use i-PI 3.3.1, the
same FP32 Symmetrix model, spline walls and 32 beads. The speedup is
scalar time divided by batched time. Hardware and system load affect timings.

| Example | Scalar ms/step | Batched ms/step | Batched ns/day | Speedup |
|---|---:|---:|---:|---:|
| Flat square, lateral NPT at 10 bar | 23.76 | 14.54 | 1.485 | 1.63× |
| Flat square, NVT | 24.21 | 14.79 | 1.461 | 1.64× |
| Flat square, TRPMD | 24.19 | 14.90 | 1.450 | 1.62× |
| Rhombic, lateral NPT at 400 GPa | 32.49 | 21.04 | 1.027 | 1.54× |

Maximum absolute errors use per-atom energy and individual force and stress
components. Each row covers the most discrepant component or structure in
the indicated comparison.

| Comparison | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| Flat square vs FP64 MACE/ASE | 1.28e-7 | 3.37e-6 | 1.24e-8 |
| Rhombic vs FP64 MACE/ASE | 6.27e-7 | 8.99e-6 | 9.21e-8 |
| All four batched vs scalar replays | 1.91e-8 | 2.56e-6 | 6.95e-9 |

Both lateral runs changed area while maintaining a constant 15 Å height.
The final lateral pressures agreed with independent reconstructions from the
saved momenta, positions, forces and virials to within 1.4e-9 bar. This checks
the estimator. Each trajectory is only about 30 fs long.

## 4. Run individual examples

Use a fresh directory per run. These commands do not need any earlier i-PI
simulation files. All examples use 0.25 fs, 300 K and the same spline walls.

```bash
common=(--mace "$DATA/model.json" --method foundation --walls "$DATA/walls.json"
        --wall-interpolation spline --beads 32 --batch 32 --warmup 20 --steps 100 --record)
mkdir lateral-low lateral-high nvt trpmd
(cd lateral-low && python "$DEV/run.py" "${common[@]}" \
  --structure "$DATA/f-Sq-10bar.xyz" --mode npt-xy --pressure-bar 10)
(cd lateral-high && python "$DEV/run.py" "${common[@]}" \
  --structure "$DATA/a-Rh-BI-400GPa.xyz" --mode npt-xy --pressure-bar 4000000)
(cd nvt && python "$DEV/run.py" "${common[@]}" \
  --structure "$DATA/f-Sq-10bar.xyz" --mode nvt)
(cd trpmd && python "$DEV/run.py" "${common[@]}" \
  --structure "$DATA/f-Sq-10bar.xyz" --mode trpmd --restart ../nvt/RESTART)
```

* **Lateral NPT** scales x and y together with fixed height and aspect ratio.
  Enter the physical pressure in bar. The runner accounts for the 5 Å wall gap
  within the 15 Å box. Do not divide by three. See the [pressure convention
  and integrator](README.md#lateral-pimd-with-the-i-pi-runner).
* **NVT PIMD** holds the cell fixed. The **TRPMD** example starts from its
  final bead state and thermostats only internal modes. Use equilibrated
  starting configurations for physical correlation functions.
* **Timing** uses 20 warm-up steps and 100 measured complete step intervals,
  including i-PI and walls. An extra step closes the last interval.
  `timing.json` reports ms/step and ps/day. Divide ps/day by 1,000 for ns/day.
  Set `--batch 1` for scalar i-PI. Changing `--beads` changes the simulation.
* **Outputs** include `input.xml`, `initial.npz`, `evolved.npz`, `RESTART` and,
  for lateral runs, `lateral.csv` with physical pressure, area and height.
  `--restart` initializes beads and cell for a new segment. Exact continuation
  also needs the full thermostat, random stream and piston state. Stock i-PI
  cannot parse the custom lateral mode without the scoped extension in
  `lateral.py`. Use the provided runner.
* **Troubleshooting** If the build cannot find headers, run
  `git submodule update --init --recursive`. If CUDA is missing or the
  `slab` check fails, verify `nvcc`, the active environment and the imported
  extension path, then build in a clean checkout. Use a smaller parallel build
  level if the compiler runs out of memory. For failed examples inspect the
  corresponding `log` under `checks/`. Keep previous output and retry in a
  new directory.
