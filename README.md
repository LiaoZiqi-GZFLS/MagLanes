# MagLanes

[中文快速入门](README.zh-CN.md) · [Numerical methods](BACKEND.md) · [MIT license](LICENSE) · [Citation](CITATION.cff)

MagLanes runs batches of stochastic micromagnetic simulations in single-layer
films and disks. Each trajectory has its own time step, observation times
and thermal random stream. Change the order of a sweep or replay a single
trial while keeping its assigned noise.

- Run a small film or disk experiment on CPU with PyTorch.
- Batch trajectories on an NVIDIA GPU with [independent clocks](ENSEMBLES.md).
- [Replay a prescribed thermal field](COMMON_FIELDS.md) to compare numerical updates.
- Record whether a disk [switches at pulse withdrawal and stays switched](PULSES.md)
  after relaxation.

**Development version 0.1.0.dev6.** The solver uses fixed-step Heun integration,
open boundaries and a single cell through the thickness. It has its own JSON
protocols and supports selected OVF files. It does not execute MuMax3 scripts.
Check the mesh, step size and sampling error for your observable.

## Quick start

Clone the repository and use a new Python 3.10+ environment. This first
example uses the CPU. It runs two small simulations and checks their outputs.

~~~sh
git clone https://github.com/LiaoZiqi-GZFLS/MagLanes.git
cd MagLanes
python -m pip install ".[physics]"
python -I -m maglanes self-check
~~~

For a dependency-free preview of the scheduler, install with
`python -m pip install .` and run
`python -I -m maglanes plan examples/streams.json --width 2`.

## Installation

Use a new Python 3.10+ environment. From the unpacked source distribution
use one of the following commands. Each extra is an alternative installation.
The wheel works outside this directory. Neither route needs a Git checkout,
MuMax3 executable, other micromagnetic solver, private package or downloaded
demagnetization kernel.

~~~powershell
python -m pip install .
python -m pip install ".[analysis]"
python -m pip install ".[physics]"
python -m pip install ".[cuda]"
~~~

For a local wheel in your working directory use
`python -m pip install --find-links . "maglanes[physics]==0.1.0.dev6"`.
Replace physics with cuda for the fast path. Install a build of PyTorch that
supports your device first. The extra alone cannot select the correct GPU
driver or Torch build. Use the [PyTorch installer](https://pytorch.org/get-started/locally/)
for that choice. A build from source needs setuptools 78.1 or newer.
These instructions use local artifacts. They assume no public PyPI release.

| Installation | Capabilities | Libraries |
|---|---|---|
| base | Plan, export examples, check results from run | Python standard library |
| analysis | Also check pulse and ensemble outputs | NumPy |
| physics | Also run the transparent Torch formulation and self-check | NumPy and PyTorch |
| cuda | Also run pulse and ensemble with graph replay | GPU PyTorch, NumPy, Triton on Linux or triton-windows on Windows, NVIDIA driver |

Local test configuration is Windows x64, CPython 3.13.15, NumPy 2.5.2,
PyTorch 2.11.0+cu128, triton-windows 3.8.0.post28 and RTX 5070 Ti.
Other versions and devices need separate verification. First use of GPU
kernels compiles code into writable caches. The optional [common-field
validation](COMMON_FIELDS.md) also supports cuRAND for matching reference
draws. Simulations use the packaged Philox implementation.

## First run after installation

From an empty folder, run these commands. The self-check needs the physics
extra. It runs both examples at width 2 on CPU with the stock arithmetic
order. It checks 24 stage endpoints and compares their region and magnetic
means with [saved values](maglanes/reference.json) from the local test
configuration within 2×10⁻⁶ absolute error. It also checks times, keys,
hashes and output structure. This is a regression test on two 160 fs cases.
Physical convergence and long-pulse switching require separate studies.

~~~powershell
python -I -m maglanes --version
python -I -m maglanes self-check
python -I -m maglanes example film.json
python -I -m maglanes plan film.json --film --width 2 --write streams.csv
python -I -m maglanes run film.json results-film --width 2 --device cpu
python -I -m maglanes analyze results-film
~~~

For a CUDA run use `--device cuda` with a new output directory. For the
specialized kernels see [ensemble](ENSEMBLES.md) for heterogeneous clocks,
GPU batching and OVF output, or [pulse](PULSES.md) for checkpointed 8 ns
disk runs. Export the inputs with `maglanes example --ensemble jobs.json`
and `maglanes example --pulse pulse.json`. Inspect schedules before running
a large experiment. The solver has limited geometry and field support.
It reads its own JSON protocols and selected OVF files. It does not parse
.mx3 scripts or implement a general three-dimensional or adaptive solver.
See [BACKEND](BACKEND.md) for discretization and limits.

## Streams and scheduling

A job retains its own time grid and random stream when its position in the queue changes. Times are integer attoseconds. Use stable IDs assigned before shuffling. If you change a study, issue a new study ID.

~~~python
from maglanes import Trajectory, manifest, schedule

jobs = [
    Trajectory(10, 0, 1, 1250, 100000, (25000, 100000), "A"),
    Trajectory(20, 0, 1, 2000, 80000, (20000, 80000), "B"),
    Trajectory(30, 0, 1, 2500, 60000, (10000,), "C"),
]
print(manifest(jobs, study=42))
for lane, start_round, job in schedule(jobs, study=42, width=2):
    print(lane, start_round, job.identity, job.steps)
~~~

The first two tasks enter lanes 0 and 1 at round 0. The third enters lane 1 at round 40. Rounds count batched calls. They do not denote a common physical time.

- [plan.py](maglanes/plan.py) validates on-grid events and packs study, condition, repeat and stage IDs into 15, 24, 16 and 8 bits respectively. Within these ranges every distinct ID tuple has a distinct nonnegative int64 key. This does not prove statistical independence.
- Use `manifest(jobs, study)` or `manifest_csv(jobs, study)` on the entire experiment before splitting jobs. The versioned format stores the key as 16 hex digits after a 0x prefix. `study, jobs = read_manifest(text, fmt="csv")` rechecks all derived fields and IDs. The original unversioned integer-key reports are historical output only. The CLI accepts `--write path.csv` or `--write path.json` and refuses to overwrite files. Allow for integer precision when editing times in external tools.
- [HeunBatch](maglanes/heun.py) always obtains a separate PhiloxNoise stream per row, keyed by the stage. Its local step counter and cell index select the draw. One draw is used for both torques. At a stage boundary assign a new stage ID and start at zero. When repacking the same stage carry the corrected state and completed step count together. The caller aligns the field parameters, jobs and states by ID. Parent labels describe provenance and never choose the noise. Reusing an ID in two separate runs replays noise and does not add a replicate.
- [test_plan.py](test_plan.py) checks stream separation, bounds, duplicate handling, event alignment and reordering.

The film planner respects the preparation, drive and relaxation dependencies.
The stream manifest alone lacks the material parameters. It records the keys
and times. Keep the original protocol as well.

## Three-stage rectangular film

The sample starts each row at uniform +z in an open 16 × 16 × 1 magnetic
film with 2 × 2 × 1 nm cells. An aperture at the centre selects cell
centres strictly inside a 10 nm radius for current and readout (80 cells).
The magnet extends over the full rectangle. All three phases include
thermal noise. The middle phase applies the listed signed current densities
with the specified polarizer, Slonczewski lambda 1, zero secondary torque,
and free-layer thickness equal to the cell thickness. The easy axis is +z.
Material and drive inputs are in SI units. A common 5 fs step gives corrected
states at 40, 120 and 160 fs (8, 16 and 8 steps). Phase changes take effect on
the next step and retain the corrected state without renormalization. Each
condition has two independently keyed preparations. Replaying study 29102
reuses the same streams. Allocate a fresh study ID for another experiment.

The `run` command saves a normalized input, stream ledger, `endpoints.csv`
and `run.json`. Endpoint times are cumulative integer attoseconds. Readouts
include the mean z component both inside the aperture and across the film.
The analyzer checks hashes, time, stream IDs, counts and endpoint bounds
and prints a CSV summary by trajectory. As a smoke check expect four
trajectories, twelve end points, no nonfinite values and maximum unit-norm
error at most 2e-6. For the bundled inputs all final region means should be
between 0.98 and 1. A failure invalidates the run. No probabilities are
estimated and this short preparation does not establish equilibrium.

The CLI, simulate and HeunBatch use the
reference-style FP32 order by default. Rounding in the predictor, corrector
sum and norm can affect a long trajectory. To reproduce the older order use
`--update-rule original` or `HeunBatch(fields, jobs, study, update_rule="original")`.
The run command uses the unfused implementation. Use ensemble to evaluate
the fast path.

## Magnetic disk and pulse readout

~~~powershell
python -I -m maglanes example --disk disk.json
python -I -m maglanes plan --protocol disk.json --width 3
python -I -m maglanes run disk.json pulse --device cpu --width 3 --update-rule stock
python -I -m maglanes run disk.json one --device cpu --only 2 1 --update-rule stock
python -I -m maglanes analyze pulse
~~~

The last run repeats condition 2, repeat 1 from the initial state. It retains
the three stage keys. Replays must not be counted as new trials. Choose a new
study ID for independent data. Each ordinary run uses per-stage Philox streams.
`--update-rule stock` selects FP32 arithmetic order only. It does not
change the random generator. For matching externally prescribed fields, see
[COMMON_FIELDS.md](COMMON_FIELDS.md).

The example uses material values and current magnitudes from
[Das et al., methods and Table 1](https://arxiv.org/pdf/2511.10437#page=4).
Our single layer is a 20 nm diameter, 1 nm thick disk on a 16 × 16 × 1 mesh.
For a 32 × 32 check set both dimensions to 32 and the two in-plane cell
sizes to 0.625 nm. Select and validate the time step separately for each mesh.
Magnetic cells have centres on or inside the disk. Open boundaries, whole
cells and interfacial DMI use the finite-difference convention described in
[disk.py](maglanes/disk.py). The current aperture and readout radius are
independent. Both cover the full disk by default. A zero current outside
an aperture leaves the underlying magnetic cells intact.

The starting direction (0.01, 0.01, 0.99) is normalized. The fixed layer is
TOP, polarized along +z. The sample uses negative signed current in the
backend convention to destabilize parallel alignment. The local convention,
fixed 5 fs step and binary mask are implementation choices. The bundled
experiment lasts just **160 fs**. It checks the workflow and supplies no
equilibrium or switching-probability estimate. The durations in attoseconds
for a 1 ns preparation, 5 ns drive and 2 ns relaxation are
`[1000000000, 5000000000, 2000000000]`. Plan this separately under a new
study ID. At 5 fs this takes 1,600,000 steps per trajectory. The short
example never substitutes its own endpoint times for 1, 6 or 8 ns.

The normalized input is stored as `film.json` for both geometries. Its schema
distinguishes them. Disk outputs include the following files.

- `endpoints.csv` records corrected states at the end of each stage.
  `mz_region` averages the requested readout. `mz_film` averages the full
  magnetic volume, excluding vacuum. The current is the one used in the
  completed step. The next current starts on the following step.
- `frames.npy` contains float32 corrected magnetizations. Its axes are
  trajectory (sorted condition, repeat), stage (prepare, drive, relax),
  component (x, y, z), x and y. Vacuum cells stay zero.
- `outcomes.csv` reports per-trajectory endpoint labels. Final success
  requires whole-disk mean m_z strictly below -0.7 after relaxation. A
  withdrawal reading below -0.7 followed by a final value at or above
  -0.7 loses the threshold. We flag a back-switch only if the final value
  also exceeds +0.7. Intermediate states include both boundaries. The
  late-switch flag records crossing into the negative class between the
  two readings. These endpoint labels cannot identify transient crossings.
- `run.json` records keys, timing, geometry counts, update order and file
  hashes. A numerical exception invalidates the run. The active keys locate
  the interrupted batch and do not identify individual switching failures.
  Rebuild the run in a new directory after inspecting the failure.

## Development tests

To build locally with Python 3.12+ and setuptools 78.1+ run
`python -I tools/build_dist.py dist` in the source tree with a fresh
output directory. This checks the archive inventory, builds a wheel
from the extracted source archive and writes SHA256SUMS.

From the extracted source distribution run `python -m unittest -v` and
`python stress_plan.py` with the physics extra installed. CPU fixtures
are included. For independent reproduction use a new environment, install
the wheel and run `python -I -m maglanes self-check` outside this tree.
With the CUDA extra installed use `python -I tools/check_gpu.py` from the
extracted source package to exercise graphs, host launch, mixed clocks,
reordering, high thermal counters and comparison with explicit fields.
Keep the study, input files, package version and observation files together.
Never interpret a failed or partial run as a nonswitching trajectory.

## License and citation

MagLanes is available under the [MIT License](LICENSE). [NOTICE.md](NOTICE.md)
lists the source of adapted code, original copyright notices and scientific
references. For a research citation, use [CITATION.cff](CITATION.cff) and
record the exact version or commit alongside your input files. Citation is
appreciated and is independent of the license terms.
