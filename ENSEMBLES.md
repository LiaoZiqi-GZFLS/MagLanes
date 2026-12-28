# Static GPU experiments with saved endpoints

Install the CUDA extra as in the [README](README.md), then run the following in an empty folder.

~~~powershell
python -I -m maglanes example --ensemble ensemble.json
python -I -m maglanes ensemble ensemble.json --width 3 --plan
python -I -m maglanes ensemble ensemble.json run-one --width 3
python -I -m maglanes ensemble-report run-one
~~~

The first two commands need only the base package. The last command needs NumPy. The example exercises four trajectories and two integration clocks, a shorter drive and a one-row tail. It makes 1,040 accepted trajectory steps and writes twelve endpoint files. Such short runs test accounting and execution only. For a full pulse with intermediate samples and restart use [pulse](PULSES.md).

## Schema maglanes/ensemble-v1

Use a JSON object with study (0 to 32767), geometry, n, temperature_K in [0,2000], rows and schema. Arrays in physical space have shape (3,n,n). Each row lists all of the following fields.

| Field | Meaning |
|---|---|
| condition, repeat | Integers in [0,2²⁴) and [0,2¹⁶). Each pair must occur once. Keep a condition's physical parameters fixed. |
| d_mJ_m2 | Interfacial DMI in mJ/m². |
| j_A_m2 | Signed current density along z in A/m². |
| dt_as, fine_as | Positive integer attoseconds. dt_as ≤ 5000, ratio 1, 2, 4 or 8. Set equal for a single grid of thermal increments. |
| steps | One positive integer in an array for a driven segment, or three for zero current, drive and zero current. Count corrected steps. |
| initial | A unit vector, or the basename of a sibling OVF 2.0 Binary 4 file containing a dimensionless three-component magnetization on this grid. |

The **disk** geometry is the [20 nm experiment](PULSES.md) with n = 16 or 32. The **film** is a full square of n = 64, 128 or 256 cells per side with 2 × 2 × 1 nm cells, injection and readout in a central 80 nm diameter disk. It uses M_s = 580 kA/m, A = 15 pJ/m, K_u = 800 kJ/m³, α = 0.3, applied field 8 mT along +z, polarizer +y on top, polarization 0.5, lambda 1 and secondary coefficient 0.3. Both presets are fixed homogeneous materials. Changing n in the film changes the box size. Temperature is set per experiment. At zero temperature the applied thermal field is zero.

All inputs must be accepted FP32 states. The runner verifies magnetic norm within 2×10⁻⁶ and zero vacuum. Directions and file data are copied without a second normalization. The OVF reader expects one rectangular segment in metres, one z layer, the correct sizes and cell spacing, and dimensionless vector entries in x,y,z order. It maps grid indices without using the coordinate origin. It does not parse .mx3 scripts.

## Grouping, recording and limitations

`--order sorted` groups by step sizes and number of stages, then sorts by decreasing total step count. `input` keeps input order within each clock group. `bucket` groups exact stage lengths. When a shorter segment finishes the next span uses only the surviving IDs, their corrected states, and their existing local offset. A finished row draws no more fields in that stage. Simultaneously resident plans require workspace for each distinct (active width, dt, fine dt) in the schedule. Inspect shapes with `--plan` before large sweeps. Use smaller, separate manifests if necessary, keeping original IDs unique across runs.

Graphs replay chunks of 40 corrected steps. The remainder runs with the same kernels under host control. `--eager` disables graph replay. `--warmup 200` adds throwaway preparation steps per shape. Every production bind resets the state and thermal counter. The output directory must be new. File rIsJ.ovf stores the endpoint for zero-based input index I and stage J. Each file uses the cumulative time from that row's start. The completion record lists hashes, keys, clocks, grouping, run times, and peak Torch allocation. `hot_s` includes input loading, transfers, launches, validation and writing endpoints after per-shape setup. Interpreter start, import, graph preparation, completion record and independent reanalysis are outside that window.

A missing completion record means that results are incomplete. Keep the folder for diagnosis. This command records endpoints only and does not resume a failed job. A back-switch for a disk requires a withdrawal mean below −0.7 and a final mean above +0.7. A short three-stage run cannot establish a switching probability, even if it outputs the labels.
