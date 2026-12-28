# Coupled disk pulses

The CUDA path targets a binary 20 nm disk. Install MagLanes with its CUDA extra,
GPU PyTorch and a compatible NVIDIA driver. The physics modules ship in the wheel.
Export the [sample](examples/pulse.json) into a new folder, pause after two
completed checkpoint intervals, then resume. The last command needs only the
installed Python package and NumPy.

~~~powershell
python -I -m maglanes example --pulse pulse.json
python -I -m maglanes pulse pulse.json out-pulse --pause-after 2
python -I -m maglanes pulse pulse.json out-pulse
python -I -m maglanes pulse-report out-pulse
~~~

## Which problem does this solve?

This path integrates the stochastic LLG equation with Slonczewski torque on
one discretized 1 nm free layer. The fixed constants are saturation 1.1 MA/m,
exchange 13 pJ/m, perpendicular uniaxial anisotropy 1.12 MJ/m³, Gilbert damping
0.01, 300 K, zero applied field, +z fixed layer on top, polarization 0.44,
lambda 1 and secondary torque 0. The initial direction is normalized
(0.01,0.01,0.99). The magnet, current and measurement share the disk support.
Magnetization outside it stays zero. Missing exchange neighbours use
interfacial-DMI extrapolation. The FFT grid is zero padded in both directions.

The fast path fuses local field, torque, predictor or corrector, and the
magnetization source for the next convolution. It uses the packaged
demagnetization tensor and Philox transform. Each Heun step uses
the same thermal field at both torque evaluations. The predictor is
unnormalized and the corrector is normalized. Both FFTs use only spatial
axes. The clock, IDs, stimulus and field buffers are explicit graph inputs.

## Input and pairing

- `n` is 16 or 32. Every grid covers the same 20 nm square.
- `durations_ps` lists positive integer times for zero-current preparation,
  drive and zero-current relaxation. `interval_ps` is the maximum checkpoint
  spacing within a stage. Every stage boundary gets a checkpoint.
- Each entry of `rows` is [interfacial D in mJ/m², signed current density in
  units of 10⁹ A/m², replicate index]. Negative drive favours -z. Values are
  integers. A batch advances every listed row. Allocate a new `study` for
  independent experiments. Distinct stages, meshes, D, currents and replicate
  numbers have distinct keys within this protocol.
- `dt_as` and `fine_as` are integer attoseconds in {625,1250,2500,5000}, with
  dt_as ≥ fine_as. To compare step sizes, run the same study in separate
  folders, changing only dt_as. The coarser paths average consecutive
  elementary thermal fields indexed by fine_as. The integrated noise agrees
  up to FP32 rounding on aligned intervals. The random path is paired through
  all three stages, including thermal preparation. Do not count a step size
  as a new independent trial. Reserve these study IDs separately from any
  general trajectory manifests which could encode the same condition IDs.

## Observations and recovery

The CLI produces one CSV row per trajectory. Time in event columns is
absolute ps. The trace starts at 1 ps. The primary success event is disk
mean m_z strictly below -0.7 at the end. The withdrawal metric uses the
last driven step. A strict back-switch requires withdrawal below -0.7 and a
final value above +0.7. Loss of threshold also counts final intermediate
states. Late switching means that a trajectory missed the withdrawal
criterion and met the final one. `any_loss` and `any_back` use every ps
during relaxation. `sustained_down_from_ps` is the first recorded time
from which all remaining samples stayed below -0.7. These observations
cannot resolve crossings between samples.

Each accepted segment stores a full FP32 endpoint array m and FP64 time
traces of mean z, mean z² and the negative-z fraction. The companion JSON
records the timestep cursor, keys, thermal offset, array digest, predecessor
and timing. To resume repeat the same command using the same environment,
batch layout and folder. Completed segments are checked before use.
An interrupted segment can be recomputed from its predecessor. Keep
corrupt files for investigation. A missing, modified or nonfinite result
cannot be counted as a switching failure. Do not run two writers in the
same folder.

A small implementation residual at fixed dt does not certify a switching
rate. In particular, compare smaller steps before trusting fine spatial
meshes and inspect both sign and threshold-based outcomes.
