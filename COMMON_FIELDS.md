# Common thermal fields

Use `FieldReplay` to test numerical differences under identical forcing. The
production `HeunBatch` still uses a separate Philox stream per trajectory.
Replay consumes one supplied thermal **field in tesla** per accepted step
and uses it for both torque evaluations. Never pass dimensionless Gaussian
draws or a magnetization increment here.

## Checked replay

The input is a fresh Fields or DiskFields instance without a bound RNG, a
normalized FP32 state m and matching field tensors. Each tensor is ordered
`[batch,3,nx,ny]`. For a disk, keep m exactly zero outside the magnet.
Generate or read the entire rectangular field, compare it before masking,
then let DiskFields and the integrator suppress its effect on the vacuum.

```python
from maglanes.common import FieldReplay, verify_probe

ids = ("sample-0", "sample-1")
runner = FieldReplay(fields, ids, dt_as=5000, start=0)
for step, (supplied_T, reference_T) in enumerate(pairs):
    verify_probe(supplied_T, reference_T, label=f"input {step}")
    runner.step(m, supplied_T, index=step, ids=ids)
```

Use a separate replay for each step size. The first input at simulation
time zero has index 0. If 5000 steps have already consumed random fields,
start at index 5000 and position the source at that index separately.
The replay checks the row labels, local index, state, device, FP32 layout
and finite values. It cannot infer the physical units or detect swapped
tensor contents with unchanged labels. Save the actual initial states,
field hashes and reference samples. After a failed update rebuild from
the last accepted state. `graph_step_` is a lower-level CUDA graph primitive
without value, progress or identity checks. Use a separate instance and
own those checks outside the graph.

## Optional MuMax3 input adapter

The caller supplies a trusted absolute cuRAND library path on a CUDA
system with PyTorch and NumPy. The package neither bundles nor locates
a vendor library. Record the library version, SHA-256, CUDA device,
generator settings, component order, timestep and initial offset. This
recipe targets uniform materials in one layer, a fixed timestep and the
stock pseudo-default generator. A seed alone does not imply a match.

```python
import torch
from maglanes.curand import CurandPlanes
from maglanes.common import stock_sigma

rng = CurandPlanes(library_path, nx=16, ny=16)
sigma = stock_sigma(dt_s=5e-15, cell_m=(1.25e-9, 1.25e-9, 1e-9),
                    alpha=.01, temperature_K=300., ms_A_m=1.1e6)
z = torch.empty((1, 3, 16, 16), dtype=torch.float32, device="cuda")
with rng.generator(917000000) as draw:
    draw(z)                       # three separate plane calls
    first_T = z.mT * sigma        # [time,3,y,x] to [time,3,x,y]
```

Use one generator per independent row and stack rows in the exact ID
order. A plane must have an even number of elements. Keep the generator
on its creation device and stream. To request packed calls, first run
`rng.check_chunk(seed, steps=50, blocks=20)` on that grid and version,
then use `rng.generator(seed, packed=True)` with matching chunks. A failed
check means to retain separate plane calls. Tests on a finite prefix
cannot guarantee later offsets. Compare against saved stock B_therm
before the first step, across chunk boundaries, and near the end. A
saved field after k steps can correspond to input k, indexed from zero.
Recheck offsets if changing the reference solver, sampling logic or dt.

## What to report

Pair the stock observable S with the replay C from the same loaded state
and thermal fields. Use a third run I with fresh keys and the same
replay arithmetic. Summarize C−S, I−S and I−C by independent thermal
parent. In the variance of I−S retain twice the covariance of C−S and
I−C. This measures an implementation discrepancy under a particular
coupling. It cannot establish timestep convergence, equilibrium,
production-generator equivalence or a switching probability.
