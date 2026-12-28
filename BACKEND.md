# Single-layer solver and numerical conventions

## Geometry and charge integration

The magnetic region is a full rectangular layer or a cell-centre mask. Magnetization is dimensionless, fields are in tesla, cells are rectangular and all magnetic cells have full volume. The easy axis in the examples is +z. Periodic images, thickness discretization, partially filled cells, real-space disorder, Oersted fields and electric circuits are outside the scope of these solvers.

A source magnetized along coordinate k creates opposite unit surface charges on the two faces normal to k. The field averaged over the destination cell is the sum of displacement vectors divided by the cube of their lengths, weighted by signed surface area and divided by 4π. The spatial convolution acts on μ₀ M_s m. At zero separation the diagonal has negative sign.

The reference discretization uses midpoint densities based on the nearest surface separation, or the smallest cell dimension for touching cells. For each axis, round cell length divided by target spacing to the nearest positive integer n. The target spacing is the separation divided by the accuracy parameter (6 for the examples). Each source face has twice as many subdivisions in each tangential direction as the volume rule. This choice is for agreement with the [MuMax3 convention](https://github.com/mumax/3/blob/f656494b29516bead825b444b1f0b38c6e6c7dbf/mag/demagkernel.go).

[demag.py](maglanes/physics/demag.py) evaluates a product distribution instead of enumerating all pairs of volume and face points. For a tangential axis in cell-width units the offsets are

    ((i + 1/2) / n) − ((j + 1/2) / (2n)),    0 ≤ i < n, 0 ≤ j < 2n.

The number of occurrences of each offset follows from convolving an alternating array 1,0,…,1 with an array of 2n ones. Divide those counts by 2n². The normal direction has 2n signed offsets ±(i + 1/2)/n with opposite weights ∓1/n. Multiplying the three one-dimensional distributions and the face area gives the integration weights. Computation is in FP64 in units of the smallest cell width, for one quadrant. Reflection reverses the sign of the xy entry across either coordinate and leaves the diagonal unchanged. Odd contributions on the symmetry axes vanish exactly. Coincident cells need no point singularity treatment because the normal offsets are nonzero.

The xy and yx entries share one plane. Terms coupling x or y to z vanish by reflection in this layer. Four FP32 planes are padded to (2 Nx, 2 Ny) and transformed. Only the spatial dimensions of [batch, component, x, y] are FFT axes. Material and thermal parameters remain lane-specific. Tests independently sum all midpoint pairs for an anisotropic cell, check an edge impulse against real-space convolution and verify that an empty lane stays empty even with dirty scratch space. These checks test the specified quadrature. They do not bound the physical error of using a finite grid.

## Fields and stepping

The transparent Torch path evaluates demagnetization, nearest-neighbour exchange, interfacial DMI, uniaxial anisotropy, external field, thermal field and Slonczewski torque. Missing magnetic neighbours receive a free-boundary extrapolation. With zero DMI the ghost equals the central spin. The injection mask multiplies the current only. The readout mask selects cells only at observation. An unoccupied cell cannot supply exchange or stray-field sources.

The CUDA specializations precompute per-lane coefficients, fuse local fields and predictor/corrector arithmetic, and replay a fixed number of two-stage Heun steps. An unnormalized prediction is used for the second torque. Each accepted state is normalized. One thermal field is shared by the two torque evaluations. Standard deviation is sqrt(2 k_B α T / (γ_LL V M_s Δt)). Coupled coarse steps average 1, 2, 4 or 8 fields on a fine time grid. Each stage key encodes study, condition, repeat and stage, with the counter tied to local time and cell. Different keys identify separately assigned random streams. They do not prove statistical independence. Use the same fine interval for a paired step-size experiment and new IDs for independent samples.

The torch adapter also provides the earlier update order as an explicit option. The native disk and film GPU paths use the reference-style order. Exact long-time equality is not promised across different FFT plans, devices or arithmetic implementations. Always test time-step sensitivity for the intended physical observable.

## Cost and scope

A CPU-only installation can plan and inspect data. Full Torch on CPU can run the small unfused examples. The fast path requires CUDA, GPU PyTorch and Triton. The first CUDA invocation can compile kernels. Steady-state measurements must keep compilation separate from graph capture, initialization and file I/O. Test the complete process as well as the warm interval. No speed or convergence guarantee is made for other platforms.
