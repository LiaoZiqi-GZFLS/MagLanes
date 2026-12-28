# Code origins and scientific references

MagLanes is distributed under the [MIT License](LICENSE). The original [MIT notice for mumax3-opt](LICENSE.mumax3-opt) is retained with the three adapted modules listed below. External software and scientific publications retain their own licenses.

## Material carried into the package

The following modules adapt [Ziqi Liao's mumax3-opt](https://github.com/LiaoZiqi-GZFLS/mumax3-opt/tree/b198c0c092384f4486e50060ccaaaea8e1f5dada), revision b198c0c092384f4486e50060ccaaaea8e1f5dada. The original MIT notice and grant are reproduced in [LICENSE.mumax3-opt](LICENSE.mumax3-opt).

| Packaged module | Input at the fixed revision | Scope |
|---|---|---|
| maglanes/physics/params.py | batchsolver/params.py | FP32 coefficient construction for uniform material per lane |
| maglanes/physics/philox.py | batchsolver/philox.py | Torch reference streams and Gaussian transformation |
| maglanes/physics/philox_triton.py | batchsolver/philox_triton.py | GPU thermal draw only, without the old entry points or integrator |

MagLanes implements the integration, scheduling, geometry and output routines in this repository. A common stencil handles the disk and rectangular film. The package has no runtime dependency on mumax3-opt.

## Implementation references

- [Vansteenkiste et al., The design and verification of MuMax3](https://doi.org/10.1063/1.4899186) and [MuMax3 at f656494](https://github.com/mumax/3/tree/f656494b29516bead825b444b1f0b38c6e6c7dbf) supply reference conventions and numerical comparisons. No MuMax3 source, binary, patch, precomputed kernel, library or cache is included. The packaged demagnetization construction derives the equivalent midpoint rule via counts of coincident displacement pairs. Details and scope are in [BACKEND.md](BACKEND.md).
- [Salmon et al., Parallel random numbers: as easy as 1, 2, 3](https://doi.org/10.1145/2063384.2063405) describes the counter-based generator family. The Torch and Triton routines originate in the MIT project identified above. No Random123 headers or test tables are distributed.
- The 2D four-plane convolution also appears in [MuMax+](https://github.com/mumax/plus). MagLanes uses spatial PyTorch transforms and its own batched spectral product. No MuMax+ source or adaptive step controller is included.
- [Das et al.](https://www.nature.com/articles/s44306-026-00137-z) motivates the disk protocol. The examples specify their own binary geometry, time grid and readout. No paper figures, published data or weights are bundled.

NumPy, PyTorch, Triton, the NVIDIA driver, CUDA and optional cuRAND come from the user's environment. They are not part of the source archive or wheel. Standard physics calculations do not require a MuMax3 executable, an external random number DLL or a source checkout.
