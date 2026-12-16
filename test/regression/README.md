# Correctness regression checks

Run these commands from the repository root:

```bash
python3 test/regression/check_numerics.py
python3 test/regression/check_mpi.py
python3 test/regression/check_cuda_host.py
```

## Numerical kernels

`check_numerics.py` requires Python 3, NumPy and a C++17 compiler (`g++` by
default). It compiles the production CUDA numerical kernels as host C++ and
extracts the production MPI interpolation/spreading functions. It checks:

- Four-point kernel partition of unity, force sums and the adjoint identity.
- Integer and fractional particle positions, periodic boundaries, thin grids
  and a decomposition into MPI slabs.
- Hermitian symmetry on the retained half-spectrum boundary planes, zero and
  self-conjugate modes, and independence of emulated thread traversal order.
- The exact covariance of all three components: independent Gaussian inputs
  are replaced by basis vectors, then `B B^T` is compared against an independently
  assembled periodic finite-difference Laplacian. No Monte Carlo tolerance is
  needed.
- The divergence-free, orthogonal projection and the explicit diffusion step.

To reproduce failures in the original revision:

```bash
python3 test/regression/check_numerics.py --ref 4aa96bb4414fc65ad40859a9771f8ced22c94c0c
```

That command is expected to fail the interpolation and half-spectrum checks.

## MPI communication

`check_mpi.py` additionally requires a working MPI C++ compiler and launcher
(`mpicxx` and `mpirun` on `PATH`). It compiles the production MPI helper methods
and runs real MPI processes. FFTW and LAMMPS are unnecessary for this focused
test. Gaussian inputs are supplied as basis vectors to check the exact
covariance after real cross-rank communication.

The default process counts are 1, 2, 3 and 5. Four small grids cover even and
odd dimensions, empty real-space and frequency-space slabs, pressure padding,
batched noise layout, local conjugate pairs and pairs on different ranks.
Override the process counts with `--ranks 1,2,4` if needed.

## CUDA host adapter

`check_cuda_host.py` requires Python 3 and `g++`. It compiles production host
code with API test doubles and AddressSanitizer/UndefinedBehaviorSanitizer.
It checks forced LAMMPS array reallocation, periodic image counters and
coordinate synchronization, different box origins, zero particles, per-atom
mass, 64-bit timesteps, disjoint particle/fluid random sequences, MPI lifetime
and rejection of multiple MPI processes by the CUDA executable.

These host tests do not execute CUDA kernels on a GPU or use cuFFT/cuRAND.
Native builds and end-to-end MPI/LAMMPS runs are separate checks. A CUDA build,
GPU execution and device memory/race checks remain necessary when validating
on a target GPU.
