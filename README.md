# Sparse conjugate gradients with Kokkos

## Tuned Kokkos vs. LFortran

On the Ryzen 9 9955HX, **GCC with eight-row sliced ELL beat LFortran at all
five core counts on blocked Jacobi**. On one core, Kokkos went from 127.4 ms
to 76.0 ms with tuned CSR and to 51.3 ms with sliced ELL. The last step is
a change of sparse storage format, not just compiler flags. LFortran still
uses CSR. All implementations solve the same system to the same tolerance.

**Blocked Jacobi CG, 384×384 graph** — median milliseconds per solve, five
timed solves after one warmup. Lower is better.

| Cores | Original GCC | GCC CSR | GCC SELL | Clang SELL | LFortran LLVM 23 |
|---:|---:|---:|---:|---:|---:|
| 1 | 127.385 | 76.003 | **51.269** | 62.133 | 66.070 |
| 2 | 72.111 | 43.602 | **29.061** | 54.473 | 36.698 |
| 4 | 35.331 | 21.258 | **14.370** | 31.275 | 18.099 |
| 8 | 18.298 | 11.018 | **7.714** | 20.779 | 9.714 |
| 16 | 12.255 | 7.032 | **5.301** | 15.779 | 6.400 |

Across all 65 cases, the same GCC SELL binary beat the original GCC fast-math
build in **64/65** (1.68× geometric-mean speedup), tuned GCC CSR in **63/65**
(1.34×), Clang SELL in **60/65** (1.63×), and LFortran in **46/65**
(1.18×). Each speedup is the geometric mean of the other column's median
divided by GCC SELL's median, with equal weight per case. Thirteen comparisons
with LFortran were within a factor of 1.03 in either direction. Treat close
results as approximate on this single host.

The advantage over LFortran was larger on the graph (1.36×, 27/30 wins)
than on the thermal2 mesh (1.05×, 19/35). On grouped thermal2 Jacobi, GCC
SELL took 313.2 ms vs. LFortran's 393.5 ms on one core, but 143.3 vs.
141.5 ms on 16 cores. The only regression against original GCC was 16-core
RCM `delta`: 110.1 ms vs. 105.8 ms.

[Full sweep (CSV, ms)](tuned-results.csv) · [Tuning and reproduction](#kokkos-tuning)

## Earlier LLVM 23 results with the original Kokkos code

On an AMD Ryzen 9 9955HX, **one LFortran build with four compiler changes
had the lowest median solve time in all 65 comparisons** against Kokkos,
GFortran and Flang. Across 13 problem/solver combinations at 1, 2, 4, 8 and
16 cores, its geometric-mean speedup over the fastest competitor in each
case was **1.24×**. Two margins were below 3%. This is a result for this
machine and workload, not a claim about other CPUs or sparse matrices.

**Blocked Jacobi CG, 384×384 graph** — median milliseconds per solve after
one warmup, five timed solves. Lower is better. Kokkos best is the lower
median of the standard and `-ffast-math` builds.

| Cores | Kokkos best | GFortran | Flang | LFortran (LLVM 23) |
|---:|---:|---:|---:|---:|
| 1 | 126.203 | 72.349 | 90.702 | **65.994** |
| 2 | 70.716 | 104.206 | 50.691 | **37.101** |
| 4 | 35.421 | 104.733 | 25.503 | **18.381** |
| 8 | 18.103 | 104.352 | 14.165 | **10.080** |
| 16 | 11.013 | 104.394 | 9.898 | **6.848** |

[Compiler revisions, results and reproduction](llvm23.md) ·
[All 65 comparisons (CSV, ms)](llvm23-results.csv)

## Fortran

Original LLVM 11 run: [timing tables](comparison.md) ·
[Fortran data](fortran-results.csv) · [Kokkos reference](results.csv)

`solve.f90` implements all six variants in Fortran 2023. Each original Kokkos
parallel loop corresponds to a `do concurrent` loop, using `reduce` for
scalar products and `local` for row temporaries. The inner CSR traversal
is serial within a row, and each CG iteration depends on the preceding one.
There are no OpenMP directives. `benchmark.f90` loads the same CSR, RHS and
exact solution as C++, converts indexing to one-based, precomputes the
inverse diagonal and, if needed, checks and packs the signed offsets.

First follow **Building** and **Real mesh** below. Use a separate LFortran
checkout with its `llvm11` Pixi compiler built. From the benchmark directory:

```sh
pixi run bash build-fortran.sh
LF=../lfortran-28
CG=$PWD
(cd "$LF" && pixi run -e llvm11 bash "$CG/build-fortran.sh" lfortran)
pixi run python compare.py > fortran-results.csv
pixi run python report.py > comparison.md
```

The default benchmark Pixi environment supplies GFortran 16.2.0 and Flang
23.1.7. Both use `-O3 -march=native`. Flang maps `do concurrent` to host
OpenMP with `-fopenmp -fdo-concurrent-to-openmp=host`. For GFortran, the
one-core binary is serial. At 2–16 cores `-ftree-parallelize-loops=N` builds
a separate binary per core count. Inspect `build/gnu/loops-N.log`: GCC
parallelized only four solver vector updates, not the sparse matrix product
or reductions. The requested team size is not the number of cores doing
useful work throughout a solve.

LFortran 0.70.0-49-g4e5690e005 (LLVM 11.1.0) uses `--fast --openmp` with
the LLVM OpenMP runtime in its own Pixi environment. This is CPU execution,
not GPU offload. Both Flang and LFortran use the same OpenMP-enabled binary
even at one thread. Compiler optimization and floating-point policies differ.

`compare.py` runs all six variants on a small graph first, then follows
the cases in `results.csv`, with the same OpenMP places, problem sizes,
warmup and repeat counts. The serial GFortran binary does not use OpenMP,
so the OS chooses its CPU. The Fortran timer uses 64-bit `system_clock`
around the solve only. Unlike the original C++ run, the driver verifies
**each** measured solution outside the timer, not just the last. The CSV
records maximum errors and the observed iteration range since parallel
reduction order can change the iteration at which the tolerance is met.
The Kokkos `-ffast-math` run was separate from the earlier Fortran runs on
this machine. Small timing differences are not conclusive.

## Local results (original Kokkos runs)

AMD Ryzen 9 9955HX, two 32 MiB L3 caches, GCC 16.2, Kokkos 5.3.1 OpenMP.
Each cell shows the faster five-solve median in milliseconds from the
[default](results-before-fast-math.csv) and [fast-math](results.csv) builds.
The 1→16 ratio uses those selected medians, which may come from different
builds. [Full tables](comparison.md) show both measurements alongside the best.

| Problem / order / solver | 1 | 2 | 4 | 8 | 16 | 1→16 |
|---|---:|---:|---:|---:|---:|---:|
| Graph spatial plain | 204.88 | 107.87 | 53.37 | 18.18 | 11.87 | 17.26× |
| Graph spatial Jacobi | 201.88 | 104.28 | 51.41 | 17.89 | 11.18 | 18.05× |
| Graph shuffled Jacobi | 219.82 | 136.01 | 69.22 | 35.57 | 26.74 | 8.22× |
| Graph blocked plain | 113.98 | 64.41 | 33.52 | 18.15 | 12.90 | 8.83× |
| Graph blocked Jacobi | 126.78 | 70.04 | 35.62 | 18.13 | 10.76 | 11.78× |
| Graph blocked hybrid | 127.98 | 71.05 | 36.17 | 18.54 | 11.07 | 11.56× |
| Mesh original plain | 729.42 | 443.33 | 234.55 | 188.66 | 176.85 | 4.12× |
| Mesh grouped plain | 490.18 | 238.66 | 166.00 | 149.47 | 142.53 | 3.44× |
| Mesh grouped fused | 577.94 | 300.29 | 186.19 | 151.85 | 133.23 | 4.34× |
| Mesh grouped delta | 586.12 | 294.02 | 167.59 | 129.16 | 102.56 | 5.71× |

The 384×384 graph (147,456 unknowns, 1,255,796 entries) fits in L3.
Spatial Jacobi shows the strongest scaling, but the shortest 16-core solve
is blocked Jacobi. Speedups above 16× can reflect cache effects and run
variation; they do not indicate more than 16 physical cores.

The mesh (1,228,045 unknowns, 8,580,313 entries) exceeds L3.
At 16 cores the grouped delta solve is 1.72× faster than original plain CG
with the same 68 iterations. The additional preprocessing measured 281 ms
for RCM plus 206 ms for grouping from RCM, so allow at least seven solves
to amortize that work, before index packing or per-RHS reordering.
At 1–4 cores grouped plain is faster. STREAM triad measured 38–41 GB/s
across the five thread counts (upstream Kokkos STREAM, best of 20, not a
CG throughput measurement). These are comparisons within Kokkos only.

## Building

Run from this directory on Linux with Pixi. The sibling `../kokkos` checkout
is [Kokkos 5.3.1](https://github.com/kokkos/kokkos/releases/tag/5.3.1).

```sh
# Only on a fresh machine:
git clone --depth 1 --branch 5.3.1 https://github.com/kokkos/kokkos.git ../kokkos
pixi run kokkos
pixi run build

# Additional builds for the tuned comparison:
pixi run build-csr
pixi run kokkos-clang
pixi run build-clang
pixi run ctest --test-dir build --output-on-failure
```

The first task installs a Release build with OpenMP under `install/`.
Native tuning is for this machine; rebuild on a new CPU. The solver uses
Kokkos Core, not Kokkos Kernels. Python is only for setup and launching runs.

## Kokkos tuning

`build/cg` (GCC 16.2) and `build/clang/cg` (Clang 23.1.7) use the same
eight-row **SELL-C-σ** layout. `build/csr/cg` uses GCC and the same tuned
solver with one row per slice, no row sorting and no padding (CSR).

- **Storage:** within each 512-row window, schedule rows in order of length.
  Pack eight rows at a time, interleaving their first entries, then their
  second entries, and so on. Pad short rows with zeros. This exposes eight
  independent sums without intrinsics. Restore the original row index on
  output; column numbers, vectors and the verification matrix never change.
  `delta` and `split` still use checked 16-bit offsets from the original row.
- **Reductions:** on the host, accumulate residual norms over up to 256
  consecutive elements before updating the Kokkos reduction. Reuse each
  consumed `Ap` slot for the preconditioned residual instead of streaming
  another vector. Use 32-bit Kokkos range indices.
- **Flags:** both use `-O3 -march=native -mtune=native -fopenmp`. Only
  `solver.cpp` gets `-ffast-math -fno-finite-math-only`, retaining nonfinite
  checks. Clang also uses `-fno-unroll-loops`, which helped the eight-row
  kernel. Setup and final verification are compiled without fast math.
  Each compiler has its own Kokkos 5.3.1 OpenMP build.

We screened standard and fast math, vector width preferences, unrolling,
vectorization, GCC LTO, tile sizes and slice heights on subsets of the suite.
To explore another layout, configure a separate build with
`-DCG_SLICE_HEIGHT=1`, `2`, `4`, `8`, `16` or `32`. Use `-DCG_FAST_MATH=OFF`
for standard math. Packing is untimed, so these results are most relevant
when the same matrix is reused.

To repeat the comparison, first prepare the [mesh](#real-mesh), then build
the [four-change LFortran executable](llvm23.md#how-to-reproduce) using the
same Fortran sources. Build the original GCC fast-math driver separately:

```sh
mkdir -p build/original
git archive 0a62f73 CMakeLists.txt cg.cpp thermal.hpp | tar -x -C build/original
pixi run cmake -S build/original -B build/original/out -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DKokkos_ROOT="$PWD/install"
pixi run cmake --build build/original/out
pixi run python tune.py build/original/out/cg build/csr/cg build/cg \
    build/clang/cg build/lf/cg > rerun-tuned.csv
```

`tune.py` follows the cases in `results.csv`, rotating which executable
runs first on each row. The five columns are fixed builds, not per-case
minima. The original column is GCC with fast math, not the better of two
historical medians. The original LLVM 11 and LLVM 23 tables use separate runs.

## Real mesh

[Schmid/thermal2](https://sparse.tamu.edu/Schmid/thermal2) is Dani Schmid's
unstructured steady-state heat FEM matrix K. We solve a **different**, shifted
problem `(K + 0.1 I)x = b`, analogous to an implicit time step with identity
mass. This bounds the condition number for a short repeatable benchmark.
The manufactured RHS is not the collection's original load.

```sh
mkdir -p data
curl -fLsS https://suitesparse-collection-website.herokuapp.com/MM/Schmid/thermal2.tar.gz -o data/thermal2.tar.gz
echo '02934a4b642b6829c33517e0b801b60ea894a6552c6cd7e3db6c709c776434ce  data/thermal2.tar.gz' | sha256sum -c -
tar -xzf data/thermal2.tar.gz -C data thermal2/thermal2.mtx
pixi run python prepare.py
```

## Running

```sh
# One solve configuration: 1 warmup, then 5 timed solves, 8 physical cores
OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread pixi run ./build/cg mesh grouped delta 5
OMP_NUM_THREADS=1 OMP_PROC_BIND=false pixi run ./build/cg --header

# Strong scaling: 1, 2, 4, 8, 16 cores. Use --cores 4 8 to select a subset.
pixi run python sweep.py mesh grouped delta split
pixi run python sweep.py 384 blocked plain jacobi hybrid

# Run the same cases as results.csv with the current build
pixi run bash benchmark.sh > rerun.csv
```

`sweep.py` uses Linux sysfs to pin one thread to each physical core, balancing
across L3 caches unless `--compact` is set. It uses separate processes, not
concurrent jobs. For another platform run `cg` with its native thread settings.
The kernel code uses the default Kokkos execution space; only OpenMP was tested.

`thermal` is collection order, `rcm` applies reverse Cuthill-McKee, and
`grouped` further sorts rows by length within windows of 512. All permutations
apply to both rows and columns, the RHS and the known solution.

An integer side length selects a jittered 2D geometric graph. Each point is
displaced by up to 0.4 in each direction, pairs within 1.65 are connected with
weight `1/(0.25 + distance²)`, and the operator is the graph Laplacian plus
`0.02 I`. `spatial` is grid cell order, `blocked` locally groups by row length,
and `shuffled` randomly renumbers the same graph. The jitter, permutation and
manufactured solution are deterministic.

| Variant | Work per iteration |
|---|---|
| `plain` | Textbook CG, six separate Kokkos kernels |
| `fused` | Three: SpMV and dot; x, r and norm; search direction |
| `jacobi` | Fused PCG with cached inverse diagonal and simultaneous reductions of rᵀr and rᵀz |
| `delta` | Fused CG with exact signed 16-bit column offsets from each row; rejects matrices outside this range |
| `split` | Same compressed CG, but compute pᵀAp separately from SpMV |
| `hybrid` | Same Jacobi PCG, but compute pᵀAp separately from SpMV |

The Kokkos driver's CSV reports a median and minimum in seconds, not throughput.
Timed work includes zeroing the guess, initialization, all iterations and
the final fence. Excludes generation, reordering, index conversion, allocation,
inverse diagonal setup, transfers, one warmup solve, and final host verification.
Every solve uses the Euclidean residual relative to the RHS, tolerance `1e-8`.
The host recomputes `b - Ax` for the final solution using the original 32-bit
CSR and checks the solution against the manufactured answer.

The compressed format reduces bytes read in the hot loop:
the program retains the original indices for validation and comparison. The
reordering cost makes these options most useful when solving repeatedly with
the same sparsity pattern.

## Design references

- [Kokkos Kernels PCG](https://github.com/kokkos/kokkos-kernels/blob/develop/perf_test/sparse/KokkosSparse_pcg.hpp):
  baseline decomposition into SpMV, dot products and vector updates.
- [Kokkos gather](https://github.com/kokkos/kokkos/tree/5.3.1/benchmarks/gather):
  distinguish cache-resident, streaming and irregular indirect accesses.
- [miniFE](https://github.com/Mantevo/miniFE): time a solver relevant to
  unstructured implicit finite elements, not only a single microkernel.
