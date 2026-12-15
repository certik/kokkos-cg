# Sparse conjugate gradients with Kokkos

## Four Fortran layouts vs. four Kokkos builds

**LFortran won 48/65 cases**, including 37/39 at 4–16 physical cores and
all 21 mesh cases in that range. Kokkos led 15/26 at one and two cores.
[All eight medians in milliseconds](edge-results.csv) ·
[Fortran layouts](#fortran-layouts) · [Compiler setup](#reproducing-the-six-pr-comparison)

| Cores | LF wins | Geometric mean speedup | Blocked Jacobi: Kokkos ms | LF SELL ms |
|---:|---:|---:|---:|---:|
| 1 | 5/13 | 0.990× | 47.164 | 43.537 |
| 2 | 6/13 | 0.986× | 26.530 | 25.268 |
| 4 | 12/13 | 1.128× | 12.964 | 12.329 |
| 8 | 13/13 | 1.239× | 7.193 | 6.461 |
| 16 | 12/13 | 1.293× | 4.682 | 5.014 |
| All | **48/65** | **1.120×** | | |

Ryzen 9 9955HX, one warmup and five timed solves per case and option
(2,600 timed solves). Each row compares the lowest median of the four GCC
Kokkos builds (CSR, native SELL, generic SELL, wide SELL) with the lowest
median of four layouts in one six-patch LFortran LLVM 23 executable.
Speedup is the geometric mean of Kokkos time divided by LF time. This is
per-case selection, not an automatic policy. Fixed SELL alone won 33/65
against the Kokkos minimum (1.004×). LF led by more than 1.03× in 36 cases,
Kokkos in 10, with 19 inside that band.

The new `edges` layout was fastest among the Fortran options in 18 cases,
SELL in 44 and `symmetric` in three. **Excluding `edges` from this same run**
gives 42/65 and 1.070×, so six additional wins are attributable to the
layout. The earlier 38/65 sweep was a separate run. Graph results were
23/30 (1.034×), mesh 25/35 (1.201×). Eight-core grouped delta took
64.263 ms vs. 108.739 ms (1.69×), while four-core thermal plain was
nearly tied at 163.154 vs. 163.457 ms.

A [21-solve repeat](edge-repeat.csv) of 16-core blocked Jacobi reversed
the result: LF SELL 4.414 ms vs. the best of four Kokkos builds at
4.670 ms. Neither this repeat nor the [earlier three-row screen](edge-four.csv)
replaces any primary measurement.

The first run stopped at row 13 under the default one-CPU guard. We
restarted from row one with a two-CPU in-run limit, keeping the same
pre-run idle check. All 65 rows passed on their first attempt in that run.
To reproduce the full comparison with the current source:

```sh
pixi run python tune.py --layouts --symmetric --edges --guard --max-other-cpus 2 \
    --tuned build/generic/cg --wide build/wide/cg \
    build/csr/cg build/cg build/lf/cg > edge-results.csv 2> edge-load.log
```

## Previous comparison: packed Fortran and symmetric tiles (`faa5b1d`)

**Blocked Jacobi CG, 384×384 graph**, Ryzen 9 9955HX. Median milliseconds
per complete solve, five solves after one warmup. Lower is better.

| Cores | Kokkos best | LF SELL, lock | LF SELL, atomic | LF speedup vs. Kokkos |
|---:|---:|---:|---:|---:|
| 1 | 44.534 | 42.441 | **42.140** | 1.057× |
| 2 | 26.455 | **25.207** | 25.614 | 1.033× |
| 4 | 13.618 | **12.142** | 12.354 | 1.102× |
| 8 | 7.019 | 6.681 | **6.504** | 1.079× |
| 16 | 5.132 | 5.051 | **4.496** | 1.141× |

[All eight columns (CSV, ms)](symmetric-results.csv) ·
[Layouts](#fortran-layouts) · [Reproduction](#reproducing-the-six-pr-comparison)

Kokkos best is the lowest median of GCC CSR and three GCC SELL builds:
native, generic scheduling and **32-row `-mgather`**, now run on all 65
cases. LFortran uses LLVM 23 and the previous five compiler patches plus
[PR #20754](https://github.com/lfortran/lfortran/pull/20754), which combines
parallel scalar sums with atomic adds under `--fast`. The lock column is a
same-source control, **not** a candidate for the LF speedup. On SELL alone,
the compiler change gave 1.007× overall and 1.052× at 16 cores; it won only
28/65 medians. Most gains come from the new Fortran layouts.

| Cores | LF best vs. Kokkos best | Geometric mean (Kokkos ms / LF ms) |
|---:|---:|---:|
| 1 | 5/13 | 0.986× |
| 2 | 5/13 | 0.977× |
| 4 | 4/13 | 1.005× |
| 8 | 11/13 | 1.132× |
| 16 | 13/13 | 1.272× |
| All | **38/65** | **1.069×** |

Both sides select the best measured option per case, not an automatic
runtime policy. One Fortran executable provides CSR, packed SELL and
the symmetric layout. SELL won all 30 **within-Fortran** graph comparisons;
symmetric tiles won all seven 16-core mesh comparisons. On grouped thermal2
at 16 cores, symmetric plain CG took 78.789 ms vs. Kokkos's 125.782 ms.
At two cores, wide Kokkos won every grouped case. Overall, 31 cases favored
LF by more than 1.03×, 12 favored Kokkos by more than 1.03×, and 22 were
inside that band. This is a descriptive threshold, not a significance test.

With **fixed builds**, LF SELL beat GCC native SELL 45/65 (1.048×),
generic SELL 42/65 (1.033×), wide SELL 44/65 (1.087×), and CSR 62/65
(1.381×). Against the per-case Kokkos minimum, fixed LF SELL won 27/65
(0.999×) and fixed symmetric storage won 13/65 (0.500×). The latter is
deliberately specialized for bandwidth-limited multicore solves.

An [independent repeat](symmetric-repeat.csv) compared LF SELL with the
winning Kokkos executable from each selected row, not a new minimum.
Blocked Jacobi stayed ahead on all five core counts (21 solves each);
one-core hybrid reversed to a narrow LF lead. Wide Kokkos won four of
five one-core grouped mesh repeats (11 solves each). No repeat replaces
a measurement in the main sweep.

## Packed Kokkos vs. optimized LFortran (previous round, `f7c4329`)

**Blocked Jacobi CG, 384×384 graph**, Ryzen 9 9955HX. Median milliseconds
per complete solve, five timed solves after one warmup. Lower is better.

| Cores | GCC CSR | GCC SELL native | GCC SELL generic | LF CSR | LF SELL |
|---:|---:|---:|---:|---:|---:|
| 1 | 56.758 | 46.354 | **45.161** | 67.385 | 46.359 |
| 2 | 31.797 | 27.361 | **26.134** | 36.621 | 26.770 |
| 4 | 15.649 | 14.761 | **12.944** | 17.831 | 13.250 |
| 8 | 8.290 | 7.164 | **6.895** | 9.511 | 6.965 |
| 16 | 5.641 | 4.917 | **4.750** | 6.239 | 4.914 |

[All five builds (CSV, ms)](packed-results.csv) · [Kokkos tuning](#kokkos-tuning)

Both GCC SELL builds use `-march=native`. The only difference is
`-mtune=generic` instead of `-mtune=native` on `solver.cpp`. The CPU
instruction set stays the same; GCC changes its scheduling and cost
estimates. Both LF columns use the same [five-PR LLVM 23 build](#fortran-sell).

Across the 65 cases, **one fixed generic-tuned Kokkos build won 51**
against the faster LFortran layout per case. Allowing the faster of the two
Kokkos SELL builds as well raised that to **57**, not a clean sweep.
For each case divide the smaller LFortran time by the indicated Kokkos
time, then take the geometric mean. No extra credit for large problems.

| Kokkos vs. faster LF layout | Lower median | Speedup | Lead > 1.03× | Within 1.03× | Behind > 1.03× |
|---|---:|---:|---:|---:|---:|
| Native SELL | 42/65 | 1.032× | 31 | 26 | 8 |
| Generic SELL | 51/65 | 1.030× | 34 | 26 | 5 |
| Faster SELL per case | 57/65 | 1.054× | 42 | 22 | 1 |
| Faster SELL, graph only | 27/30 | 1.065× | 20 | 10 | 0 |
| Faster SELL, mesh only | 30/35 | 1.045× | 22 | 12 | 1 |

The margins on blocked Jacobi are small. A separate [21-solve repeat](packed-repeat.csv)
favored generic Kokkos at four core counts, with LFortran narrowly ahead
at four cores (13.263 vs. 13.290 ms). The 16-core generic spatial plain
outlier (13.470 ms) fell to 6.767 ms on repeat. These rechecks did not
replace any medians in the five-solve sweep. The 1.03× band is descriptive,
not a significance test.

**Separate low-core mesh experiment.** On grouped thermal2, wider slices
and GCC's `-mgather` beat LF SELL in [all six follow-up cases](packed-wide.csv):
plain, fused and Jacobi on one and two cores. One-core fused took 283.828
vs. 314.062 ms (nine timed solves after one warmup). This is a targeted
experiment, not a third choice in the aggregate above. The source is ordinary
Kokkos C++; this compiler flag is specific to the x86 test platform.

```sh
pixi run cmake -S . -B build/wide -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DKokkos_ROOT="$PWD/install" -DCG_SLICE_HEIGHT=32 \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -mgather'
pixi run cmake --build build/wide
pixi run python sweep.py mesh grouped plain fused jacobi --binary build/wide/cg --cores 1 2 --repeats 9
```

## Previous Fortran and compiler codesign

**Blocked Jacobi CG, 384×384 graph**, Ryzen 9 9955HX. Median milliseconds
per complete solve after one warmup, five timed solves. Lower is better.
The two Fortran SELL columns use **identical Fortran source**. The only
difference is [LFortran PR #20753](https://github.com/lfortran/lfortran/pull/20753).

| Cores | Kokkos GCC CSR | Kokkos GCC SELL | LF CSR | LF SELL before | LF SELL after |
|---:|---:|---:|---:|---:|---:|
| 1 | 56.525 | 51.595 | 65.618 | 92.974 | **47.438** |
| 2 | 31.754 | 29.014 | 36.369 | 50.881 | **26.748** |
| 4 | 15.709 | 14.410 | 17.812 | 24.807 | **13.077** |
| 8 | 8.296 | 7.774 | 9.562 | 12.942 | **6.943** |
| 16 | 5.731 | 5.916 | 6.235 | 8.316 | **4.866** |

[All timings (CSV, ms)](codesign-results.csv) · [How to reproduce](#fortran-sell)

An independent 21-solve check in descending core order also favored
Fortran SELL at every core count. At 16 cores the gap narrowed to 4.989
vs. 5.244 ms for Kokkos SELL; at one core it was 46.937 vs. 50.812 ms.
The table and aggregate ratios use only the original five-solve sweep.

One fixed Fortran SELL build beat the faster of the two GCC Kokkos builds
in **43 of 65** cases, including all 15 blocked graph cases. The overall
advantage was modest. The larger thermal2 mesh was effectively tied,
and Fortran CSR was faster than Fortran SELL on all five 16-core grouped
mesh cases. The timing comparison excludes packing, so it is most relevant
when the matrix is reused.

| Fortran SELL after #20753 vs. | Lower median | Geometric-mean speedup | Lead > 1.03× | Within 1.03× | Behind > 1.03× |
|---|---:|---:|---:|---:|---:|
| Same Fortran SELL before #20753 | 58/65 | 1.386× | 49 | 14 | 2 |
| Same compiler, Fortran CSR | 50/65 | 1.264× | 48 | 4 | 13 |
| Kokkos GCC CSR | 56/65 | 1.267× | 49 | 9 | 7 |
| Kokkos GCC SELL | 43/65 | 1.029× | 27 | 26 | 12 |
| Faster Kokkos per case | 43/65 | 1.026× | 27 | 26 | 12 |
| Faster Kokkos, graph only | 25/30 | 1.068× | 21 | 8 | 1 |
| Faster Kokkos, mesh only | 18/35 | 0.991× | 6 | 18 | 11 |

Speedup is the geometric mean of the comparison time divided by the
new Fortran SELL time for each case. The 1.03× band describes small
differences; it is not a statistical significance test.

## Earlier comparison: same CSR storage

**Kokkos won blocked Jacobi at all five core counts even with CSR.**
The GCC CSR build uses the original row pointers, columns and values, with
no padding or reordering. It adds a scheduling table for matrices with long
runs of equal-length rows. The separate SELL build changes the storage layout.
LFortran is the [same LLVM 23 build with four optimizations](llvm23.md).

**Blocked Jacobi CG, 384×384 graph**, Ryzen 9 9955HX. Median milliseconds
per solve after one warmup, five timed solves. Lower is better.

| Cores | GCC CSR | GCC SELL | LFortran CSR | CSR speedup over LFortran |
|---:|---:|---:|---:|---:|
| 1 | 58.363 | 51.818 | 66.555 | 1.14× |
| 2 | 31.634 | 29.113 | 36.881 | 1.17× |
| 4 | 15.391 | 14.375 | 18.192 | 1.18× |
| 8 | 8.316 | 7.908 | 10.138 | 1.22× |
| 16 | 5.329 | 5.033 | 6.298 | 1.18× |

Across all 65 cases, the CSR builds were essentially tied on geometric
mean, though LFortran won more individual comparisons. GCC SELL was faster
in all 30 graph cases and 25 of 35 mesh cases. These are fixed builds,
not the best Kokkos time selected per row.

| GCC Kokkos vs. LFortran | Lower median | Geometric-mean speedup | Lead > 1.03× | Within 1.03× | Behind > 1.03× |
|---|---:|---:|---:|---:|---:|
| CSR | 24/65 | 0.996× | 17 | 20 | 28 |
| SELL | 55/65 | 1.236× | 48 | 14 | 3 |

Speedup is the LFortran median divided by the Kokkos median. The 1.03×
band is descriptive, not a statistical significance test.

[Three-way timings (CSV, ms)](csr-results.csv) · [Tuning and reproduction](#kokkos-tuning)

## Previous GCC and Clang comparison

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
build in **64/65** (1.68× geometric-mean speedup), then-current GCC CSR in **63/65**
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

`pixi run python compare.py --check-only` checks all six variants on
625 rows, including partial SELL slices with blocked and shuffled rows
and a partial symmetric tile.
Without `--check-only`, `compare.py` then benchmarks CSR following
the cases in `results.csv`, with the same OpenMP places, problem sizes,
warmup and repeat counts. The serial GFortran binary does not use OpenMP,
so the OS chooses its CPU. The Fortran timer uses 64-bit `system_clock`
around the solve only. Unlike the original C++ run, the driver verifies
**each** measured solution outside the timer, not just the last. The CSV
records maximum errors and the observed iteration range since parallel
reduction order can change the iteration at which the tolerance is met.
The Kokkos `-ffast-math` run was separate from the earlier Fortran runs on
this machine. Small timing differences are not conclusive.

### Fortran layouts

The optional fourth argument to the Fortran driver is `csr` (default),
`sell`, `symmetric` or `edges`. The last three keep the diagonal in a separate
contiguous vector. All layouts use double precision, the same stopping
rule and the same independent check against the original CSR matrix.

`sell` uses 16-row slices and sorts rows by length within windows of 512.
As in packed Kokkos, the same permutation applies to both matrix axes,
the RHS and the inverse diagonal. That keeps the output contiguous.
The driver unpacks the solution before verification. If a local permutation
would overflow a compressed offset, it keeps the original ordering.

`symmetric` requires sorted, unique columns and checks exact symmetry at
setup. A `do concurrent` iteration owns 16,384 consecutive output rows.
Inside its tile, each upper-triangle entry contributes to both endpoints.
Edges crossing a tile boundary are stored in both directions, so no worker
writes another worker's output. This reduces matrix traffic at the cost of
indirect writes and less parallelism. For example, the graph only has nine
tiles, too few to keep 16 cores busy. Both compressed modes still use checked
16-bit displacements. Setup and verification are outside the timed region.

`edges` keeps exactly the same tiles and symmetry checks as `symmetric`.
Instead of visiting each row's short lists, it streams two lists per tile:
internal edges and boundary edges. Each weight has two endpoints. In
`delta` and `split`, they are a 16-bit tile-local row and a checked signed
16-bit displacement from that row; otherwise they are two 32-bit indices.
Packing transposes each complete batch of 512 edges as 16 groups of 32,
so consecutive contributions are less likely to update the same vector
element. A partial batch stays in order. The permutation applies to edges,
not vertices, and the loop over tiles is still `do concurrent`.

The extra index per edge costs bandwidth compared with `symmetric`, but
removing the per-row loops helps when the CPU is not yet bandwidth-bound.
The driver currently constructs `edges` from `symmetric`, so both sets
of arrays coexist during conversion. The timed solve only uses the final
layout. Add `--edges` to the `tune.py` command below to include it.

On a shared Linux host, `tune.py --guard` waits for a one-second sample
below 0.85 busy CPUs before starting each row. It subtracts child process
CPU seconds from system busy time over the whole row. If the remaining
load reaches `--max-other-cpus` (default one), the runner discards **all** columns and
retries in the same order. This is a contention check, not a filter on
solve times. It stops after three minutes without an idle sample or ten
unsuccessful attempts at a row. Redirect stderr to keep the load log.

### Reproducing the six-PR comparison

Build the [Kokkos executables](#building), including `build/generic/cg`
and the [wide build](#packed-kokkos-vs-optimized-lfortran-previous-round-f7c4329),
prepare the [mesh](#real-mesh) and export the graph inputs with
`pixi run bash build-fortran.sh`. Start with the four patches on the
[LLVM 23 base](llvm23.md#how-to-reproduce) and use the current Fortran
sources for both builds. The sixth patch changes the ASR schema, so
`build` must regenerate the headers. In a disposable checkout, turn the
atomic path off for the control and then restore the patched source.

```sh
CG=$PWD
(
    set -eo pipefail
    cd ../lf-cg-repro
    export CMAKE_BUILD_PARALLEL_LEVEL=8
    git fetch origin refs/pull/20753/head refs/pull/20754/head
    git diff 8d0628ee93^ 8d0628ee93 -- src/libasr | git apply -
    git diff 95f9de4dbc^ 95f9de4dbc -- src/libasr | git apply -
    pixi run -e llvm23 build
    file=src/libasr/pass/openmp.cpp
    cp "$file" build/llvm23/openmp-enabled.cpp
    sed -i 's/bool atomic = parallel && can_use_atomic_sums(reduction_clauses);/bool atomic = false;/' "$file"
    grep -q 'bool atomic = false;' "$file"
    pixi run -e llvm23 rebuild
    pixi run -e llvm23 bash "$CG/build-fortran.sh" lfortran
    cp "$CG/build/lf/cg" "$CG/build/lf/cg-control"
    cp build/llvm23/openmp-enabled.cpp "$file"
    pixi run -e llvm23 rebuild
    pixi run -e llvm23 bash "$CG/build-fortran.sh" lfortran
)
pixi run python compare.py --check-only
pixi run python tune.py --layouts --symmetric --baseline build/lf/cg-control \
    --tuned build/generic/cg --wide build/wide/cg \
    build/csr/cg build/cg build/lf/cg > rerun-symmetric.csv
```

The `lfortran_baseline_sell_ms` control uses the six-patch compiler with
the new atomic path disabled in `handle_reduction_vars`.
This keeps the same generated headers and runtime modules. The other
three LFortran columns use a single executable with the new path enabled.

### Fortran SELL

The original Fortran SELL comparison below used the sources at `f7c4329`.

That version schedules rows by length within 512-row windows without
renumbering the unknowns. Kokkos uses eight rows per slice;
Fortran uses 16. The Fortran driver pads the final slice with zero rows
and zero RHS entries so the inner loops have a constant trip count. It
checks every timed solution against the original, unpadded CSR system.
Both Fortran layouts reuse the consumed matrix product for the Jacobi
preconditioned residual. Packing and verification are outside the timer.

The `do concurrent` slice loop uses two `local` arrays for partial sums
and row indices. The previous compiler captured their bounds and allocated
and freed two buffers per worker invocation. With #20753, `--fast --openmp`
keeps the fixed shapes in the worker. LLVM can then keep the partial sums
in registers. The sparse multiply, stopping rule and double precision are
unchanged. There are no intrinsics specific to a CPU instruction set.

Build the [GCC Kokkos executables](#building), prepare the
[mesh](#real-mesh), and run `pixi run bash build-fortran.sh` for graph
exports. Follow the [four-PR compiler build](llvm23.md#how-to-reproduce)
with the `f7c4329` Fortran sources. Then, from the benchmark root:

```sh
CG=$PWD
cp build/lf/cg build/lf/cg-pr4
(
    set -eo pipefail
    cd ../lf-cg-repro
    git fetch origin refs/pull/20753/head
    git diff 8d0628ee93^ 8d0628ee93 -- src/libasr | git apply -
    CMAKE_BUILD_PARALLEL_LEVEL=8 pixi run -e llvm23 rebuild
    pixi run -e llvm23 bash "$CG/build-fortran.sh" lfortran
)
pixi run python tune.py --layouts --tuned build/generic/cg \
    build/csr/cg build/cg build/lf/cg > rerun-packed.csv
```

To compare the two LFortran compilers on identical SELL code instead,
replace `--tuned build/generic/cg` with `--baseline build/lf/cg-pr4`.
The earlier codesign sweep used the previous Kokkos layout, which stored
the diagonal in the sparse stream and scattered the output by row ID.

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
pixi run build-generic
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

- **Storage:** within each 512-row window, sort rows by length. Apply the
  same permutation to columns, RHS and inverse diagonal. Pack off-diagonal
  entries eight rows at a time, interleaving the first entries, then the
  second entries, and so on. Zero-fill short rows and pad the last slice
  and vectors. Initialize each sum from the separate diagonal with no index
  lookup. Both the diagonal product and output stores now use contiguous
  vectors. The host maps the solution back to verify against the original
  CSR. No global reordering is added: even `shuffled` only changes order
  inside each window. `delta` and `split` check signed 16-bit offsets and
  skip local sorting if it would put a valid offset out of range.
- **Reductions:** on the host, accumulate residual norms over up to 256
  consecutive elements before updating the Kokkos reduction. Reuse each
  consumed `Ap` slot for the preconditioned residual instead of streaming
  another vector. Use 32-bit Kokkos range indices. Unpreconditioned CG
  initializes all three vectors and the RHS norm in a single reduction.
- **Second round:** use local sums for separate dot products too. For CSR,
  when runs of consecutive rows with equal length average at least four
  rows, record the end of each run (one extra integer per row, outside the
  timer). Within each work tile, dispatch once per run to a fixed-width loop
  for lengths 6–10 or a general loop otherwise. Without long runs, process
  one row at a time and expose its first six entries to the compiler when
  present. Neither path changes the order of entries in a row.
- **Flags:** both use `-O3 -march=native -mtune=native -fopenmp`. Only
  `solver.cpp` gets `-ffast-math -fno-finite-math-only`, retaining nonfinite
  checks. Clang also uses `-fno-unroll-loops`, which helped the eight-row
  kernel. Setup and final verification are compiled without fast math.
  Each compiler has its own Kokkos 5.3.1 OpenMP build.
  `pixi run build-generic` sets `-DCG_SOLVER_TUNE=generic` in a separate
  build directory without changing the Kokkos library or host driver.

We screened standard and fast math, vector width preferences, unrolling,
vectorization, GCC LTO, tile sizes and slice heights on subsets of the suite.
To explore another layout, configure a separate build with
`-DCG_SLICE_HEIGHT=1`, `2`, `4`, `8`, `16` or `32`. Use `-DCG_FAST_MATH=OFF`
for standard math. Packing is untimed, so these results are most relevant
when the same matrix is reused.

To repeat the earlier CSR comparison, first prepare the [mesh](#real-mesh),
export the graph inputs with `pixi run bash build-fortran.sh` and build
the [four-change LFortran executable](llvm23.md#how-to-reproduce) using
the Fortran sources from `2294a6f`. From the current benchmark checkout:

```sh
pixi run python tune.py build/csr/cg build/cg build/lf/cg > rerun-csr.csv
```

To reproduce the earlier five-way run, use benchmark commit
[`2294a6f`](https://github.com/certik/kokkos-cg/commit/2294a6fe3f55930add2bc9dee417f55343041158)
and build the original GCC fast-math driver separately:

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
