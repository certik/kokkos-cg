# Sparse CG with LFortran and LLVM 23

[All timings in milliseconds](llvm23-results.csv) · [Benchmark design](README.md) ·
[Earlier LLVM 11 comparison](comparison.md)

On December 14, 2026, we ran six binaries on the same AMD Ryzen 9 9955HX
(16 physical cores, two 32 MiB L3 caches). One LFortran binary with all four
changes below had a lower median than both Kokkos builds, GFortran and Flang
in **65 of 65 cases**. We did not pick the faster LFortran version per row.
The Fortran and C++ solvers were unchanged for this comparison.

| Competitor | Geometric-mean speedup | Cases with speedup > 1.03× |
|---|---:|---:|
| Kokkos, better of two builds | 1.404× | 63/65 |
| Flang | 1.331× | 64/65 |
| GFortran | 3.538× | 65/65 |
| Fastest of all competitors in each case | **1.243×** | **63/65** |

For each row, divide the competitor's median by `LF23-prefetch`. The last
row takes the minimum competitor time **before** computing the ratio. Each
of the 65 ratios has equal weight in the geometric mean. GFortran's large
multicore gap reflects limited automatic parallelization, not a comparison
of four fully parallel implementations.

## What changed in the compiler

The measured compiler was [LFortran at `4e5690e005`](https://github.com/lfortran/lfortran/commit/4e5690e0054f28cd31b6030f35d15a961210e7ca)
with the compiler-source changes from these PRs, built with LLVM 23.1.4.
The commit IDs identify the versions measured, even if a PR later changes.

| LFortran PR | Measured commit | Effect |
|---|---|---|
| [#20728](https://github.com/lfortran/lfortran/pull/20728) | [`d6291c7c69`](https://github.com/lfortran/lfortran/commit/d6291c7c69e8dad1d9e89ff84bc71da4a30ab8a6) | Avoid reconstructing lower-bound arrays in OpenMP workers when all lower bounds are known to be one. |
| [#20729](https://github.com/lfortran/lfortran/pull/20729) | [`ee44cdaae3`](https://github.com/lfortran/lfortran/commit/ee44cdaae3a871da88f965e829f11e32939fcac7) | Keep partition calculations in 64 bits but use a 32-bit worker counter when the range provably fits. |
| [#20732](https://github.com/lfortran/lfortran/pull/20732) | [`f5367d24c4`](https://github.com/lfortran/lfortran/commit/f5367d24c4c25f6846db28f13ebcbb759a245ada) | Interleave four scalar iterations for indirect sums over variable-length segments on x86-64, leaving LLVM free to pack the arithmetic. |
| [#20747](https://github.com/lfortran/lfortran/pull/20747) | [`aa2e34faa2`](https://github.com/lfortran/lfortran/commit/aa2e34faa2d61e4b53fb158927dbaa9b4a87e008) | On Zen 5, prefetch sequential inputs 256 bytes ahead once per nonempty segment, with a low-locality hint. |

`LF23-first-three` and `LF23-prefetch` differ only by the fourth change.
The smaller graph fits in L3; the shifted SuiteSparse thermal2 mesh does not.
Prefetching improved 33 of 35 mesh medians (1.057× geometric mean), but only
8 of 30 graph medians (1.003× geometric mean). At 16 cores, blocked graph
Jacobi slowed from 6.095 to 6.848 ms, while grouped mesh Jacobi improved
from 167.716 to 144.572 ms. The overall speedup from prefetching alone was
1.032×. This sweep does not isolate the effect of upgrading LLVM.

### Grouped Jacobi CG on thermal2

Median milliseconds per solve, lower is better. The mesh has 1,228,045
unknowns and 8,580,313 entries.

| Cores | Kokkos best | GFortran | Flang | LF23 first three | LF23 with prefetch |
|---:|---:|---:|---:|---:|---:|
| 1 | 563.066 | 414.739 | 459.164 | 413.788 | **377.269** |
| 2 | 290.332 | 445.953 | 229.323 | 207.921 | **189.865** |
| 4 | 189.818 | 443.380 | 177.740 | 174.030 | **162.321** |
| 8 | 173.357 | 437.818 | 175.126 | 172.254 | **153.361** |
| 16 | 166.441 | 425.311 | 169.447 | 167.716 | **144.572** |

The two closest comparisons were both 16-core `delta` solves. We repeated
them with 21 timed solves per binary in a different order. The rankings
held, though the margins are small. These repeats do **not** replace the
five-solve medians in the CSV.

| Ordering | Five solves: LF23 / best competitor (ms) | 21 solves: LF23 / best competitor (ms) |
|---|---:|---:|
| Grouped | 101.984 / 104.105 (Kokkos) | 101.505 / 104.513 (Flang) |
| RCM | 104.292 / 106.004 (Kokkos fast math) | 100.042 / 104.107 (Kokkos) |

## How to reproduce

Use Linux, Bash and Pixi. Start with [Building](README.md#building) and
[Real mesh](README.md#real-mesh) at benchmark commit
[`f664e3d`](https://github.com/certik/kokkos-cg/commit/f664e3d02148d1da886b27c8f5e2c7fe6c60c37b).
From the benchmark directory, build GFortran and Flang and export the graph
inputs. Build the older standard-math Kokkos driver separately using the same
Kokkos 5.3.1 installation:

```sh
pixi run bash build-fortran.sh
mkdir -p build/standard
git archive ddcd87e CMakeLists.txt cg.cpp thermal.hpp | tar -x -C build/standard
pixi run cmake -S build/standard -B build/standard/out -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DKokkos_ROOT="$PWD/install"
pixi run cmake --build build/standard/out
```

Use a **fresh** LFortran checkout, not a branch that already includes these
changes. Apply only the compiler diffs, not the PRs' tests. Build once with
the first three, save that executable, then add the fourth and rebuild:

```sh
CG=$PWD
git clone https://github.com/lfortran/lfortran.git ../lf-cg-repro
(
    set -eo pipefail
    cd ../lf-cg-repro
    git switch --detach 4e5690e0054f28cd31b6030f35d15a961210e7ca
    git fetch origin refs/pull/20728/head refs/pull/20729/head \
        refs/pull/20732/head refs/pull/20747/head
    for rev in d6291c7c69 ee44cdaae3 f5367d24c4; do
        git diff "$rev^" "$rev" -- src/libasr | git apply -
    done
    export CMAKE_BUILD_PARALLEL_LEVEL=8
    pixi run -e llvm23 build
    pixi run -e llvm23 bash "$CG/build-fortran.sh" lfortran
    cp "$CG/build/lf/cg" "$CG/build/lf/first-three"
    git diff aa2e34faa2^ aa2e34faa2 -- src/libasr | git apply -
    pixi run -e llvm23 rebuild
    pixi run -e llvm23 bash "$CG/build-fortran.sh" lfortran
)
```

The Kokkos drivers use GCC 16.2.0, `-O3 -march=native -mtune=native -fopenmp`,
with `-ffast-math` added for `build/cg`. LFortran uses `--fast --openmp`.
Flang 23.1.7 and GFortran 16.2.0 use `-O3 -march=native`. Flang uses
`-fopenmp -fdo-concurrent-to-openmp=host`. GFortran is serial on one core;
at higher counts `-ftree-parallelize-loops=N` parallelized four vector
updates but not the sparse product or reductions.

For example, run one case with the same CPU placement as the sweep:

```sh
pixi run python - <<'PY'
import subprocess
from sweep import environment

env = environment(16)
for exe in ("build/standard/out/cg", "build/cg"):
    subprocess.run([exe, "mesh", "grouped", "jacobi", "5"], env=env, check=True)
for exe in ("build/gnu/cg-16", "build/flang/cg", "build/lf/first-three", "build/lf/cg"):
    subprocess.run([exe, "data/grouped.bin", "jacobi", "5"], env=env, check=True)
PY
```

For the full sweep we followed the CSV's row order, rotating the starting
binary by one per row in the order shown above. Each binary ran in a separate
process with one warmup and five timed solves. Use `384` instead of `mesh`
and `data/384-ORDER.bin` for the graph. Select `build/gnu/cg-N` and
`environment(N)` for each core count. OpenMP uses one thread per physical
core balanced across L3 caches. The serial GFortran process is OS-scheduled.

Take the Kokkos `median_time_s` and the median of the fourth field of
the Fortran records, converting seconds to milliseconds. Timing excludes
setup and verification. The Fortran driver checks every timed solution;
Kokkos checks the final solution of each batch. Both recompute the true
relative residual using the original 32-bit CSR matrix and compare against
the manufactured solution. The limits are `1e-8` and `1e-3`, respectively.
