#!/usr/bin/env bash
# Run through the benchmark's Pixi environment, except for the LFortran build.
set -eu
cd "$(dirname "$0")"
mkdir -p build/{gnu,flang,lf} data
if [[ ${1:-} == lfortran ]]; then
    cd build/lf
    cat ../../solve.f90 ../../benchmark.f90 > cg.f90
    lfortran --fast --openmp --openmp-lib-dir="$CONDA_PREFIX/lib" cg.f90 -o cg
    exit
fi
(
    cd build/gnu
    for n in 1 2 4 8 16; do
        flags=()
        if ((n > 1)); then
            flags=(-ftree-parallelize-loops="$n" -fopt-info-loop-optimized="loops-$n.log")
        fi
        "$FC" -O3 -march=native "${flags[@]}" ../../solve.f90 ../../benchmark.f90 -o "cg-$n"
    done
)
(
    cd build/flang
    target=x86_64-unknown-linux-gnu
    flang --target="$target" -O3 -march=native -fopenmp -fdo-concurrent-to-openmp=host \
        -Wl,-rpath,"$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/clang/23/lib/$target" \
        ../../solve.f90 ../../benchmark.f90 -o cg
)
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
for order in spatial blocked shuffled; do
    build/cg 384 "$order" export 1
done
build/cg 25 blocked export 1
build/cg 25 shuffled export 1
