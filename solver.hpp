#pragma once

#include <Kokkos_Core.hpp>
#include <cstdint>

constexpr double kTol = 1e-8;
constexpr int height = CG_SLICE_HEIGHT;

enum class Variant { Plain, Fused, Jacobi, Delta, Split, Hybrid };

struct DeviceProblem {
    int n = 0;
    Kokkos::View<int*> slice_ptr;
    Kokkos::View<double*> diagonal;
    Kokkos::View<int*> run_end;
    Kokkos::View<int*> col_idx;
    Kokkos::View<int16_t*> offsets;
    Kokkos::View<double*> values;
    Kokkos::View<double*> inv_diag;
    Kokkos::View<double*> b;
    Kokkos::View<double*> x;
    Kokkos::View<double*> r;
    Kokkos::View<double*> p;
    Kokkos::View<double*> Ap;
};

struct SolveResult {
    int iterations = 0;
    double recursive_rel_res = 0.0;
    bool converged = false;
};

SolveResult solve(const DeviceProblem& dp, Variant variant, int max_iters);
