#include "solver.hpp"

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace {

using Range = Kokkos::RangePolicy<Kokkos::IndexType<int>>;
// Let a host compiler vectorize the local reductions. On accelerators,
// keep one vector element per work item.
constexpr int tile = std::is_same_v<Kokkos::DefaultExecutionSpace,
                                    Kokkos::DefaultHostExecutionSpace> ? 256 : 1;

template<bool dot, class Index>
KOKKOS_INLINE_FUNCTION
double multiply_slice(int block, int n, const int* starts, const int* order,
                      const Index* columns, const double* values, const double* p, double* Ap) {
    const int first = block * height;
    constexpr bool relative = std::is_same_v<Index, int16_t>;
    int base[height] = {};
    if constexpr (relative) {
        for (int a = 0; a < height && first + a < n; ++a)
            base[a] = order ? order[first + a] : first + a;
    }
    double sums[height] = {};
    for (int k = starts[block]; k < starts[block + 1]; k += height) {
        for (int a = 0; a < height; ++a) {
            const int j = columns[k + a] + base[a];
            sums[a] += values[k + a] * p[j];
        }
    }
    double result = 0;
    if (!order && n - first >= height) {
        for (int a = 0; a < height; ++a) {
            Ap[first + a] = sums[a];
            if constexpr (dot) result += p[first + a] * sums[a];
        }
        return result;
    }
    for (int a = 0; a < height && first + a < n; ++a) {
        const int i = order ? order[first + a] : first + a;
        Ap[i] = sums[a];
        if constexpr (dot) result += p[i] * sums[a];
    }
    return result;
}

// A separate dot pass can beat fusion when p and Ap stay in cache.
template<class Columns>
double spmv_dot(const DeviceProblem& dp, const Columns& indices, bool split) {
    const int n = dp.n;
    const auto starts = dp.slice_ptr.data();
    const auto order = dp.row_id.data();
    const auto columns = indices.data();
    const auto values = dp.values.data();
    const auto p = dp.p.data();
    const auto Ap = dp.Ap.data();
    const Range slices(0, (n - 1) / height + 1);
    double pAp = 0;
    if (split) {
        Kokkos::parallel_for("spmv", slices, KOKKOS_LAMBDA(int i) {
            multiply_slice<false>(i, n, starts, order, columns, values, p, Ap);
        });
        Kokkos::parallel_reduce("dot", Range(0, n), KOKKOS_LAMBDA(int i, double& acc) {
            acc += p[i] * Ap[i];
        }, pAp);
    } else {
        Kokkos::parallel_reduce("spmv_dot", slices, KOKKOS_LAMBDA(int i, double& acc) {
            acc += multiply_slice<true>(i, n, starts, order, columns, values, p, Ap);
        }, pAp);
    }
    if (!std::isfinite(pAp) || pAp <= 0.0)
        throw std::runtime_error("CG breakdown: non-positive or non-finite p^T A p");
    return pAp;
}

SolveResult solve_plain_cg(const DeviceProblem& dp, double tol, int max_iters) {
    const int n = dp.n;
    const auto b = dp.b.data();
    const auto x = dp.x.data();
    const auto r = dp.r.data();
    const auto p = dp.p.data();
    const auto Ap = dp.Ap.data();
    const Range policy(0, n);

    // Zero initial guess: x = 0, r = b, p = b.
    Kokkos::deep_copy(dp.x, 0.0);
    Kokkos::deep_copy(dp.r, dp.b);
    Kokkos::deep_copy(dp.p, dp.b);

    double bnorm2 = 0.0;
    Kokkos::parallel_reduce(
        "plain_bnorm2", policy,
        KOKKOS_LAMBDA(const int i, double& acc) {
            const double bi = b[i];
            acc += bi * bi;
        },
        bnorm2);

    if (bnorm2 == 0.0) {
        return {0, 0.0, true};
    }

    const double target_rr = (tol * tol) * bnorm2;
    double rr = bnorm2;

    for (int iter = 1; iter <= max_iters; ++iter) {
        const double alpha = rr / spmv_dot(dp, dp.col_idx, true);

        // 3. x = x + alpha * p
        Kokkos::parallel_for(
            "plain_axpy_x", policy, KOKKOS_LAMBDA(const int i) { x[i] += alpha * p[i]; });

        // 4. r = r - alpha * Ap
        Kokkos::parallel_for(
            "plain_axpy_r", policy, KOKKOS_LAMBDA(const int i) { r[i] -= alpha * Ap[i]; });

        // 5. rr_new = dot(r, r)
        double rr_new = 0.0;
        Kokkos::parallel_reduce(
            "plain_dot_rr", policy,
            KOKKOS_LAMBDA(const int i, double& acc) {
                const double ri = r[i];
                acc += ri * ri;
            },
            rr_new);

        if (!std::isfinite(rr_new)) {
            throw std::runtime_error("plain CG breakdown: non-finite residual norm");
        }

        if (rr_new <= target_rr) {
            return {iter, std::sqrt(rr_new / bnorm2), true};
        }

        const double beta = rr_new / rr;

        // 6. p = r + beta * p
        Kokkos::parallel_for(
            "plain_xpay_p", policy, KOKKOS_LAMBDA(const int i) { p[i] = r[i] + beta * p[i]; });

        rr = rr_new;
    }

    return {max_iters, std::sqrt(rr / bnorm2), false};
}

template<class Columns>
SolveResult solve_fused_cg(const DeviceProblem& dp, Columns col_idx, double tol, int max_iters,
                           bool split = false) {
    const int n = dp.n;
    const auto b = dp.b.data();
    const auto x = dp.x.data();
    const auto r = dp.r.data();
    const auto p = dp.p.data();
    const auto Ap = dp.Ap.data();
    const Range policy(0, n);
    const Range tiles(0, (n - 1) / tile + 1);

    // Zero initial guess fused with r = b, p = b, and ||b||^2.
    double bnorm2 = 0.0;
    Kokkos::parallel_reduce(
        "fused_init", policy,
        KOKKOS_LAMBDA(const int i, double& acc) {
            const double bi = b[i];
            x[i] = 0.0;
            r[i] = bi;
            p[i] = bi;
            acc += bi * bi;
        },
        bnorm2);

    if (bnorm2 == 0.0) {
        return {0, 0.0, true};
    }

    const double target_rr = (tol * tol) * bnorm2;
    double rr = bnorm2;

    for (int iter = 1; iter <= max_iters; ++iter) {
        const double alpha = rr / spmv_dot(dp, col_idx, split);

        // 2. Fused x update, r update, and ||r||^2
        double rr_new = 0.0;
        Kokkos::parallel_reduce(
            "fused_x_r_norm", tiles,
            KOKKOS_LAMBDA(const int block, double& acc) {
                const int begin = block * tile;
                const int end = begin + Kokkos::min(tile, n - begin);
                double local = 0;
                for (int i = begin; i < end; ++i) {
                    x[i] += alpha * p[i];
                    const double ri = r[i] - alpha * Ap[i];
                    r[i] = ri;
                    local += ri * ri;
                }
                acc += local;
            },
            rr_new);

        if (!std::isfinite(rr_new)) {
            throw std::runtime_error("fused CG breakdown: non-finite residual norm");
        }

        if (rr_new <= target_rr) {
            return {iter, std::sqrt(rr_new / bnorm2), true};
        }

        const double beta = rr_new / rr;

        // 3. p = r + beta * p
        Kokkos::parallel_for(
            "fused_p_update", policy, KOKKOS_LAMBDA(const int i) { p[i] = r[i] + beta * p[i]; });

        rr = rr_new;
    }

    return {max_iters, std::sqrt(rr / bnorm2), false};
}

SolveResult solve_jacobi_pcg(const DeviceProblem& dp, double tol, int max_iters, bool split) {
    const int n = dp.n;
    const auto inv_diag = dp.inv_diag.data();
    const auto b = dp.b.data();
    const auto x = dp.x.data();
    const auto r = dp.r.data();
    const auto p = dp.p.data();
    // Each Ap element is dead after updating r, so reuse its slot for z.
    const auto work = dp.Ap.data();
    const Range policy(0, n);
    const Range tiles(0, (n - 1) / tile + 1);

    // Zero initial guess fused with r = b, z = M^{-1} r, p = z, ||b||^2, and r^T z.
    double bnorm2 = 0.0;
    double rz = 0.0;
    Kokkos::parallel_reduce(
        "jacobi_init", policy,
        KOKKOS_LAMBDA(const int i, double& b2_acc, double& rz_acc) {
            const double bi = b[i];
            const double zi = inv_diag[i] * bi;
            x[i] = 0.0;
            r[i] = bi;
            p[i] = zi;
            b2_acc += bi * bi;
            rz_acc += bi * zi;
        },
        Kokkos::Sum<double>(bnorm2), Kokkos::Sum<double>(rz));

    if (bnorm2 == 0.0) {
        return {0, 0.0, true};
    }
    if (!std::isfinite(rz) || rz <= 0.0) {
        throw std::runtime_error("jacobi PCG breakdown: non-positive or non-finite initial r^T z");
    }

    const double target_rr = (tol * tol) * bnorm2;
    double rr = bnorm2;

    for (int iter = 1; iter <= max_iters; ++iter) {
        const double alpha = rz / spmv_dot(dp, dp.col_idx, split);

        // 2. Fused x/r/z update, ||r||^2 (Euclidean stopping norm), and r^T z
        double rr_new = 0.0;
        double rz_new = 0.0;
        Kokkos::parallel_reduce(
            "jacobi_x_r_z_norms", tiles,
            KOKKOS_LAMBDA(const int block, double& rr_acc, double& rz_acc) {
                const int begin = block * tile;
                const int end = begin + Kokkos::min(tile, n - begin);
                double rr_local = 0, rz_local = 0;
                for (int i = begin; i < end; ++i) {
                    x[i] += alpha * p[i];
                    const double ri = r[i] - alpha * work[i];
                    const double zi = inv_diag[i] * ri;
                    r[i] = ri;
                    work[i] = zi;
                    rr_local += ri * ri;
                    rz_local += ri * zi;
                }
                rr_acc += rr_local;
                rz_acc += rz_local;
            },
            Kokkos::Sum<double>(rr_new), Kokkos::Sum<double>(rz_new));

        if (!std::isfinite(rr_new) || !std::isfinite(rz_new) || rz_new < 0.0) {
            throw std::runtime_error("jacobi PCG breakdown: non-finite or negative norm");
        }

        rr = rr_new;
        if (rr <= target_rr) {
            return {iter, std::sqrt(rr / bnorm2), true};
        }
        if (rz_new == 0.0) {
            throw std::runtime_error("jacobi PCG breakdown: zero r^T z before convergence");
        }

        const double beta = rz_new / rz;

        // 3. p = z + beta * p
        Kokkos::parallel_for(
            "jacobi_p_update", policy, KOKKOS_LAMBDA(const int i) { p[i] = work[i] + beta * p[i]; });

        rz = rz_new;
    }

    return {max_iters, std::sqrt(rr / bnorm2), false};
}

} // namespace

SolveResult solve(const DeviceProblem& dp, Variant variant, int max_iters) {
    switch (variant) {
        case Variant::Plain:
            return solve_plain_cg(dp, kTol, max_iters);
        case Variant::Fused:
            return solve_fused_cg(dp, dp.col_idx, kTol, max_iters);
        case Variant::Delta:
        case Variant::Split:
            return solve_fused_cg(dp, dp.offsets, kTol, max_iters, variant == Variant::Split);
        case Variant::Jacobi:
        case Variant::Hybrid:
            return solve_jacobi_pcg(dp, kTol, max_iters, variant == Variant::Hybrid);
    }
    throw std::logic_error("unhandled variant");
}
