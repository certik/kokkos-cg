#include <Kokkos_Core.hpp>
#include "thermal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

constexpr double kTol = 1e-8;
constexpr double kRadius = 1.65;
constexpr double kRadius2 = kRadius * kRadius;
constexpr double kJitter = 0.4;
constexpr double kShift = 0.02;
constexpr uint64_t kSeed = 0x9e3779b97f4a7c15ULL;

enum class Ordering { Spatial, Shuffled, Blocked };
enum class Variant { Plain, Fused, Jacobi, Delta, Split, Hybrid };

struct SplitMix64 {
    uint64_t state;

    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Uniform in [0, 1)
    double next_unit() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform in [-1, 1)
    double next_signed() {
        return 2.0 * next_unit() - 1.0;
    }

    // Uniform integer in [0, bound)
    int next_int(int bound) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
};

struct HostProblem {
    int side = 0;
    int n = 0;
    int nnz = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> values;
    std::vector<double> inv_diag;
    std::vector<double> b;
    std::vector<double> x_true;
};

struct DeviceProblem {
    int n = 0;
    int nnz = 0;
    Kokkos::View<int*> row_ptr;
    Kokkos::View<int*> col_idx;
    Kokkos::View<double*> values;
    Kokkos::View<double*> inv_diag;
    Kokkos::View<double*> b;
    Kokkos::View<double*> x;
    Kokkos::View<double*> r;
    Kokkos::View<double*> z;
    Kokkos::View<double*> p;
    Kokkos::View<double*> Ap;
};

struct SolveResult {
    int iterations = 0;
    double recursive_rel_res = 0.0;
    bool converged = false;
};

// Keep the generated system identical to the original Fortran inputs.
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("no-fast-math")]]
#endif
HostProblem build_problem(int side, Ordering ordering) {
    const int64_t n64 = static_cast<int64_t>(side) * static_cast<int64_t>(side);
    if (n64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error("side^2 exceeds 32-bit int index limit");
    }

    HostProblem prob;
    prob.side = side;
    prob.n = static_cast<int>(n64);

    SplitMix64 rng(kSeed);

    // Deterministic jittered 2D geometric mesh coordinates in spatial order.
    std::vector<double> px(prob.n);
    std::vector<double> py(prob.n);
    for (int gy = 0; gy < side; ++gy) {
        for (int gx = 0; gx < side; ++gx) {
            const int u = gy * side + gx;
            px[u] = static_cast<double>(gx) + 0.5 + kJitter * rng.next_signed();
            py[u] = static_cast<double>(gy) + 0.5 + kJitter * rng.next_signed();
        }
    }

    // Deterministic known solution in spatial order.
    std::vector<double> x_spatial(prob.n);
    for (int u = 0; u < prob.n; ++u) {
        x_spatial[u] = rng.next_signed();
    }

    // Vertex numbering: perm[old_id] = new_id, inv_perm[new_id] = old_id.
    std::vector<int> perm(prob.n);
    for (int i = 0; i < prob.n; ++i) {
        perm[i] = i;
    }
    if (ordering == Ordering::Shuffled) {
        for (int i = prob.n - 1; i > 0; --i) {
            const int j = rng.next_int(i + 1);
            std::swap(perm[i], perm[j]);
        }
    }

    std::vector<int> inv_perm(prob.n);
    for (int u = 0; u < prob.n; ++u) {
        inv_perm[perm[u]] = u;
    }

    // Pass 1: count nonzeros per row in the target numbering.
    prob.row_ptr.assign(prob.n + 1, 0);
    int64_t nnz64 = 0;
    for (int row = 0; row < prob.n; ++row) {
        const int u = inv_perm[row];
        const int gx = u % side;
        const int gy = u / side;
        const double ux = px[u];
        const double uy = py[u];

        int count = 1; // diagonal entry
        const int y0 = std::max(0, gy - 2);
        const int y1 = std::min(side - 1, gy + 2);
        const int x0 = std::max(0, gx - 2);
        const int x1 = std::min(side - 1, gx + 2);
        for (int ny = y0; ny <= y1; ++ny) {
            for (int nx = x0; nx <= x1; ++nx) {
                const int v = ny * side + nx;
                if (v == u) continue;
                const double dx = ux - px[v];
                const double dy = uy - py[v];
                if (dx * dx + dy * dy <= kRadius2) {
                    ++count;
                }
            }
        }
        nnz64 += count;
        if (nnz64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error("CSR nnz exceeds 32-bit int index limit");
        }
        prob.row_ptr[row + 1] = static_cast<int>(nnz64);
    }

    if (ordering == Ordering::Blocked) {
        const auto offsets = prob.row_ptr;
        auto degree = [&](int u) { return offsets[u + 1] - offsets[u]; };
        for (int start = 0; start < prob.n; start += 512) {
            std::stable_sort(inv_perm.begin() + start,
                             inv_perm.begin() + std::min(start + 512, prob.n),
                             [&](int a, int b) { return degree(a) < degree(b); });
        }
        for (int row = 0; row < prob.n; ++row) {
            perm[inv_perm[row]] = row;
            prob.row_ptr[row + 1] = prob.row_ptr[row] + degree(inv_perm[row]);
        }
    }
    prob.x_true.resize(prob.n);
    for (int u = 0; u < prob.n; ++u) prob.x_true[perm[u]] = x_spatial[u];
    prob.nnz = static_cast<int>(nnz64);
    prob.col_idx.resize(prob.nnz);
    prob.values.resize(prob.nnz);
    prob.inv_diag.resize(prob.n);

    // Pass 2: fill shifted Laplacian CSR entries with sorted column indices.
    std::vector<std::pair<int, double>> entries;
    entries.reserve(32);

    for (int row = 0; row < prob.n; ++row) {
        const int u = inv_perm[row];
        const int gx = u % side;
        const int gy = u / side;
        const double ux = px[u];
        const double uy = py[u];

        entries.clear();
        double diag = kShift;

        const int y0 = std::max(0, gy - 2);
        const int y1 = std::min(side - 1, gy + 2);
        const int x0 = std::max(0, gx - 2);
        const int x1 = std::min(side - 1, gx + 2);
        for (int ny = y0; ny <= y1; ++ny) {
            for (int nx = x0; nx <= x1; ++nx) {
                const int v = ny * side + nx;
                if (v == u) continue;
                const double dx = ux - px[v];
                const double dy = uy - py[v];
                const double d2 = dx * dx + dy * dy;
                if (d2 <= kRadius2) {
                    const double w = 1.0 / (0.25 + d2);
                    diag += w;
                    entries.emplace_back(perm[v], -w);
                }
            }
        }
        entries.emplace_back(row, diag);
        prob.inv_diag[row] = 1.0 / diag;

        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        int pos = prob.row_ptr[row];
        for (const auto& [col, val] : entries) {
            prob.col_idx[pos] = col;
            prob.values[pos] = val;
            ++pos;
        }
    }

    // Compute RHS b = A * x_true.
    prob.b.resize(prob.n);
    for (int row = 0; row < prob.n; ++row) {
        double sum = 0.0;
        for (int k = prob.row_ptr[row]; k < prob.row_ptr[row + 1]; ++k) {
            sum += prob.values[k] * prob.x_true[prob.col_idx[k]];
        }
        prob.b[row] = sum;
    }

    return prob;
}

DeviceProblem upload_problem(const HostProblem& hp) {
    DeviceProblem dp;
    dp.n = hp.n;
    dp.nnz = hp.nnz;
    dp.row_ptr = Kokkos::View<int*>("row_ptr", hp.n + 1);
    dp.col_idx = Kokkos::View<int*>("col_idx", hp.nnz);
    dp.values = Kokkos::View<double*>("values", hp.nnz);
    dp.inv_diag = Kokkos::View<double*>("inv_diag", hp.n);
    dp.b = Kokkos::View<double*>("b", hp.n);
    dp.x = Kokkos::View<double*>("x", hp.n);
    dp.r = Kokkos::View<double*>("r", hp.n);
    dp.z = Kokkos::View<double*>("z", hp.n);
    dp.p = Kokkos::View<double*>("p", hp.n);
    dp.Ap = Kokkos::View<double*>("Ap", hp.n);

    auto h_row_ptr = Kokkos::create_mirror_view(dp.row_ptr);
    auto h_col_idx = Kokkos::create_mirror_view(dp.col_idx);
    auto h_values = Kokkos::create_mirror_view(dp.values);
    auto h_inv_diag = Kokkos::create_mirror_view(dp.inv_diag);
    auto h_b = Kokkos::create_mirror_view(dp.b);

    std::copy(hp.row_ptr.begin(), hp.row_ptr.end(), h_row_ptr.data());
    std::copy(hp.col_idx.begin(), hp.col_idx.end(), h_col_idx.data());
    std::copy(hp.values.begin(), hp.values.end(), h_values.data());
    std::copy(hp.inv_diag.begin(), hp.inv_diag.end(), h_inv_diag.data());
    std::copy(hp.b.begin(), hp.b.end(), h_b.data());

    Kokkos::deep_copy(dp.row_ptr, h_row_ptr);
    Kokkos::deep_copy(dp.col_idx, h_col_idx);
    Kokkos::deep_copy(dp.values, h_values);
    Kokkos::deep_copy(dp.inv_diag, h_inv_diag);
    Kokkos::deep_copy(dp.b, h_b);

    return dp;
}

using Offsets = Kokkos::View<int16_t*>;

Offsets compress_columns(const HostProblem& hp) {
    Offsets offsets("column offsets", hp.nnz);
    auto host = Kokkos::create_mirror_view(offsets);
    for (int i = 0; i < hp.n; ++i) {
        for (int k = hp.row_ptr[i]; k < hp.row_ptr[i + 1]; ++k) {
            const int delta = hp.col_idx[k] - i;
            if (!std::in_range<int16_t>(delta))
                throw std::runtime_error("column offset exceeds int16; reorder or use fused");
            host(k) = static_cast<int16_t>(delta);
        }
    }
    Kokkos::deep_copy(offsets, host);
    return offsets;
}

template<class Columns>
KOKKOS_INLINE_FUNCTION
double row_dot(int i, const Kokkos::View<int*>& rows, const Columns& columns,
               const Kokkos::View<double*>& values, const Kokkos::View<double*>& p) {
    constexpr bool relative = std::is_same_v<Columns, Offsets>;
    double sum = 0;
    for (int k = rows(i); k < rows(i + 1); ++k) {
        const int j = relative ? i + columns(k) : columns(k);
        sum += values(k) * p(j);
    }
    return sum;
}

// A separate dot pass can beat fusion when p and Ap stay in cache.
template<class Columns>
double spmv_dot(const DeviceProblem& dp, Columns columns, bool split) {
    const auto rows = dp.row_ptr;
    const auto values = dp.values;
    const auto p = dp.p;
    const auto Ap = dp.Ap;
    const Kokkos::RangePolicy<> policy(0, dp.n);
    double pAp = 0;
    if (split) {
        Kokkos::parallel_for("spmv", policy, KOKKOS_LAMBDA(int i) {
            Ap(i) = row_dot(i, rows, columns, values, p);
        });
        Kokkos::parallel_reduce("dot", policy, KOKKOS_LAMBDA(int i, double& acc) {
            acc += p(i) * Ap(i);
        }, pAp);
    } else {
        Kokkos::parallel_reduce("spmv_dot", policy, KOKKOS_LAMBDA(int i, double& acc) {
            const double sum = row_dot(i, rows, columns, values, p);
            Ap(i) = sum;
            acc += p(i) * sum;
        }, pAp);
    }
    if (!std::isfinite(pAp) || pAp <= 0.0)
        throw std::runtime_error("CG breakdown: non-positive or non-finite p^T A p");
    return pAp;
}

SolveResult solve_plain_cg(const DeviceProblem& dp, double tol, int max_iters) {
    const int n = dp.n;
    const auto b = dp.b;
    const auto x = dp.x;
    const auto r = dp.r;
    const auto p = dp.p;
    const auto Ap = dp.Ap;
    const Kokkos::RangePolicy<> policy(0, n);

    // Zero initial guess: x = 0, r = b, p = b.
    Kokkos::deep_copy(x, 0.0);
    Kokkos::deep_copy(r, b);
    Kokkos::deep_copy(p, b);

    double bnorm2 = 0.0;
    Kokkos::parallel_reduce(
        "plain_bnorm2", policy,
        KOKKOS_LAMBDA(const int i, double& acc) {
            const double bi = b(i);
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
            "plain_axpy_x", policy, KOKKOS_LAMBDA(const int i) { x(i) += alpha * p(i); });

        // 4. r = r - alpha * Ap
        Kokkos::parallel_for(
            "plain_axpy_r", policy, KOKKOS_LAMBDA(const int i) { r(i) -= alpha * Ap(i); });

        // 5. rr_new = dot(r, r)
        double rr_new = 0.0;
        Kokkos::parallel_reduce(
            "plain_dot_rr", policy,
            KOKKOS_LAMBDA(const int i, double& acc) {
                const double ri = r(i);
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
            "plain_xpay_p", policy, KOKKOS_LAMBDA(const int i) { p(i) = r(i) + beta * p(i); });

        rr = rr_new;
    }

    return {max_iters, std::sqrt(rr / bnorm2), false};
}

template<class Columns>
SolveResult solve_fused_cg(const DeviceProblem& dp, Columns col_idx, double tol, int max_iters,
                           bool split = false) {
    const int n = dp.n;
    const auto b = dp.b;
    const auto x = dp.x;
    const auto r = dp.r;
    const auto p = dp.p;
    const auto Ap = dp.Ap;
    const Kokkos::RangePolicy<> policy(0, n);

    // Zero initial guess fused with r = b, p = b, and ||b||^2.
    double bnorm2 = 0.0;
    Kokkos::parallel_reduce(
        "fused_init", policy,
        KOKKOS_LAMBDA(const int i, double& acc) {
            const double bi = b(i);
            x(i) = 0.0;
            r(i) = bi;
            p(i) = bi;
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
            "fused_x_r_norm", policy,
            KOKKOS_LAMBDA(const int i, double& acc) {
                x(i) += alpha * p(i);
                const double ri = r(i) - alpha * Ap(i);
                r(i) = ri;
                acc += ri * ri;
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
            "fused_p_update", policy, KOKKOS_LAMBDA(const int i) { p(i) = r(i) + beta * p(i); });

        rr = rr_new;
    }

    return {max_iters, std::sqrt(rr / bnorm2), false};
}

SolveResult solve_jacobi_pcg(const DeviceProblem& dp, double tol, int max_iters, bool split) {
    const int n = dp.n;
    const auto inv_diag = dp.inv_diag;
    const auto b = dp.b;
    const auto x = dp.x;
    const auto r = dp.r;
    const auto z = dp.z;
    const auto p = dp.p;
    const auto Ap = dp.Ap;
    const Kokkos::RangePolicy<> policy(0, n);

    // Zero initial guess fused with r = b, z = M^{-1} r, p = z, ||b||^2, and r^T z.
    double bnorm2 = 0.0;
    double rz = 0.0;
    Kokkos::parallel_reduce(
        "jacobi_init", policy,
        KOKKOS_LAMBDA(const int i, double& b2_acc, double& rz_acc) {
            const double bi = b(i);
            const double zi = inv_diag(i) * bi;
            x(i) = 0.0;
            r(i) = bi;
            z(i) = zi;
            p(i) = zi;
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
            "jacobi_x_r_z_norms", policy,
            KOKKOS_LAMBDA(const int i, double& rr_acc, double& rz_acc) {
                x(i) += alpha * p(i);
                const double ri = r(i) - alpha * Ap(i);
                const double zi = inv_diag(i) * ri;
                r(i) = ri;
                z(i) = zi;
                rr_acc += ri * ri;
                rz_acc += ri * zi;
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
            "jacobi_p_update", policy, KOKKOS_LAMBDA(const int i) { p(i) = z(i) + beta * p(i); });

        rz = rz_new;
    }

    return {max_iters, std::sqrt(rr / bnorm2), false};
}

int parse_positive_int(std::string_view text, std::string_view name, int min_val) {
    size_t pos = 0;
    const std::string s(text);
    const long long val = std::stoll(s, &pos);
    if (pos != s.size() || val < min_val || val > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("invalid " + std::string(name) + ": " + s);
    }
    return static_cast<int>(val);
}

void print_header() {
    std::cout << "side,n,nnz,order,variant,threads,repeats,iterations,"
                 "median_time_s,min_time_s,time_per_iter_ms,"
                 "recursive_rel_res,true_rel_res,rel_err\n";
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " <side> <order> <variant> <repeats>\n"
              << "       " << prog << " --header\n"
              << "  side    : integer >= 2 for graph, or mesh for thermal2\n"
              << "  order   : spatial | shuffled | blocked (graph), thermal | rcm | grouped (mesh)\n"
              << "  variant : plain | fused | jacobi | delta | split | hybrid | export\n"
              << "  repeats : integer >= 1 (timed solves after 1 warmup solve)\n";
}

} // namespace

// Check the final residual without the solver's finite-only assumptions.
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("no-fast-math")]]
#endif
int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);

    try {
        if (argc == 2 && std::string_view(argv[1]) == "--header") {
            print_header();
            return 0;
        }
        if (argc != 5) {
            print_usage(argv[0]);
            return 1;
        }

        const bool mesh = std::string_view(argv[1]) == "mesh";
        const int side = mesh ? 0 : parse_positive_int(argv[1], "side", 2);
        const std::string_view order_str(argv[2]);
        const std::string_view variant_str(argv[3]);
        const int repeats = parse_positive_int(argv[4], "repeats", 1);

        auto load = [&]() -> HostProblem {
            if (mesh) {
                if (order_str != "thermal" && order_str != "rcm" && order_str != "grouped")
                    throw std::invalid_argument("expected thermal, rcm or grouped");
                Thermal t{std::string(order_str)};
                std::vector<double> inverse(t.rhs.size());
                for (int i = 0; i < int(inverse.size()); ++i) {
                    for (int k = t.rows[i]; k < t.rows[i + 1]; ++k) {
                        if (t.cols[k] == i) inverse[i] = 1.0 / t.values[k];
                    }
                    if (!(inverse[i] > 0 && std::isfinite(inverse[i])))
                        throw std::runtime_error("invalid diagonal");
                }
                return {0, int(t.rhs.size()), int(t.values.size()), std::move(t.rows),
                        std::move(t.cols), std::move(t.values), std::move(inverse),
                        std::move(t.rhs), std::move(t.exact)};
            }
            if (order_str == "spatial") return build_problem(side, Ordering::Spatial);
            if (order_str == "shuffled") return build_problem(side, Ordering::Shuffled);
            if (order_str == "blocked") return build_problem(side, Ordering::Blocked);
            throw std::invalid_argument("expected spatial, shuffled or blocked");
        };

        // Use prepare.py's native CSR format so other solvers see identical inputs.
        if (!mesh && variant_str == "export") {
            const HostProblem hp = load();
            const auto path = "data/" + std::to_string(side) + "-" + std::string(order_str) + ".bin";
            std::ofstream file(path, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write(reinterpret_cast<const char*>(&hp.n), sizeof(hp.n));
            file.write(reinterpret_cast<const char*>(&hp.nnz), sizeof(hp.nnz));
            auto write = [&](const auto& v) {
                file.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
            };
            write(hp.row_ptr);
            write(hp.col_idx);
            write(hp.values);
            write(hp.b);
            write(hp.x_true);
            file.close();
            return 0;
        }

        Variant variant{};
        if (variant_str == "plain") {
            variant = Variant::Plain;
        } else if (variant_str == "fused") {
            variant = Variant::Fused;
        } else if (variant_str == "jacobi") {
            variant = Variant::Jacobi;
        } else if (variant_str == "delta") {
            variant = Variant::Delta;
        } else if (variant_str == "split") {
            variant = Variant::Split;
        } else if (variant_str == "hybrid") {
            variant = Variant::Hybrid;
        } else {
            throw std::invalid_argument("invalid variant: " +
                                        std::string(variant_str));
        }

        const HostProblem hp = load();
        const DeviceProblem dp = upload_problem(hp);
        const bool compressed = variant == Variant::Delta || variant == Variant::Split;
        const auto offsets = compressed ? compress_columns(hp) : Offsets{};
        const int max_iters = std::max(1000, 10 * side);

        auto run_once = [&]() -> SolveResult {
            switch (variant) {
                case Variant::Plain:
                    return solve_plain_cg(dp, kTol, max_iters);
                case Variant::Fused:
                    return solve_fused_cg(dp, dp.col_idx, kTol, max_iters);
                case Variant::Delta:
                case Variant::Split:
                    return solve_fused_cg(dp, offsets, kTol, max_iters, variant == Variant::Split);
                case Variant::Jacobi:
                case Variant::Hybrid:
                    return solve_jacobi_pcg(dp, kTol, max_iters, variant == Variant::Hybrid);
            }
            throw std::logic_error("unhandled variant");
        };

        // Untimed warmup solve.
        const SolveResult warmup = run_once();
        Kokkos::fence();
        if (!warmup.converged) {
            throw std::runtime_error("warmup solve did not converge within max_iters");
        }

        // Timed full solves.
        std::vector<double> times(repeats);
        SolveResult last{};
        for (int rep = 0; rep < repeats; ++rep) {
            Kokkos::fence();
            const auto t0 = std::chrono::steady_clock::now();
            last = run_once();
            Kokkos::fence();
            const auto t1 = std::chrono::steady_clock::now();

            if (!last.converged) {
                throw std::runtime_error("timed solve did not converge within max_iters");
            }
            times[rep] = std::chrono::duration<double>(t1 - t0).count();
        }

        // Independently verify true residual and solution error on host.
        auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dp.x);
        double res2 = 0.0;
        double b2 = 0.0;
        double err2 = 0.0;
        double xtrue2 = 0.0;
        for (int row = 0; row < hp.n; ++row) {
            double ax = 0.0;
            for (int k = hp.row_ptr[row]; k < hp.row_ptr[row + 1]; ++k) {
                ax += hp.values[k] * h_x(hp.col_idx[k]);
            }
            const double ri = hp.b[row] - ax;
            res2 += ri * ri;
            b2 += hp.b[row] * hp.b[row];

            const double ei = h_x(row) - hp.x_true[row];
            err2 += ei * ei;
            xtrue2 += hp.x_true[row] * hp.x_true[row];
        }

        const double true_rel_res = std::sqrt(res2 / b2);
        const double rel_err = std::sqrt(err2 / xtrue2);
        if (!std::isfinite(true_rel_res) || true_rel_res > kTol) {
            throw std::runtime_error("independent true relative residual check failed: " +
                                     std::to_string(true_rel_res));
        }
        if (!std::isfinite(rel_err) || rel_err > 1e-3) {
            throw std::runtime_error("solution relative error check failed: " +
                                     std::to_string(rel_err));
        }

        std::sort(times.begin(), times.end());
        const double min_time_s = times.front();
        const double median_time_s =
            (repeats % 2 == 1) ? times[repeats / 2]
                               : 0.5 * (times[repeats / 2 - 1] + times[repeats / 2]);
        const double time_per_iter_ms =
            (last.iterations > 0) ? (1e3 * median_time_s / static_cast<double>(last.iterations))
                                  : 0.0;
        const int threads = Kokkos::DefaultExecutionSpace().concurrency();

        std::cout << side << ',' << hp.n << ',' << hp.nnz << ',' << order_str << ','
                  << variant_str << ',' << threads << ',' << repeats << ',' << last.iterations
                  << ',' << std::fixed << std::setprecision(6) << median_time_s << ','
                  << min_time_s << ',' << time_per_iter_ms << ',' << std::scientific
                  << std::setprecision(3) << last.recursive_rel_res << ',' << true_rel_res << ','
                  << rel_err << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
