#include "solver.hpp"
#include "thermal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr double kRadius = 1.65;
constexpr double kRadius2 = kRadius * kRadius;
constexpr double kJitter = 0.4;
constexpr double kShift = 0.02;
constexpr uint64_t kSeed = 0x9e3779b97f4a7c15ULL;

enum class Ordering { Spatial, Shuffled, Blocked };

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

    // Match the original GCC export: accumulate rounded products in the RHS.
    prob.b.resize(prob.n);
    for (int row = 0; row < prob.n; ++row) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
        double sum = 0.0;
        for (int k = prob.row_ptr[row]; k < prob.row_ptr[row + 1]; ++k) {
            sum += prob.values[k] * prob.x_true[prob.col_idx[k]];
        }
        prob.b[row] = sum;
    }

    return prob;
}

template<class T>
Kokkos::View<T*> upload(const std::string& name, const std::vector<T>& src) {
    Kokkos::View<T*> dst(name, src.size());
    auto host = Kokkos::create_mirror_view(dst);
    std::copy(src.begin(), src.end(), host.data());
    Kokkos::deep_copy(dst, host);
    return dst;
}

DeviceProblem upload_problem(const HostProblem& hp, bool compressed, std::vector<int>& packed_row) {
    DeviceProblem dp;
    if (hp.n > std::numeric_limits<int>::max() - (height - 1))
        throw std::runtime_error("padded vectors exceed 32-bit indexing");
    dp.n = ((hp.n - 1) / height + 1) * height;
    dp.x = Kokkos::View<double*>("x", dp.n);
    dp.r = Kokkos::View<double*>("r", dp.n);
    dp.p = Kokkos::View<double*>("p", dp.n);
    dp.Ap = Kokkos::View<double*>("Ap", dp.n);

    // Apply the local SELL permutation to both axes and the vectors, so
    // consecutive lanes can read p and store Ap without a row lookup.
    auto length = [&](int i) { return hp.row_ptr[i + 1] - hp.row_ptr[i]; };
    std::vector<int> order(hp.n);
    std::iota(order.begin(), order.end(), 0);
    packed_row.resize(hp.n);
    std::vector<int> diag_pos;
    if constexpr (height > 1) {
        for (int first = 0; first < hp.n;) {
            const int last = first + std::min(512, hp.n - first);
            std::stable_sort(order.begin() + first, order.begin() + last,
                             [&](int i, int j) { return length(i) < length(j); });
            first = last;
        }
        for (int i = 0; i < hp.n; ++i) packed_row[order[i]] = i;
        if (compressed) {
            bool fits = true;
            for (int i = 0; i < hp.n; ++i) {
                for (int k = hp.row_ptr[i]; k < hp.row_ptr[i + 1]; ++k) {
                    const int j = hp.col_idx[k];
                    if (!std::in_range<int16_t>(j - i))
                        throw std::runtime_error("column offset exceeds int16; reorder or use fused");
                    if (!std::in_range<int16_t>(packed_row[j] - packed_row[i])) fits = false;
                }
            }
            // Sorting must not make an otherwise representable matrix invalid.
            if (!fits) {
                std::iota(order.begin(), order.end(), 0);
                packed_row = order;
            }
        }
        std::vector<double> b(dp.n), inv(dp.n), diag(dp.n);
        diag_pos.resize(hp.n);
        for (int i = 0; i < hp.n; ++i) {
            const int row = order[i];
            b[i] = hp.b[row];
            inv[i] = hp.inv_diag[row];
            int k = hp.row_ptr[row];
            while (k < hp.row_ptr[row + 1] && hp.col_idx[k] != row) ++k;
            if (k == hp.row_ptr[row + 1]) throw std::runtime_error("missing diagonal");
            diag_pos[row] = k;
            diag[i] = hp.values[k];
        }
        dp.b = upload("b", b);
        dp.inv_diag = upload("inv_diag", inv);
        dp.diagonal = upload("diagonal", diag);
    } else {
        packed_row = order;
        dp.inv_diag = upload("inv_diag", hp.inv_diag);
        dp.b = upload("b", hp.b);
        // Use the existing row order. A run endpoint lets the solver skip
        // reading the intermediate CSR offsets on every iteration.
        std::vector<int> ends(hp.n);
        int runs = 0;
        for (int i = hp.n - 1; i >= 0; --i) {
            if (i + 1 == hp.n || length(i) != length(i + 1)) {
                ends[i] = i + 1;
                ++runs;
            } else {
                ends[i] = ends[i + 1];
            }
        }
        if (runs <= hp.n / 4) dp.run_end = upload("run_end", ends);
    }

    std::vector<int> starts{0}, columns;
    std::vector<int16_t> offsets;
    std::vector<double> values;
    values.reserve(hp.nnz);
    if (compressed) offsets.reserve(hp.nnz);
    else columns.reserve(hp.nnz);
    for (int first = 0; first < hp.n;) {
        const int count = std::min(height, hp.n - first);
        constexpr int skip = height > 1 ? 1 : 0;
        int width = 0;
        for (int a = 0; a < count; ++a)
            width = std::max(width, length(order[first + a]) - skip);
        if (width > std::numeric_limits<int>::max() / height - starts.back())
            throw std::runtime_error("packed matrix exceeds 32-bit indexing");
        for (int k = 0; k < width; ++k) {
            for (int a = 0; a < height; ++a) {
                const int row = a < count ? order[first + a] : 0;
                const bool valid = a < count && k < length(row) - skip;
                int pos = valid ? hp.row_ptr[row] + k : 0;
                if constexpr (height > 1) {
                    if (valid && pos >= diag_pos[row]) ++pos;
                }
                const int col = valid ? packed_row[hp.col_idx[pos]] : first + a;
                values.push_back(valid ? hp.values[pos] : 0.0);
                if (compressed) {
                    const int delta = col - (first + a);
                    if (!std::in_range<int16_t>(delta))
                        throw std::runtime_error("column offset exceeds int16; reorder or use fused");
                    offsets.push_back(static_cast<int16_t>(delta));
                } else {
                    columns.push_back(col);
                }
            }
        }
        starts.push_back(static_cast<int>(values.size()) / height);
        first += count;
    }
    dp.slice_ptr = upload("slice_ptr", starts);
    dp.values = upload("values", values);
    if (compressed) dp.offsets = upload("offsets", offsets);
    else dp.col_idx = upload("columns", columns);
    return dp;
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
        const bool compressed = variant == Variant::Delta || variant == Variant::Split;
        std::vector<int> packed_row;
        const DeviceProblem dp = upload_problem(hp, compressed, packed_row);
        const int max_iters = std::max(1000, 10 * side);

        auto run_once = [&]() -> SolveResult {
            return solve(dp, variant, max_iters);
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
                ax += hp.values[k] * h_x(packed_row[hp.col_idx[k]]);
            }
            const double ri = hp.b[row] - ax;
            res2 += ri * ri;
            b2 += hp.b[row] * hp.b[row];

            const double ei = h_x(packed_row[row]) - hp.x_true[row];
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
