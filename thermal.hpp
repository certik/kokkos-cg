#pragma once

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Local native-endian cache produced by prepare.py.
struct Thermal {
    std::vector<int> rows, cols;
    std::vector<double> values, rhs, exact;

    explicit Thermal(const std::string& order) {
        static_assert(sizeof(int) == 4 && sizeof(double) == 8);
        const auto path = "data/" + order + ".bin";
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open " + path + "; run prepare.py");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        auto read = [&](auto& v, int size) {
            v.resize(size);
            file.read(reinterpret_cast<char*>(v.data()), size * sizeof(v[0]));
        };
        std::vector<int> shape;
        read(shape, 2);
        const int n = shape[0], nnz = shape[1];
        if (n != 1228045 || nnz != 8580313)
            throw std::runtime_error("unexpected thermal2 dimensions");
        read(rows, n + 1);
        read(cols, nnz);
        read(values, nnz);
        read(rhs, n);
        read(exact, n);
        if (rows.front() != 0 || rows.back() != nnz ||
            !std::is_sorted(rows.begin(), rows.end()) ||
            !std::all_of(cols.begin(), cols.end(), [n](int j) { return j >= 0 && j < n; }))
            throw std::runtime_error("invalid thermal2 CSR indices");
    }
};
