#pragma once
#include "../../../../../revision/TeaLeaf/comparison/kernel_cases.hpp"
#include "../../../../../revision/TeaLeaf/comparison/native_candidate.hpp"
#include "../../../../../revision/TeaLeaf/src/serial/cg_calc_p.hpp"
#include <algorithm>
#include <vector>

constexpr tealeaf::Case workload{DRIVER_PROBLEM_SIZE, DRIVER_PROBLEM_SIZE, 2, -0.37, true};

struct HostGrid {
    explicit HostGrid(tealeaf::Case c) : p(c.x * c.y), r(c.x * c.y) {}
    std::vector<double> p, r;

    void reset() {
        std::fill(p.begin(), p.end(), 10.0);
        std::fill(r.begin(), r.end(), 3.0);
    }
};

inline void sequential(HostGrid &grid) {
    tealeaf::serial::cg_calc_p(workload.x, workload.y, workload.halo, workload.beta,
                               grid.p.data(), grid.r.data());
}
