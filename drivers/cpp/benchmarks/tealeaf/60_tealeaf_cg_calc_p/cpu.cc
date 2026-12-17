#include "native.hpp"
#include <chrono>

#ifdef USE_OMP
#include "../../../../../revision/TeaLeaf/src/omp/cg_calc_p.hpp"
namespace reference = tealeaf::omp;
constexpr int iterations = 30;  // omp-driver.cc
#else
namespace reference = tealeaf::serial;
constexpr int iterations = 5;   // serial-driver.cc
#endif

struct Context : HostGrid {
    Context() : HostGrid(workload) { reset(); }
};

Context *init() { return new Context; }
void reset(Context *ctx) { ctx->reset(); }
void destroy(Context *ctx) { delete ctx; }
void best(Context *ctx) { sequential(*ctx); }

void compute(Context *ctx) {
    cg_calc_p(workload.x, workload.y, workload.halo, workload.beta, ctx->p.data(), ctx->r.data());
}

static bool compare(tealeaf::Case c, std::mt19937 &rng) {
    HostGrid input(c);
    tealeaf::initialize(c, rng, input.p.data(), input.r.data());
    HostGrid expected = input, trial = input;
    reference::cg_calc_p(c.x, c.y, c.halo, c.beta, expected.p.data(), expected.r.data());
    cg_calc_p(c.x, c.y, c.halo, c.beta, trial.p.data(), trial.r.data());
    return tealeaf::check_cells(c, input.p.data(), input.r.data(), expected.p.data(),
                                trial.p.data(), trial.r.data());
}

bool validate(Context *ctx) {
#ifdef USE_OMP
    std::cout << "Reference: TeaLeaf OpenMP, threads=" << omp_get_max_threads() << '\n';
#else
    std::cout << "Reference: TeaLeaf Serial\n";
#endif
    if (!tealeaf::validate_cases(compare)) return false;

    using Clock = std::chrono::steady_clock;
    double total = 0.0;
    for (int i = 0; i < iterations; ++i) {
        auto start = Clock::now();
        reference::cg_calc_p(workload.x, workload.y, workload.halo, workload.beta,
                             ctx->p.data(), ctx->r.data());
        total += std::chrono::duration<double>(Clock::now() - start).count();
        reset(ctx);
    }
    std::cout << "OriginalNative: " << total / iterations << '\n';
    return true;
}
