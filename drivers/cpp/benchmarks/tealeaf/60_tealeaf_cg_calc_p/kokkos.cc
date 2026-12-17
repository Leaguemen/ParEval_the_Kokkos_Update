#include "baseline.hpp"

// cg_candidate supplies the generated KView overload to both executables.
struct Context {
    static constexpr int side = DRIVER_PROBLEM_SIZE;
    static constexpr int halo = 2;
    static constexpr double beta = -0.37;
    KView p{"p", side * side}, r{"r", side * side};
    Kokkos::View<double *, Kokkos::HostSpace> host_p{"host_p", side * side};
    Kokkos::View<double *, Kokkos::HostSpace> host_r{"host_r", side * side};
};

void reset(Context *ctx) {
    Kokkos::deep_copy(ctx->host_p, 10.0);
    Kokkos::deep_copy(ctx->host_r, 3.0);
    Kokkos::deep_copy(ctx->p, ctx->host_p);
    Kokkos::deep_copy(ctx->r, ctx->host_r);
}

Context *init() {
    auto *ctx = new Context;
    reset(ctx);
    return ctx;
}

void compute(Context *ctx) {
    cg_calc_p(ctx->side, ctx->side, ctx->halo, ctx->beta, ctx->p, ctx->r);
}

void best(Context *ctx) {
    tealeaf::serial::cg_calc_p(ctx->side, ctx->side, ctx->halo, ctx->beta,
                                ctx->host_p.data(), ctx->host_r.data());
}

bool validate(Context *ctx) {
    if (!tealeaf::validate_kernel()) return false;

    // Match the model driver's five timed iterations. Keep resets out of
    // the measurements and restore the same inputs for the generated code.
    constexpr int iterations = 5;
    double total = 0.0;
    for (int i = 0; i < iterations; ++i) {
        Kokkos::fence();
        Kokkos::Timer timer;
        tealeaf::original::cg_calc_p(ctx->side, ctx->side, ctx->halo, ctx->beta, ctx->p, ctx->r);
        Kokkos::fence();
        total += timer.seconds();
        reset(ctx);
    }
    std::cout << "OriginalKokkos: " << total / iterations << '\n';
    return true;
}

void destroy(Context *ctx) {
    delete ctx;
}
