#include "../../../drivers/cpp/benchmarks/histogram/21_histogram_bin_0-100/kokkos.cc"
#include <stdexcept>

int main(int argc, char **argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    Context *ctx = init();
    if (!validate(ctx)) throw std::runtime_error("Correct histogram rejected");
    compute(ctx);
    Kokkos::fence();
    reset(ctx);
    intentionallyWrong = true;
    if (validate(ctx)) throw std::runtime_error("Incorrect histogram accepted");
    destroy(ctx);
}
