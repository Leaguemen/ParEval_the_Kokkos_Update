/* Main driver for generated Kokkos C++ code (CUDA backend).
 *
 * Externally provided benchmark hooks:
 *   - init() -> Context*
 *   - compute(ctx)
 *   - best(ctx)
 *   - validate(ctx) -> bool
 *   - reset(ctx)
 *   - destroy(ctx)
 */
#include <chrono>
#include <cstdio>
#include <cfloat>
#include <string>
#include <iostream>
#include <type_traits>

#include <Kokkos_Core.hpp>

static_assert(
    std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>,
    "The CUDA Kokkos driver requires CUDA as the default execution space."
);

class Context;
extern "C++" {
    Context *init();
    void compute(Context *ctx);
    void best(Context *ctx);
    bool validate(Context *ctx);
    void reset(Context *ctx);
    void destroy(Context *ctx);
}

int main(int argc, char **argv) {
    Kokkos::initialize(argc, argv);
    {
        // After Kokkos strips its own CLI args, we expect no remaining args.
        if (argc > 1) {
            std::printf("Usage: %s\n", argv[0]);
            Kokkos::finalize();
            return 1;
        }

        // Optional but useful to confirm CUDA backend + device selection.
        // Comment out if you want cleaner output.
        std::printf("KokkosDefaultExecutionSpace: %s\n", Kokkos::DefaultExecutionSpace::name());
        Kokkos::print_configuration(std::cout);

        const int NITER = 5;

        // initialize
        Context *ctx = init();

        // validate
        const bool isValid = validate(ctx);
        std::printf("Validation: %s\n", isValid ? "PASS" : "FAIL");
        if (!isValid) {
            destroy(ctx);
            Kokkos::finalize();
            return 0;
        }

        // Warm-up (optional): helps avoid first-launch overhead skewing results.
        compute(ctx);
        Kokkos::fence();
        reset(ctx);

        // benchmark (CUDA kernels are async; fence for correct timing)
        double totalTime = 0.0;
        Kokkos::Timer timer;
        for (int i = 0; i < NITER; i += 1) {
            Kokkos::fence();
            const double start = timer.seconds();
            compute(ctx);
            Kokkos::fence();
            totalTime += (timer.seconds() - start);

            reset(ctx);
        }
        std::printf("Time: %.*f\n", DBL_DIG - 1, totalTime / NITER);

        // benchmark best (also fence in case it uses Kokkos)
        totalTime = 0.0;
        for (int i = 0; i < NITER; i += 1) {
            Kokkos::fence();
            const double start = timer.seconds();
            best(ctx);
            Kokkos::fence();
            totalTime += (timer.seconds() - start);

            reset(ctx);
        }
        std::printf("BestSequential: %.*f\n", DBL_DIG - 1, totalTime / NITER);

        // cleanup
        destroy(ctx);
    }
    Kokkos::finalize();
    return 0;
}
