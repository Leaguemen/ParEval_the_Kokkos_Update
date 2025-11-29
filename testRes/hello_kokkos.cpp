#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        // Print from main thread
        std::cout << "Hello from main!" << std::endl;

        // Run a parallel_for loop on CPU OpenMP threads
        int N = 10;
        Kokkos::parallel_for("HelloLoop", N, KOKKOS_LAMBDA(int i) {
            printf("Hello from iteration %d on thread!\n", i);
        });
    }
    Kokkos::finalize();

    return 0;
}