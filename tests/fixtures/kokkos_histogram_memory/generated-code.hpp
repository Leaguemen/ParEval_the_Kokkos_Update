#pragma once
#include <Kokkos_Core.hpp>

// Test both the acceptance and rejection paths without modifying LLM samples.
inline bool intentionallyWrong = false;

void binsBy10Count(Kokkos::View<const double*> const& x,
                   Kokkos::View<size_t[10]> &bins) {
    const bool wrong = intentionallyWrong;
    Kokkos::parallel_for("histogramFixture", 10, KOKKOS_LAMBDA(int bin) {
        size_t count = 0;
        for (size_t i = 0; i < x.extent(0); ++i) {
            if (static_cast<int>(x(i) / 10.0) == bin) ++count;
        }
        bins(bin) = count + (wrong ? 1 : 0);
    });
}
