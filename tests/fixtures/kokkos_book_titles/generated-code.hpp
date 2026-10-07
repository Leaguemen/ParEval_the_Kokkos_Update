#pragma once
#include <Kokkos_Core.hpp>

struct Book {
    const char *title;
    int pages;
};

// Known-correct fixture, separate from the archived LLM samples.
size_t findLastShortBook(Kokkos::View<const Book*> const& books) {
    size_t lastPlusOne = 0;
    Kokkos::parallel_reduce("lastShortBook", books.extent(0),
        KOKKOS_LAMBDA(size_t i, size_t& candidate) {
            if (books(i).pages < 100 && candidate < i + 1) {
                candidate = i + 1;
            }
        }, Kokkos::Max<size_t>(lastPlusOne));
    return lastPlusOne - 1;
}
