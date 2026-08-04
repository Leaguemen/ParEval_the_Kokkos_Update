bool NO_INLINE xorContains(
    Kokkos::View<const int*> const& x,
    Kokkos::View<const int*> const& y,
    int val
) {
    int found_in_x = 0;
    int found_in_y = 0;
    Kokkos::parallel_reduce(
        "xor_contains_x", x.extent(0),
        KOKKOS_LAMBDA(const size_t i, int& found) {
            if (x(i) == val) found = 1;
        },
        Kokkos::Max<int>(found_in_x));
    Kokkos::parallel_reduce(
        "xor_contains_y", y.extent(0),
        KOKKOS_LAMBDA(const size_t i, int& found) {
            if (y(i) == val) found = 1;
        },
        Kokkos::Max<int>(found_in_y));
    return static_cast<bool>(found_in_x) != static_cast<bool>(found_in_y);
}
