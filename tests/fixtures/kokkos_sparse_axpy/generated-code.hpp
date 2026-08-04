struct Element {
    size_t index;
    double value;
};

void NO_INLINE sparseAxpy(
    double alpha,
    Kokkos::View<const Element*> x,
    Kokkos::View<const Element*> y,
    Kokkos::View<double*> z
) {
    Kokkos::parallel_for("sparse_axpy_x", x.extent(0), KOKKOS_LAMBDA(const size_t i) {
        Kokkos::atomic_add(&z(x(i).index), alpha * x(i).value);
    });
    Kokkos::parallel_for("sparse_axpy_y", y.extent(0), KOKKOS_LAMBDA(const size_t i) {
        Kokkos::atomic_add(&z(y(i).index), y(i).value);
    });
    Kokkos::fence();
}
