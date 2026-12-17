// Example candidate. KView and Kokkos are provided by the harness.
void cg_calc_p(int x, int y, int halo_depth, double beta, KView &p, KView &r) {
  const int width = x - 2 * halo_depth;
  const int height = y - 2 * halo_depth;
  if (width <= 0 || height <= 0) return;
  Kokkos::parallel_for("cg_calc_p", width * height, KOKKOS_LAMBDA(int i) {
    const int cell = (i / width + halo_depth) * x + i % width + halo_depth;
    p(cell) = beta * p(cell) + r(cell);
  });
}
