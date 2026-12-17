#pragma once

namespace tealeaf::omp {
// Calculates p
inline void cg_calc_p(const int x, const int y, const int halo_depth, const double beta, double *p, const double *r) {
#ifdef OMP_TARGET
  #pragma omp target teams distribute parallel for simd collapse(2)
#else
  #pragma omp parallel for
#endif
  for (int jj = halo_depth; jj < y - halo_depth; ++jj) {
    for (int kk = halo_depth; kk < x - halo_depth; ++kk) {
      const int index = kk + jj * x;

      p[index] = beta * p[index] + r[index];
    }
  }
}
}  // namespace tealeaf::omp
