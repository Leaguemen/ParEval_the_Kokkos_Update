#pragma once
#include "kokkos_shared.hpp"

// Shared by the stock solver and the comparison harness. A separate namespace
// lets the benchmark link the submitted global cg_calc_p alongside this one.
namespace tealeaf::original {
// Calculates a value for p
inline void cg_calc_p(const int x, const int y, const int halo_depth, const double beta, KView &p, KView &r) {
  Kokkos::parallel_for(
      x * y, KOKKOS_LAMBDA(const int &index) {
        const int kk = index % x;
        const int jj = index / x;

        if (kk >= halo_depth && kk < x - halo_depth && jj >= halo_depth && jj < y - halo_depth) {
          p(index) = beta * p(index) + r(index);
        }
      });
}
}  // namespace tealeaf::original
