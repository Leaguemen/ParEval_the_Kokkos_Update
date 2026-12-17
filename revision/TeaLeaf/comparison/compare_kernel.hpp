#pragma once
#include "../src/kokkos/cg_calc_p_kokkos.hpp"
#include "../src/kokkos/cg_calc_p_original.hpp"
#include "kernel_cases.hpp"

namespace tealeaf {
inline bool compare(Case c, std::mt19937 &rng) {
  const int size = c.x * c.y;
  KView reference_p("reference_p", size), reference_r("reference_r", size);
  KView p("p", size), r("r", size);
  auto initial_p = Kokkos::create_mirror(p);
  auto initial_r = Kokkos::create_mirror(r);
  initialize(c, rng, initial_p.data(), initial_r.data());
  Kokkos::deep_copy(reference_p, initial_p);
  Kokkos::deep_copy(reference_r, initial_r);
  Kokkos::deep_copy(p, initial_p);
  Kokkos::deep_copy(r, initial_r);
  original::cg_calc_p(c.x, c.y, c.halo, c.beta, reference_p, reference_r);
  cg_calc_p(c.x, c.y, c.halo, c.beta, p, r);
  Kokkos::fence();
  auto reference = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), reference_p);
  auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p);
  auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r);

  return check_cells(c, initial_p.data(), initial_r.data(), reference.data(), hp.data(), hr.data());
}

inline bool validate_kernel() {
  std::cout << std::setprecision(17) << "Backend: " << Kokkos::DefaultExecutionSpace::name() << '\n';
  std::cout << "Reference: TeaLeaf Kokkos cg_calc_p\n";
  return validate_cases(compare);
}
}  // namespace tealeaf
