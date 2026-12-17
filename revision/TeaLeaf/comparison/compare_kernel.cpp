#include "cg_calc_p_kokkos.hpp"
#include "../src/serial/cg_calc_p.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

struct Case {
  int x, y, halo;
  double beta;
  bool uniform;
};

bool compare(Case c, std::mt19937 &rng) {
  const int size = c.x * c.y;
  std::uniform_real_distribution<double> sample(-10.0, 10.0);
  std::vector<double> expected(size), residual(size);
  KView p("p", size), r("r", size);
  auto hp = Kokkos::create_mirror(p);
  auto hr = Kokkos::create_mirror(r);
  for (int i = 0; i < size; ++i) {
    hp(i) = expected[i] = c.uniform ? 10.0 : sample(rng);
    hr(i) = residual[i] = c.uniform ? 3.0 : sample(rng);
  }
  Kokkos::deep_copy(p, hp);
  Kokkos::deep_copy(r, hr);
  cg_calc_p(c.x, c.y, c.halo, c.beta, expected.data(), residual.data());
  cg_calc_p(c.x, c.y, c.halo, c.beta, p, r);
  Kokkos::fence();
  Kokkos::deep_copy(hp, p);
  Kokkos::deep_copy(hr, r);

  int differences = 0;
  std::cout << "Case " << c.x << 'x' << c.y << " halo=" << c.halo << " beta=" << c.beta << '\n';
  for (int i = 0; i < size; ++i) {
    const int x = i % c.x, y = i / c.x;
    const bool interior = x >= c.halo && x < c.x - c.halo && y >= c.halo && y < c.y - c.halo;
    const double tolerance = interior ? 1e-12 + 1e-12 * std::abs(expected[i]) : 0.0;
    const bool equal = std::isfinite(hp(i)) && std::abs(hp(i) - expected[i]) <= tolerance && hr(i) == residual[i];
    if (c.uniform || (!equal && differences == 0)) {
      std::cout << "  (" << x << ',' << y << ") p original=" << expected[i] << " candidate=" << hp(i)
                << "  r original=" << residual[i] << " candidate=" << hr(i) << '\n';
    }
    if (!equal) ++differences;
  }
  std::cout << "  mismatched cells: " << differences << '/' << size << '\n';
  return differences == 0;
}

int main() {
  Kokkos::ScopeGuard guard;
  std::cout << std::setprecision(17) << "Backend: " << Kokkos::DefaultExecutionSpace::name() << '\n';
  std::mt19937 rng(2026);
  const Case cases[] = {{5, 5, 1, 0.5, true}, {11, 7, 2, -0.37, false}, {9, 13, 1, 0, false},
                        {5, 5, 2, 1.2, false}, {4, 8, 2, 0.5, false}, {37, 23, 0, 0.91, false}};
  bool passed = true;
  for (auto c : cases) if (!compare(c, rng)) passed = false;
  std::cout << "Kernel: " << (passed ? "PASS" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
