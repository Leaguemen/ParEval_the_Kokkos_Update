#pragma once
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

namespace tealeaf {
struct Case {
  int x, y, halo;
  double beta;
  bool uniform;
};

inline void initialize(Case c, std::mt19937 &rng, double *p, double *r) {
  std::uniform_real_distribution<double> sample(-10.0, 10.0);
  for (int i = 0; i < c.x * c.y; ++i) {
    p[i] = c.uniform ? 10.0 : sample(rng);
    r[i] = c.uniform ? 3.0 : sample(rng);
  }
}

inline bool check_cells(Case c, const double *initial_p, const double *initial_r,
                        const double *reference, const double *hp, const double *hr) {
  const int size = c.x * c.y;
  int differences = 0;
  std::cout << "Case " << c.x << 'x' << c.y << " halo=" << c.halo << " beta=" << c.beta << '\n';
  for (int i = 0; i < size; ++i) {
    const int x = i % c.x, y = i / c.x;
    const bool interior = x >= c.halo && x < c.x - c.halo && y >= c.halo && y < c.y - c.halo;
    const double expected = interior ? reference[i] : initial_p[i];
    const double tolerance = interior ? 1e-12 + 1e-12 * std::abs(expected) : 0.0;
    const bool equal = std::isfinite(hp[i]) && std::abs(hp[i] - expected) <= tolerance && hr[i] == initial_r[i];
    if (c.uniform || (!equal && differences == 0)) {
      std::cout << "  (" << x << ',' << y << ") p original=" << expected << " candidate=" << hp[i]
                << "  r original=" << initial_r[i] << " candidate=" << hr[i] << '\n';
    }
    if (!equal) ++differences;
  }
  std::cout << "  mismatched cells: " << differences << '/' << size << '\n';
  return differences == 0;
}

template <typename Compare>
bool validate_cases(Compare compare) {
  std::cout << std::setprecision(17);
  std::mt19937 rng(2026);
  const Case cases[] = {{5, 5, 1, 0.5, true}, {11, 7, 2, -0.37, false}, {9, 13, 1, 0, false},
                        {5, 5, 2, 1.2, false}, {4, 8, 2, 0.5, false}, {37, 23, 0, 0.91, false}};
  bool passed = true;
  for (auto c : cases) if (!compare(c, rng)) passed = false;
  std::cout << "Kernel: " << (passed ? "PASS" : "FAIL") << '\n';
  return passed;
}
}  // namespace tealeaf
