#include "compare_kernel.hpp"

int main() {
  Kokkos::ScopeGuard guard;
  return tealeaf::validate_kernel() ? 0 : 1;
}
