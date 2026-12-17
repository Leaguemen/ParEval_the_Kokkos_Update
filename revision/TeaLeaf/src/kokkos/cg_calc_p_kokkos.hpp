#pragma once
#include "kokkos_shared.hpp"

void cg_calc_p(int x, int y, int halo_depth, double beta, KView &p, KView &r);
