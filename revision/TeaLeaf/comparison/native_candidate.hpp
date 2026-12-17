#pragma once

#ifdef USE_CUDA
#include <cuda_runtime.h>
__global__ void cg_calc_p(int x_inner, int y_inner, int halo_depth, double beta, const double *r, double *p);
#else
#ifdef USE_OMP
#include <omp.h>
#endif
void cg_calc_p(int x, int y, int halo_depth, double beta, double *p, const double *r);
#endif
