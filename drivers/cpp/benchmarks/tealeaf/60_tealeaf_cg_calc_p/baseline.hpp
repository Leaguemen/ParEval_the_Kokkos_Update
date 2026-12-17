#pragma once

// The six correctness cases use TeaLeaf's Kokkos kernel on the selected backend.
#include "../../../../../revision/TeaLeaf/comparison/compare_kernel.hpp"
// ParEval reserves BestSequential for a separate sequential timing.
#include "../../../../../revision/TeaLeaf/src/serial/cg_calc_p.hpp"
