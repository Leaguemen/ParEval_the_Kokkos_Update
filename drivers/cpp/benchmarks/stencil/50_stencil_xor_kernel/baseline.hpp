#pragma once
#include <vector>

/* Set every cell's value to 1 if it has exactly one neighbor that's a 1. Otherwise set it to 0.
   Note that we only consider neighbors and not input_{i,j} when computing output_{i,j}.
   input and output are NxN grids of ints in row-major.
   Example:

   input: [[0, 1, 1, 0],
           [1, 0, 0, 0],
           [0, 0, 0, 0],
           [0, 1, 0, 0]
   output: [[0, 0, 1, 1],
            [1, 0, 0, 1],
            [0, 0, 1, 0],
            [1, 0, 1, 0]]
*/
void NO_INLINE correctCellsXOR(std::vector<int> const& input, std::vector<int> &output, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            int count = 0;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    if (di == 0 && dj == 0) continue;
                    const long ni = static_cast<long>(i) + di;
                    const long nj = static_cast<long>(j) + dj;
                    if (ni >= 0 && nj >= 0 && ni < static_cast<long>(N) &&
                        nj < static_cast<long>(N) && input[ni * N + nj] == 1) {
                        ++count;
                    }
                }
            }
            output[i*N + j] = (count == 1) ? 1 : 0;
        }
    }
}
