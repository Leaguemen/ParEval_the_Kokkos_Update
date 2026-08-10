# Tutorial: Fixing the Non-LLM CUDA Benchmark Errors

This guide covers the 17 CUDA problem names whose results are not explained solely by a bad LLM generation. It does **not** apply any changes. Instead, it explains what to edit, why the edit is needed, and how to verify it.

The five purely natural LLM-error cases are intentionally excluded:

- `01_dense_la_solve`
- `06_fft_dft`
- `11_geometry_convex_hull_perimeter`
- `17_graph_highest_degree`
- `30_scan_prefix_sum`

Some problems below have two simultaneous causes. Fixing the benchmark makes the test fair, but an independently truncated or malformed generation can still fail. Do not interpret such a remaining failure as evidence that the benchmark fix was unsuccessful.

## Before making any changes

Work on one problem at a time. For most problems, the relevant files are:

- `drivers/cpp/benchmarks/<type>/<problem>/gpu.cu`: CUDA allocation, launch, and validation harness.
- `drivers/cpp/benchmarks/<type>/<problem>/baseline.hpp`: CPU reference used to calculate the expected result.
- `prompts/cuda-prompts.json`: prompt used for future CUDA generations.

Do not edit `llm_generated_codes/cuda-prompts-error-search.json` when fixing the benchmark. That file is experimental output and should remain a record of what the model originally generated. If a prompt or function signature changes, generate new outputs instead.

Run commands from the repository root. To retest one problem without overwriting the existing result file, use a temporary output:

```bash
.venv/bin/python drivers/run-all.py \
  --input_json llm_generated_codes/cuda-prompts-error-search.json \
  --output /tmp/cuda-fix-check.json \
  --include-models cuda \
  --problem PROBLEM_NAME \
  --yes-to-all \
  --log-build-errors \
  --log-runs
```

Replace `PROBLEM_NAME` with the exact problem name. When the prompt or signature has changed, first regenerate CUDA code against the revised prompt and use that new generated-output file for the test.

## 1. `00_dense_la_lu_decomp`

### Why the current setup is unfair

LU factorization proceeds in ordered pivot steps. Step `k + 1` cannot start until every thread has completed step `k`. The generated kernels use `cooperative_groups::grid_group::sync()` to express this device-wide barrier.

The harness has two incompatibilities:

1. It does not include `<cooperative_groups.h>`.
2. It launches the kernel with ordinary `<<<grid, block>>>` syntax, where `grid.sync()` is not legal.

Simply adding the header is **not** a complete fix. The current `N x N` logical grid can contain more blocks than can be resident simultaneously, so it may also be too large for a cooperative launch.

### Recommended fix: expose one LU step as a kernel

The most portable design is to let the host provide the global synchronization between pivot steps.

1. In `prompts/cuda-prompts.json`, change the requested interface from a complete factorization kernel to a step kernel, conceptually:

   ```cpp
   __global__ void luFactorizeStep(double *A, size_t N, size_t k);
   ```

2. State that the harness launches the kernel once for each `k` from `0` to `N - 1`.
3. In `drivers/cpp/benchmarks/dense_la/00_dense_la_lu_decomp/gpu.cu`, replace the single launch with a host loop:

   ```cpp
   for (size_t k = 0; k < ctx->N; ++k) {
       luFactorizeStep<<<ctx->gridSize, ctx->blockSize>>>(ctx->d_A, ctx->N, k);
       SYNC();
   }
   ```

4. Make the same change in `validate()`, using `TEST_SIZE`.
5. Update the explanatory comment at the top of `gpu.cu` so it agrees with the actual prompt.
6. Regenerate the CUDA solutions because the function signature has changed.

The synchronization after every launch is the global barrier. The generated step kernel no longer needs cooperative groups.

### Alternative fix

A cooperative kernel is possible, but the harness must include the cooperative-groups header, query cooperative-launch support, calculate the maximum simultaneously resident block count, use a grid-stride algorithm with no more than that number of blocks, and call `cudaLaunchCooperativeKernel`. This is substantially more complicated and contradicts the present `N x N` launch promise, so the multi-launch design is easier to explain and reproduce.

### Verification

- Compilation should no longer mention `cooperative_groups`.
- Check every CUDA call for an error after each step during development.
- Compare the packed `L/U` matrix against `correctLuFactorize` on several small matrices before running `N=512` validation.

## 2. `08_fft_split_fft`

### Cause

The generated kernels never get a fair compilation. The validator calls:

```cpp
fequal(h_r, test_r)
fequal(h_i, test_i)
```

The helper is declared with two template parameters:

```cpp
template <typename Vec, typename FType>
bool fequal(Vec const& a, Vec const& b, FType epsilon = 1e-6);
```

`FType` cannot be inferred when the third argument is omitted. A default function argument does not act as a default template type.

### Fix

In `drivers/cpp/benchmarks/fft/08_fft_split_fft/gpu.cu`, pass an explicit tolerance:

```cpp
if (!fequal(h_r, test_r, 1e-6) ||
    !fequal(h_i, test_i, 1e-6)) {
    // existing failure cleanup
}
```

An alternative repository-wide fix is to give `FType` a default type in `drivers/cpp/utilities.hpp`:

```cpp
template <typename Vec, typename FType = double>
bool fequal(Vec const& a, Vec const& b, FType epsilon = 1e-6);
```

The local `gpu.cu` change is lower risk because it cannot alter other benchmarks.

### Verification

First confirm that the file builds. Only after the harness compiles can validation tell you whether a particular generated FFT is numerically correct. If necessary, choose a justified tolerance based on the reference and input magnitude rather than increasing it merely to make a failure disappear.

## 3. `10_geometry_convex_hull`

### Cause

The kernel receives `hullSize`, but the harness uses it as the output capacity (`TEST_SIZE`). There is no parameter through which the kernel can report the actual number of hull vertices. The validator then sorts all `TEST_SIZE` output slots, including unused `{0, 0}` values, and compares the beginning of that array with the real hull.

Therefore, a correct hull can fail because unused zero entries move to the beginning when sorted.

### Recommended interface fix

Add a separate output count:

```cpp
__global__ void convexHull(
    const Point *points,
    size_t numPoints,
    Point *hull,
    size_t hullCapacity,
    size_t *actualHullSize);
```

Then update the prompt and harness together:

1. Add `size_t *d_actualHullSize` to `Context`.
2. Allocate it with `sizeof(size_t)`.
3. Before every launch, copy a zero count to the device.
4. Pass the pointer to the kernel.
5. Copy the count back after synchronization.
6. Reject an output if `actualHullSize > hullCapacity`.
7. Copy or consider only the first `actualHullSize` hull points.
8. Compare the two hulls as order-independent sets of points.
9. Free the count allocation in both validation cleanup and `destroy()`.
10. Update `prompts/cuda-prompts.json` and regenerate solutions.

The essential validator shape should be:

```cpp
size_t actualHullSize = 0;
COPY_D2H(&actualHullSize, d_actualHullSize, sizeof(size_t));

if (actualHullSize != correct.size() || actualHullSize > TEST_SIZE) {
    return false;
}

test.resize(actualHullSize);
COPY_D2H(test.data(), d_hull, actualHullSize * sizeof(Point));

sortPoints(correct);
sortPoints(test);
// Compare all actual hull vertices.
```

Do not use a floating-point NaN sentinel and then apply a normal sort comparator; NaNs do not provide the strict ordering expected by `std::sort`.

### Verification

Test known shapes before random inputs:

- a triangle;
- a square with interior points;
- duplicate points;
- collinear points, after deciding whether all boundary points or only extreme endpoints belong to the expected hull.

One original output is truncated and will remain an LLM failure even after this benchmark correction.

## 4. `12_geometry_smallest_triangle`

### Cause

This is a minimum reduction, but `*area` is initialized to `0.0`. Every valid nondegenerate triangle has a nonnegative area, so an atomic minimum starting at zero normally remains zero.

The conventional identity for a minimum reduction is positive infinity.

### Fix

1. Add `<limits>` to `drivers/cpp/benchmarks/geometry/12_geometry_smallest_triangle/gpu.cu` if it is not already available.
2. In `reset()`, initialize the newly allocated output:

   ```cpp
   const double initialArea = std::numeric_limits<double>::infinity();
   COPY_H2D(ctx->d_area, &initialArea, sizeof(double));
   ```

3. In every validation attempt, replace the copied `0.0` with the same infinity value:

   ```cpp
   double initialArea = std::numeric_limits<double>::infinity();
   COPY_H2D(d_area, &initialArea, sizeof(double));
   ```

4. In the CUDA prompt, explicitly state:

   > Before launch, `*area` is initialized to positive infinity. The kernel must atomically reduce candidate areas into it.

5. Keep the top-of-driver prompt comment synchronized with the JSON prompt.

### Edge cases

Decide what should happen when `N < 3`. Infinity is a useful “no candidate” result internally, but the public benchmark contract should explicitly define the expected result for that case.

### Verification

Test a three-point input with one known area, then a larger set where the minimum is not produced by the first thread. This checks both initialization and atomic reduction.

## 5. `13_geometry_closest_pair_2d`

### Cause

The CUDA harness initializes the output distance to zero but does not state this in the prompt. Three generations use the normal minimum-reduction assumption of positive infinity; two happen to guess that zero means “unset.” Hidden sentinel conventions make the evaluation depend on guessing the harness.

### Fix

Use positive infinity consistently:

```cpp
const double initialDistance = std::numeric_limits<double>::infinity();
COPY_H2D(d_distance, &initialDistance, sizeof(double));
```

Apply this in both:

- `reset()`, after allocating `ctx->d_distance`;
- every iteration of `validate()`.

Update `prompts/cuda-prompts.json` to say that the output starts at positive infinity and must be updated using a thread-safe minimum operation.

### Verification

Use a small input where the nearest pair appears late in the array. Confirm that the result changes from infinity to the expected distance and is independent of thread scheduling.

The alternative—retaining zero and documenting it as “unset”—is possible, but it forces every kernel to implement an unnecessary special case. Infinity is the normal reduction identity and is easier to reason about.

## 6. `14_geometry_closest_pair_1d`

This has the same defect as problem 13.

### Fix

In `drivers/cpp/benchmarks/geometry/14_geometry_closest_pair_1d/gpu.cu`:

1. Include `<limits>` if needed.
2. Initialize `ctx->d_distance` to `std::numeric_limits<double>::infinity()` in `reset()`.
3. Initialize validation `d_distance` to infinity before every launch.
4. Document the initial output state in the CUDA prompt.

### Verification

Try `[7, 3, 9, 12, 31, 1]`; the answer should be `2`. Also test duplicate numbers, where the correct minimum is exactly zero. Starting at infinity handles both cases naturally.

## 7. `25_reduce_xor`

### Immediate compilation defect

The validator uses `BOOL`, which is undefined:

```cpp
ALLOC(d_x, TEST_SIZE * sizeof(BOOL));
ALLOC(d_test, sizeof(BOOL));
```

### Minimal fix

In `drivers/cpp/benchmarks/reduce/25_reduce_xor/gpu.cu`, use the actual declared type:

```cpp
ALLOC(d_x, TEST_SIZE * sizeof(bool));
ALLOC(d_test, sizeof(bool));
```

This allows the harness to compile and exposes any independent kernel errors.

### Recommended robust interface

CUDA has no native byte-sized `atomicXor`. Several generations atomically modify the 32-bit word containing a `bool`, which is delicate when the declared allocation is only one byte. A cleaner benchmark interface uses a 32-bit result:

```cpp
__global__ void reduceLogicalXOR(
    const bool *x,
    size_t N,
    unsigned int *output);
```

Initialize it to zero, use `atomicXor(output, blockParity)`, and convert `test != 0` on the host. If you adopt this robust interface, update the prompt and regenerate the solutions.

### Verification

Use parity-focused inputs:

- no `true` values -> `false`;
- one `true` value -> `true`;
- two `true` values -> `false`;
- an odd number of `true` values spread across multiple blocks -> `true`.

## 8. `29_reduce_sum_of_min_of_pairs`

### Cause

The validator declares `d_y` but never allocates it. It then copies host data to that uninitialized pointer and passes it to the kernel. Because CUDA errors are not checked, the failure is reported as a simple validation mismatch.

### Fix

In `drivers/cpp/benchmarks/reduce/29_reduce_sum_of_min_of_pairs/gpu.cu`, add the missing allocation beside `d_x`:

```cpp
ALLOC(d_x, TEST_SIZE * sizeof(double));
ALLOC(d_y, TEST_SIZE * sizeof(double));
ALLOC(d_test, sizeof(double));
```

The existing cleanup already calls `FREE(d_y)`, so verify that every early-return path and the successful path still free it exactly once.

During debugging, check CUDA errors after copies, launches, and synchronization. For example:

```cpp
auto err = cudaGetLastError();
if (err != cudaSuccess) {
    std::cerr << cudaGetErrorString(err) << '\n';
    return false;
}
```

### Verification

Retest all five generations. A generation using `extern __shared__` can still fail because the harness launches with zero dynamic shared-memory bytes; that would be a separate generated-code/launch-contract issue revealed after the missing allocation is fixed.

## 9. `37_search_find_the_closest_number_to_pi`

### Cause

`validate()` allocates `d_closestToPiIndex`, initializes it, and later copies from it. However, the kernel is launched using `ctx->closestToPiIndex`, a different allocation. The copied validation result is therefore untouched.

### Fix

In `drivers/cpp/benchmarks/search/37_search_find_the_closest_number_to_pi/gpu.cu`, change the validation launch to use the local pointer:

```cpp
findClosestToPi<<<gridSize, blockSize>>>(
    d_x,
    TEST_SIZE,
    d_closestToPiIndex);
```

Initialize the candidate to an out-of-range sentinel:

```cpp
size_t tmpClosestToPiIndex = TEST_SIZE;
COPY_H2D(
    d_closestToPiIndex,
    &tmpClosestToPiIndex,
    sizeof(size_t));
```

The generated kernels already check whether the current index is below `N` before dereferencing it, so `N` is an appropriate “no winner yet” value. Add that initialization contract to the prompt.

For the performance path, initialize `ctx->closestToPiIndex` to `ctx->N` in `reset()` as well.

### Verification

Check a vector where element zero is not the winner; otherwise an incorrectly initialized zero can hide the bug. One generated output uses undefined `CUDART_INF` and will continue to fail compilation independently.

## 10. `40_sort_sort_an_array_of_complex_numbers_by_magnitude`

### Cause

This is an in-place sort over multiple CUDA blocks. Rank-sort generations must finish reading the original array before any thread overwrites it. `__syncthreads()` only synchronizes one block, while `grid.sync()` requires a cooperative launch that the harness does not provide.

Validation uses exactly one 1024-thread block, so the one passing output is not evidence that it is correct for the real `N = 2^17` run.

### Recommended fix: make the sort out-of-place

Change the generated interface to separate immutable input from output:

```cpp
__global__ void sortComplexByMagnitude(
    const cuDoubleComplex *input,
    cuDoubleComplex *output,
    size_t N);
```

With this interface, each thread may read all original elements, calculate a unique rank using original index as a tie-breaker, and write to `output[rank]`. No grid-wide read-before-write barrier is needed.

Harness steps:

1. Add an output device allocation to `Context`.
2. Copy random input only to the input allocation.
3. Launch with distinct input and output pointers.
4. Copy and validate the output allocation.
5. Free both allocations.
6. Update `prompts/cuda-prompts.json` and regenerate.
7. Make validation larger than one block so block-local synchronization cannot accidentally appear correct.

### Verification

Validate at `N=1025` or another value requiring at least two blocks, as well as at the real problem size. Include equal magnitudes such as `1+0i` and `0+1i`, and explicitly define whether their relative order matters.

One original generation is syntactically malformed and remains an independent LLM error.

## 11. `43_sort_sort_an_array_of_structs_by_key`

This problem has two separate benchmark defects.

### Defect A: exact tie order

The prompt orders records only by `startTime`, but the CUDA validator compares every field against the exact order produced by `std::sort`. For equal `startTime` values, either record order is valid unless the prompt specifies a secondary key or stability.

Port the tie-insensitive logic already used for the corrected CPU/OpenMP harness:

1. Confirm that output `startTime` values are nondecreasing.
2. Confirm that the output is a permutation of the original complete records.
3. Do not compare against one arbitrary `std::sort` tie order.

A practical permutation check is to sort an original copy and output copy using a total comparison over all fields (`startTime`, then `duration`, then `value`) and compare them after separately verifying `startTime` order.

### Defect B: in-place grid-wide barrier

As in problem 40, rank sorting in place needs a grid-wide read-before-write barrier. Use an out-of-place signature:

```cpp
__global__ void sortByStartTime(
    const Result *input,
    Result *output,
    size_t N);
```

Allocate a second device array, launch from input to output, validate output, update the prompt, and regenerate.

### Verification

Include this exact kind of test:

```text
[{startTime=8, duration=4, value=-1.22},
 {startTime=2, duration=10, value=1.0},
 {startTime=8, duration=3, value=0.0}]
```

Both possible orders of the two `startTime=8` records must pass, provided neither record is lost or modified.

## 12. `44_sort_sort_non-zero_elements`

### Cause

Four generated rank sorts correctly identify the need for a grid-wide barrier before overwriting the input, but the normal CUDA launch cannot provide it. The real input uses multiple blocks.

### Recommended out-of-place fix

Change the signature to:

```cpp
__global__ void sortIgnoreZero(
    const int *input,
    int *output,
    size_t N);
```

Before launch, copy the original input to `output`. This preserves zeros in their original slots. Each thread responsible for a nonzero value can then:

1. Compute its stable rank among nonzero input values.
2. Find the input position of the rank-th nonzero slot.
3. Write the value to that position in `output`.

All reads come from immutable `input`, so there is no grid-wide race.

Update the context, validation allocations, prompt, and generated solutions accordingly.

### Verification

Test:

- no zeros;
- all zeros;
- zeros at the beginning and end;
- repeated nonzero values;
- more than 1024 elements.

One original output is only a function opening and remains an LLM truncation.

## 13. `45_sparse_la_sparse_solve`

### Why this is a benchmark-design choice

The text says “general sparse linear system,” but the example is upper triangular and all five generations implement back substitution. Meanwhile, the validator generates arbitrary matrices. A practical general sparse solve also needs factorization workspace and multiple synchronization phases, which the one-kernel interface does not provide.

You must decide what the benchmark is intended to measure.

### Recommended simpler fix: make it explicitly upper triangular

This interpretation matches the existing example and generated algorithm family.

1. Change the prompt to say:

   > `A` is a nonsingular upper-triangular sparse matrix in COO format. Duplicate coordinates are not present. Every diagonal coordinate appears exactly once and is nonzero.

2. Replace the random input generator with one that constructs the diagonal first.
3. Add only unique coordinates satisfying `row <= column`.
4. Draw diagonal values away from zero, for example from `[-10, -1] U [1, 10]`.
5. Compute `b = A*x` from the same canonical COO representation.
6. Keep duplicate semantics documented even if duplicates are prohibited by this version.

Conceptual generator structure:

```cpp
std::set<std::pair<size_t, size_t>> used;

for (size_t i = 0; i < N; ++i) {
    double diagonal = randomNonzeroValue();
    A.push_back({i, i, diagonal});
    used.insert({i, i});
}

while (A.size() < requestedSize) {
    size_t row = rand() % N;
    size_t column = row + rand() % (N - row);
    if (used.insert({row, column}).second) {
        A.push_back({row, column, randomValue()});
    }
}
```

Add `<set>` if using this approach. Be careful when `row == N - 1`: `N - row` is one, so the expression is still valid.

### General-system alternative

If the benchmark truly needs a general solve, redesign it around multiple kernels and explicit workspace for pivoting/factorization. Update the signature, prompt, validation, and problem-size expectations. Do not merely change the example; the present single-kernel API still does not provide a fair practical interface.

### Verification

For the triangular version, reconstruct `A*x_test` and compare it with `b` in addition to comparing against the reference vector. This residual check tests the mathematical solution without depending entirely on one reference implementation.

## 14. `46_sparse_la_spmm`

### Cause

Validation creates:

```cpp
const size_t nVals = TEST_SIZE * TEST_SIZE * SPARSE_LA_SPARSITY;
```

With the current constants this is 1638 COO entries. However, `gridSize` is computed from `TEST_SIZE`, producing only one block of 1024 threads. The last 614 entries of `A` are never processed by kernels that assign one thread per `A` entry.

### Fix

In `drivers/cpp/benchmarks/sparse_la/46_sparse_la_spmm/gpu.cu`, calculate the validation grid from `nVals`:

```cpp
dim3 blockSize(1024);
dim3 gridSize((nVals + blockSize.x - 1) / blockSize.x);
```

Because `nVals` is declared immediately before the grid configuration, ensure the calculation occurs after `nVals` is available.

### Verification

Assert during development that:

```cpp
gridSize.x * blockSize.x >= nVals
```

Then retest all outputs. The five inspected kernels use atomic addition for collisions and should finally process every `A` entry.

## 15. `48_sparse_la_sparse_axpy`

### Cause

Validation allocates `z` with `TEST_SIZE=1024` elements but generates indices using `rand() % ctx->N`. `ctx->N` is the much larger performance problem size, so many generated indices are outside the validation allocation. The resulting illegal GPU writes produce runtime error `-11`.

### Fix

In the validation input loop of `drivers/cpp/benchmarks/sparse_la/48_sparse_la_sparse_axpy/gpu.cu`, change both arrays to use the validation size:

```cpp
h_x[i] = {
    rand() % TEST_SIZE,
    (rand() / (double)RAND_MAX) * 2.0 - 1.0
};
h_y[i] = {
    rand() % TEST_SIZE,
    (rand() / (double)RAND_MAX) * 2.0 - 1.0
};
```

Do not change the `reset()` path: there, `ctx->N` is correct because allocations are also based on `ctx->N`.

### Verification

Temporarily assert on the host that every validation index is below `TEST_SIZE`. Also check the result of `cudaDeviceSynchronize()` so future illegal accesses are reported at their source rather than as a later crash.

## 16. `49_sparse_la_sparse_lu_decomp`

### Cause

The validator generates arbitrary COO coordinates with replacement. This creates:

- duplicate coordinates;
- missing diagonal entries;
- zero or nearly zero pivots;
- singular matrices;
- matrices that require pivoting even though the requested output format does not specify a permutation.

That is not a reliable input domain for unpivoted `A=LU` factorization.

### Recommended data-generation fix

Generate a canonical nonsingular matrix before converting it to COO:

1. Start with a zero dense matrix or a set of unique COO coordinates.
2. Insert every diagonal coordinate exactly once.
3. Insert unique off-diagonal coordinates until the requested sparsity is reached.
4. Make the matrix strictly diagonally dominant:

   ```cpp
   A[i][i] = sum(abs(A[i][j]) for j != i) + 1.0;
   ```

5. Convert nonzero coordinates to COO without duplicates.
6. State in the prompt that COO coordinates are unique. If duplicates are allowed instead, state that they are summed and ensure every implementation, including the reference, uses that rule.

Diagonal dominance is useful because it guarantees a nonzero dominant diagonal and avoids many accidental singular/pivot failures. It does not solve every numerical concern, but it gives unpivoted LU a well-defined fair input domain.

### Synchronization fix

Parallel LU still has ordered pivot phases. Use the same host-controlled step-kernel design described for problem 00, or provide a legal occupancy-safe cooperative launch. Merely including cooperative-groups headers does not make an ordinary launch correct.

### Cleanup worth fixing at the same time

The current CUDA `destroy()` only deletes the context and the validation success path does not free its temporary device allocations. When implementing the benchmark correction, make sure `d_A`, `d_L`, and `d_U` are freed in both context destruction and every validation exit path. This is not the original validation mismatch, but it prevents repeated runs from leaking GPU memory.

### Verification

For each generated matrix:

1. Check `L` is lower triangular with unit diagonal.
2. Check `U` is upper triangular.
3. Reconstruct `L*U`.
4. Compare `L*U` with the canonical dense matrix represented by COO.

This reconstruction is a stronger correctness test than comparing two implementations element by element.

## 17. `51_stencil_edge_kernel`

### Cause A: host reference reads device-only memory

The CUDA prompt declares:

```cpp
__constant__ int edgeKernel[3][3] = { ... };
```

`baseline.hpp` is a host function, but it directly reads `edgeKernel`. NVCC warns that a `__constant__` device variable cannot be read in a host function. CPU and Kokkos do not have this problem because their prompt declares an ordinary host array.

### Fix the reference

Give the host reference its own coefficients. A safe local definition inside `correctConvolveKernel` is:

```cpp
static constexpr int hostEdgeKernel[3][3] = {
    {-1, -1, -1},
    {-1,  8, -1},
    {-1, -1, -1}
};
```

Then replace the baseline access with:

```cpp
sum += imageIn[x * N + y] * hostEdgeKernel[k + 1][l + 1];
```

Using a distinct name prevents the host reference from accidentally binding to the generated device symbol.

### Cause B: wrong byte counts in the performance reset

`reset()` copies only `N*N` bytes for arrays of `int`. Change both copies to:

```cpp
COPY_H2D(
    ctx->d_input,
    ctx->h_input.data(),
    ctx->N * ctx->N * sizeof(int));

COPY_H2D(
    ctx->d_output,
    ctx->h_output.data(),
    ctx->N * ctx->N * sizeof(int));
```

Validation already uses the correct byte count, but the timed performance path does not.

### Verification

Start with the 4x4 example in the prompt and compare every pixel, including boundaries. The current validator skips boundary pixels, so improve it to compare the complete output after confirming that both reference and prompt use zero padding outside the image.

## Recommended order of work

Fix and verify the least ambiguous defects first:

1. `25_reduce_xor` — undefined type.
2. `29_reduce_sum_of_min_of_pairs` — missing allocation.
3. `37_search_find_the_closest_number_to_pi` — wrong pointer.
4. `46_sparse_la_spmm` — undersized validation grid.
5. `48_sparse_la_sparse_axpy` — out-of-range indices.
6. `08_fft_split_fft` — template deduction failure.
7. `51_stencil_edge_kernel` — invalid host reference and byte counts.
8. `12`, `13`, and `14` — explicit minimum-reduction identity.
9. `10` — add a real hull count.
10. `43` — correct tie validation, then redesign the sort interface.
11. `40` and `44` — redesign in-place multi-block sorts as out-of-place operations.
12. `00` and `49` — introduce host-controlled LU phases.
13. `45` — first decide whether the benchmark is triangular or general.

After each correction, keep three questions separate:

1. **Does the harness build and run correctly?**
2. **Does the test now represent the contract stated in the prompt?**
3. **Does each generated kernel satisfy that fair contract?**

Only the third question measures the LLM.
