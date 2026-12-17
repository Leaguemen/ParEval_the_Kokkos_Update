#include "native.hpp"
#include "../../../../../revision/TeaLeaf/src/cuda/cg_calc_p.hpp"
#include <stdexcept>

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct DeviceGrid {
    double *p, *r;
    size_t bytes;

    explicit DeviceGrid(tealeaf::Case c) : bytes(c.x * c.y * sizeof(double)) {
        check(cudaMalloc(&p, bytes));
        check(cudaMalloc(&r, bytes));
    }

    DeviceGrid(const DeviceGrid &) = delete;
    DeviceGrid &operator=(const DeviceGrid &) = delete;
    ~DeviceGrid() {
        cudaFree(p);
        cudaFree(r);
    }

    void upload(const HostGrid &grid) {
        check(cudaMemcpy(p, grid.p.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(r, grid.r.data(), bytes, cudaMemcpyHostToDevice));
    }

    void download(HostGrid &grid) const {
        check(cudaMemcpy(grid.p.data(), p, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(grid.r.data(), r, bytes, cudaMemcpyDeviceToHost));
    }
};

// TeaLeaf launches a 1D grid over the interior, passing r before p.
// Use one block for the empty case so the submission's bounds check is tested.
static void launch(tealeaf::Case c, DeviceGrid &grid, bool original) {
    const int nx = c.x - 2 * c.halo, ny = c.y - 2 * c.halo;
    constexpr int threads = 256;
    const int blocks = std::max(1, (nx * ny + threads - 1) / threads);
    if (original)
        tealeaf::cuda::cg_calc_p<<<blocks, threads>>>(nx, ny, c.halo, c.beta, grid.r, grid.p);
    else
        cg_calc_p<<<blocks, threads>>>(nx, ny, c.halo, c.beta, grid.r, grid.p);
    check(cudaGetLastError());
}

struct Context {
    HostGrid host{workload};
    DeviceGrid device{workload};
};

void reset(Context *ctx) {
    ctx->host.reset();
    ctx->device.upload(ctx->host);
}

Context *init() {
    auto *ctx = new Context;
    reset(ctx);
    return ctx;
}

void destroy(Context *ctx) { delete ctx; }
void best(Context *ctx) { sequential(ctx->host); }
void compute(Context *ctx) { launch(workload, ctx->device, false); }

static bool compare(tealeaf::Case c, std::mt19937 &rng) {
    HostGrid input(c), expected(c), trial(c);
    tealeaf::initialize(c, rng, input.p.data(), input.r.data());
    DeviceGrid device(c);
    device.upload(input);
    launch(c, device, true);
    device.download(expected);
    device.upload(input);
    launch(c, device, false);
    device.download(trial);
    return tealeaf::check_cells(c, input.p.data(), input.r.data(), expected.p.data(),
                                trial.p.data(), trial.r.data());
}

bool validate(Context *ctx) {
    std::cout << "Reference: TeaLeaf CUDA\n";
    if (!tealeaf::validate_cases(compare)) return false;

    // Match cuda-driver.cu's event timing and convert milliseconds to seconds.
    constexpr int iterations = 5;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    double total = 0.0;
    for (int i = 0; i < iterations; ++i) {
        check(cudaEventRecord(start));
        launch(workload, ctx->device, true);
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        total += ms / 1000.0;
        reset(ctx);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    std::cout << "OriginalNative: " << total / iterations << '\n';
    return true;
}
