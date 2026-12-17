// Compares the kernels from this repository with PyTorch's native (ATen) ones,
// on the configurations both support: float, square odd filters, equal strides,
// padding of FILTER_SIZE / 2, no dilation, no bias and one filter per channel.
//
// Usage: ./benchmark [B C H W [repetitions]]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "AtenDepthwiseConv2d.cuh"
#include "DepthwiseConvBackward.cuh"
#include "DepthwiseConvBackwardGrad.cuh"
#include "DepthwiseConvForward.cuh"

// Block sizes of this repository's kernels, can be changed with e.g. make BLOCK_X=32
#ifndef BLOCK_X
#define BLOCK_X 16
#endif
#ifndef BLOCK_Y
#define BLOCK_Y 16
#endif
#ifndef GRAD_BLOCK
#define GRAD_BLOCK 256
#endif

// Grid y and z dimensions are limited by CUDA
constexpr int MAX_GRID_Y = 65535;
constexpr int WARMUP_RUNS = 5;

#define CUDA_CHECK(call) checkCuda((call), #call, __LINE__)

void checkCuda(const cudaError_t error, const char* call, const int line) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "benchmark.cu:%d: %s failed: %s\n", line, call, cudaGetErrorString(error));
    std::exit(1);
}



// Device tensor, filled with small random integers so that all sums are exact in float
// and the results of both implementations can be compared for equality
struct Tensor {
    size_t size;
    float* data = nullptr;

    explicit Tensor(const size_t size) : size(size) {
        CUDA_CHECK(cudaMalloc(&data, size * sizeof(float)));
    }
    ~Tensor() { cudaFree(data); }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    void fillRandom(std::mt19937& generator) {
        std::uniform_int_distribution<int> distribution(-4, 4);
        std::vector<float> host(size);
        for (float& value : host) value = static_cast<float>(distribution(generator));
        CUDA_CHECK(cudaMemcpy(data, host.data(), size * sizeof(float), cudaMemcpyHostToDevice));
    }
    void fillBytes(const int byte) {
        CUDA_CHECK(cudaMemset(data, byte, size * sizeof(float)));
    }
    std::vector<float> toHost() const {
        std::vector<float> host(size);
        CUDA_CHECK(cudaMemcpy(host.data(), data, size * sizeof(float), cudaMemcpyDeviceToHost));
        return host;
    }
};



struct Timer {
    cudaEvent_t start, stop;

    Timer() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }
    ~Timer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    template <typename Launch>
    float milliseconds(const Launch& launch) {
        float time = 0.0f;
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&time, start, stop));
        return time;
    }
};

float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// Checks that both launches give the same result, then times them alternately.
// Returns whether the results matched.
template <typename OursLaunch, typename AtenLaunch>
bool compare(
        const char* name, const int filterSize, const int stride, const int repetitions,
        Tensor& oursResult, Tensor& atenResult, const int oursInitialByte,
        const OursLaunch& ours, const AtenLaunch& aten) {
    Timer timer;
    // 0xFF bytes are NaN, so any value a kernel does not write is reported as a mismatch
    oursResult.fillBytes(oursInitialByte);
    atenResult.fillBytes(0xFF);
    timer.milliseconds(ours);
    timer.milliseconds(aten);
    const std::vector<float> oursHost = oursResult.toHost();
    const std::vector<float> atenHost = atenResult.toHost();
    size_t mismatches = 0;
    for (size_t i = 0; i < oursHost.size(); ++i) {
        mismatches += !(oursHost[i] == atenHost[i]);
    }
    // Swap the order on every repetition, so neither one always runs first
    std::vector<float> oursTimes, atenTimes;
    for (int run = -WARMUP_RUNS; run < repetitions; ++run) {
        float oursTime, atenTime;
        if (run % 2) {
            oursTime = timer.milliseconds(ours);
            atenTime = timer.milliseconds(aten);
        } else {
            atenTime = timer.milliseconds(aten);
            oursTime = timer.milliseconds(ours);
        }
        if (run < 0) continue;
        oursTimes.push_back(oursTime);
        atenTimes.push_back(atenTime);
    }
    const float oursMedian = median(oursTimes);
    const float atenMedian = median(atenTimes);
    std::printf("%-13s %dx%d %6d %11.3f %11.3f %8.2fx   ",
        name, filterSize, filterSize, stride, oursMedian, atenMedian, atenMedian / oursMedian);
    if (mismatches) std::printf("%zu of %zu differ\n", mismatches, oursHost.size());
    else std::printf("ok\n");
    std::fflush(stdout);
    return mismatches == 0;
}



template <int FILTER_SIZE, int STRIDE>
bool benchmarkConfig(const int B, const int C, const int H, const int W, const int repetitions) {
    constexpr int PADDING = FILTER_SIZE / 2;
    const int outH = (H + 2 * PADDING - FILTER_SIZE) / STRIDE + 1;
    const int outW = (W + 2 * PADDING - FILTER_SIZE) / STRIDE + 1;
    const at::native::DepthwiseShape shape{B, C, H, W, outH, outW, FILTER_SIZE, STRIDE, PADDING};
    const size_t inSize = static_cast<size_t>(B) * C * H * W;
    const size_t outSize = static_cast<size_t>(B) * C * outH * outW;
    const size_t filtersSize = static_cast<size_t>(C) * FILTER_SIZE * FILTER_SIZE;

    std::mt19937 generator(42);
    Tensor input(inSize), outputGrad(outSize), filters(filtersSize);
    input.fillRandom(generator);
    outputGrad.fillRandom(generator);
    filters.fillRandom(generator);

    const dim3 block(BLOCK_X, BLOCK_Y);
    bool matches = true;
    {
        Tensor ours(outSize), aten(outSize);
        const int outHBlocks = ceilDiv(outH, BLOCK_Y);
        const dim3 grid(ceilDiv(outW, BLOCK_X), B * C * outHBlocks);
        matches &= compare("forward", FILTER_SIZE, STRIDE, repetitions, ours, aten, 0xFF,
            [&] { depthwiseConvForward<BLOCK_X, BLOCK_Y, FILTER_SIZE, STRIDE><<<grid, block>>>(
                ours.data, input.data, filters.data, C, outH, outW, outHBlocks, H, W); },
            [&] { at::native::launchDepthwiseForward(aten.data, input.data, filters.data, shape); });
    }
    {
        Tensor ours(inSize), aten(inSize);
        const int inHBlocks = ceilDiv(H, BLOCK_Y);
        const dim3 grid(ceilDiv(W, BLOCK_X), B * C * inHBlocks);
        matches &= compare("backward", FILTER_SIZE, STRIDE, repetitions, ours, aten, 0xFF,
            [&] { depthwiseConvBackward<BLOCK_X, BLOCK_Y, FILTER_SIZE, STRIDE><<<grid, block>>>(
                ours.data, outputGrad.data, filters.data, C, H, W, inHBlocks, outH, outW); },
            [&] { at::native::launchDepthwiseBackward(aten.data, outputGrad.data, filters.data, shape); });
    }
    {
        // This repository's kernel adds to the existing gradient, so it has to start from zero
        Tensor ours(filtersSize), aten(filtersSize);
        matches &= compare("backwardGrad", FILTER_SIZE, STRIDE, repetitions, ours, aten, 0x00,
            [&] { depthwiseConvBackwardGrad<GRAD_BLOCK, FILTER_SIZE, STRIDE><<<C * FILTER_SIZE * FILTER_SIZE, GRAD_BLOCK>>>(
                ours.data, outputGrad.data, input.data, B, C, outH * outW, outW, H, W); },
            [&] { at::native::launchDepthwiseGradWeight(aten.data, outputGrad.data, input.data, shape); });
    }
    return matches;
}



int main(int argc, char** argv) {
    int B = 16, C = 64, H = 112, W = 112, repetitions = 50;
    if (argc != 1 && argc != 5 && argc != 6) {
        std::fprintf(stderr, "Usage: %s [B C H W [repetitions]]\n", argv[0]);
        return 1;
    }
    if (argc >= 5) {
        B = std::atoi(argv[1]);
        C = std::atoi(argv[2]);
        H = std::atoi(argv[3]);
        W = std::atoi(argv[4]);
    }
    if (argc == 6) repetitions = std::atoi(argv[5]);
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || repetitions <= 0) {
        std::fprintf(stderr, "All arguments have to be positive integers\n");
        return 1;
    }
    if (static_cast<long long>(B) * C * ceilDiv(H, BLOCK_Y) > MAX_GRID_Y) {
        std::fprintf(stderr, "B * C * ceil(H / %d) must not exceed %d, the CUDA limit for the grid y-dimension\n",
            BLOCK_Y, MAX_GRID_Y);
        return 1;
    }

    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    std::printf("%s, input %dx%dx%dx%d, block %dx%d (backwardGrad %d), median of %d runs\n\n",
        properties.name, B, C, H, W, BLOCK_X, BLOCK_Y, GRAD_BLOCK, repetitions);
    std::printf("%-13s %s %s %11s %11s %9s   %s\n",
        "kernel", "filter", "stride", "ours [ms]", "ATen [ms]", "speedup", "results");

    bool matches = true;
    matches &= benchmarkConfig<3, 1>(B, C, H, W, repetitions);
    matches &= benchmarkConfig<3, 2>(B, C, H, W, repetitions);
    matches &= benchmarkConfig<5, 1>(B, C, H, W, repetitions);
    matches &= benchmarkConfig<5, 2>(B, C, H, W, repetitions);
    matches &= benchmarkConfig<7, 1>(B, C, H, W, repetitions);
    matches &= benchmarkConfig<7, 2>(B, C, H, W, repetitions);
    return matches ? 0 : 1;
}
