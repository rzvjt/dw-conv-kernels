#pragma once



__forceinline__ __device__ 
float warpReduceSum(float threadValue) {
    for (uint offset = 16; offset > 0; offset /= 2) {
        threadValue += __shfl_down_sync(0xFFFFFFFF, threadValue, offset);
    }
    return threadValue; 
}



// Accumulates the batch accumulated gradient tensor dLoss/dK
// The grid for this kernel is launched with a 1D configuration:
//  x-dimension: CSize * H_fil * W_fil blocks
template <
    int BLOCK_SIZE,
    int FILTER_SIZE,
    int STRIDE
> __global__
void depthwiseConvBackwardGrad(
        float* __restrict__ filterGrads,
        const float* __restrict__ outputGradTensor,
        const float* __restrict__ inputTensor,
        const int BSize,
        const int CSize,
        const int outHWSize,
        const int outWSize,
        const int inHSize,
        const int inWSize) {
    static_assert(FILTER_SIZE % 2);
    constexpr int WARP_SIZE = 32;
    static_assert(BLOCK_SIZE % WARP_SIZE == 0);
    // Calculate template inferred constants
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    // Calculate filter size and filter padding
    constexpr int FILTER_FULL_SIZE = FILTER_SIZE * FILTER_SIZE;
    constexpr int FILTER_PADD_SIZE = FILTER_SIZE / 2;
    // Define for sharing results between warps
    __shared__ float shResults[WARPS_PER_BLOCK];
    // Deconstruct the thread within block index to warp and thread withing warp indexes
    const int warpInBlockIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int tInWarpIdx = static_cast<int>(threadIdx.x) % WARP_SIZE;
    // Deconstruct the block index to C, H_fil, W_fil indexes
    const int CIdx = static_cast<int>(blockIdx.x) / FILTER_FULL_SIZE;
    const int filterHWIdx = static_cast<int>(blockIdx.x) % FILTER_FULL_SIZE;
    const int filterOffsetHIdx = filterHWIdx / FILTER_SIZE - FILTER_PADD_SIZE;
    const int filterOffsetWIdx = filterHWIdx % FILTER_SIZE - FILTER_PADD_SIZE;
    // Calculate the first H_out, W_out indexes and their steps for the given thread
    const int outHStartIdx = tInWarpIdx / outWSize;
    const int outWStartIdx = tInWarpIdx % outWSize;
    const int outHStep = WARP_SIZE / outWSize;
    const int outWStep = WARP_SIZE % outWSize;
    // Sum the contribution values for the given thread
    float threadValue = 0.0f;
    for (int BIdx = warpInBlockIdx; BIdx < BSize; BIdx += WARPS_PER_BLOCK) {
        // Calculate B * C index part for input and output tensors
        const int BCIdx = BIdx * CSize + CIdx;
        const int outBCIdxPart = BCIdx * outHWSize;
        const int inBCIdxPart = BCIdx * inHSize * inWSize;
        // Iterate the contributions in the current batch, stepping the next H_out, W_out
        // indexes along with the flat index to avoid a division for every contribution
        int outHNextIdx = outHStartIdx;
        int outWNextIdx = outWStartIdx;
        for (int outHWIdx = tInWarpIdx; outHWIdx < outHWSize; outHWIdx += WARP_SIZE) {
            // Take the current output indexes and advance them, carrying W_out overflow to H_out
            const int outHIdx = outHNextIdx;
            const int outWIdx = outWNextIdx;
            outHNextIdx += outHStep;
            outWNextIdx += outWStep;
            if (outWNextIdx >= outWSize) {
                outWNextIdx -= outWSize;
                ++outHNextIdx;
            }
            // Calculate contribution input tensor indexes
            const int inHIdx = outHIdx * STRIDE + filterOffsetHIdx;
            const int inWIdx = outWIdx * STRIDE + filterOffsetWIdx;
            // Check if padding or not was used during forward conv for this contribution
            if (inHIdx < 0 || inHIdx >= inHSize || inWIdx < 0 || inWIdx >= inWSize) continue;
            // Calculate contribution global input and output tensor indexes
            const int outIdx = outBCIdxPart + outHWIdx;
            const int inIdx = inBCIdxPart + inHIdx * inWSize + inWIdx;
            // Add the contribution value to the thread's sum
            const float outValue = outputGradTensor[outIdx];
            const float inValue = inputTensor[inIdx];
            threadValue += outValue * inValue;
        }
    }
    // Warp reduce within the whole block into shared memory
    threadValue = warpReduceSum(threadValue);
    if (tInWarpIdx == 0) {
        shResults[warpInBlockIdx] = threadValue;
    }
    __syncthreads();
    // Exit all warps except first
    if (warpInBlockIdx != 0) return;
    // Warp reduce the only first warp to get the final sum value
    threadValue = tInWarpIdx < WARPS_PER_BLOCK ? shResults[tInWarpIdx] : 0;
    threadValue = warpReduceSum(threadValue);
    // Accumulate the final value for the whole block
    if (threadIdx.x != 0) return;
    filterGrads[blockIdx.x] += threadValue;
}
