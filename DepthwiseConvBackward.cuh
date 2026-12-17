#pragma once



template <typename Integer>
__forceinline__ __host__ __device__
constexpr Integer ceilDiv(const Integer value, const Integer divisor) {
    // Integer division truncates toward zero, which is already the ceiling for non-positive values
    return value > 0 ? (value + divisor - 1) / divisor : value / divisor;
}



// Computes the gradient tensor dLoss/dI from dLoss/dO and filters
// The grid for this kernel is launched with a 2D configuration:
//  grid x-dimension: ceil(inWSize / BLOCK_X_SIZE) blocks
//  grid y-dimension: BSize * CSize * inHBlocks, where inHBlocks = ceil(inHSize / BLOCK_Y_SIZE)
template <
    int BLOCK_X_SIZE,
    int BLOCK_Y_SIZE,
    int FILTER_SIZE,
    int STRIDE
> __global__
void depthwiseConvBackward(
        float* __restrict__ inputGradTensor,
        const float* __restrict__ outputGradTensor,
        const float* __restrict__ filtersTensor,
        const int CSize,
        const int inHSize,
        const int inWSize,
        const int inHBlocks,
        const int outHSize,
        const int outWSize) {
    static_assert(FILTER_SIZE % 2);
    // Calculate template inferred constants
    constexpr int THREADS_IN_BLOCK = BLOCK_Y_SIZE * BLOCK_X_SIZE;
    // Calculate filter size and filter padding
    constexpr int FILTER_FULL_SIZE = FILTER_SIZE * FILTER_SIZE;
    constexpr int FILTER_PADD_SIZE = FILTER_SIZE / 2;
    // Calculate the maximal tile sizes needed
    constexpr int EXPANDED_TILE_Y_SIZE = BLOCK_Y_SIZE + FILTER_SIZE - 1;
    constexpr int TILE_Y_SIZE = ceilDiv(EXPANDED_TILE_Y_SIZE, STRIDE);
    constexpr int EXPANDED_TILE_X_SIZE = BLOCK_X_SIZE + FILTER_SIZE - 1;
    constexpr int TILE_X_SIZE = ceilDiv(EXPANDED_TILE_X_SIZE, STRIDE);
    constexpr int TILE_FULL_SIZE = TILE_Y_SIZE * TILE_X_SIZE;
    // Define shared memory for filter an tile
    __shared__ float shFilter[FILTER_FULL_SIZE];
    __shared__ float shTile[TILE_FULL_SIZE];
    // Calculate W and flat B * C * H in index
    const int inWIdx = static_cast<int>(blockIdx.x) * BLOCK_X_SIZE + static_cast<int>(threadIdx.x);
    const int inBCHIdx = static_cast<int>(blockIdx.y) * BLOCK_Y_SIZE + static_cast<int>(threadIdx.y);
    // Calculate flat within block index
    const int tInBlockIdx = static_cast<int>(threadIdx.y) * BLOCK_X_SIZE + static_cast<int>(threadIdx.x);
    // Calculate helper divisor constants
    const int inHBlockSize = inHBlocks * BLOCK_Y_SIZE;
    const int inCHBlockSize = CSize * inHBlockSize;
    // Deconstruct the flat index into B, C and H in indexes
    const int BIdx = inBCHIdx / inCHBlockSize;
    const int inLeftoverIdx = inBCHIdx % inCHBlockSize;
    const int CIdx = inLeftoverIdx / inHBlockSize;
    const int inHIdx = inLeftoverIdx % inHBlockSize;
    // Load convolution filter to the shared memory
    for (int loadIdx = tInBlockIdx; loadIdx < FILTER_FULL_SIZE; loadIdx += THREADS_IN_BLOCK) {
        shFilter[loadIdx] = filtersTensor[CIdx * FILTER_FULL_SIZE + loadIdx];
    }
    // Calculate out padding offset W and H first needed value indexes for the block
    const int outWFirstNeededIdx = ceilDiv(static_cast<int>(blockIdx.x) * BLOCK_X_SIZE - FILTER_PADD_SIZE, STRIDE);
    const int outHFirstNeededIdx = ceilDiv(static_cast<int>(blockIdx.y) % inHBlocks * BLOCK_Y_SIZE - FILTER_PADD_SIZE, STRIDE);
    // Calculate out B * C flat index part for output indexes
    const int BCIdx = BIdx * CSize + CIdx;
    const int outBCIdxPart = BCIdx * outHSize * outWSize;
    // Load the padded tiles into shared memory
    for (int loadIdx = tInBlockIdx; loadIdx < TILE_FULL_SIZE; loadIdx += THREADS_IN_BLOCK) {
        // Calculate out H and Y load indexes
        const int outLoadHIdx = outHFirstNeededIdx + loadIdx / TILE_X_SIZE;
        const int outLoadWIdx = outWFirstNeededIdx + loadIdx % TILE_X_SIZE;
        // Use zero padding if out of bounds
        if (outLoadHIdx < 0 || outLoadHIdx >= outHSize
                || outLoadWIdx < 0 || outLoadWIdx >= outWSize) {
            shTile[loadIdx] = 0.0f;
            continue;
        }
        // Calculate flat output index and load convoluted region cell to shared memory
        const int outLoadIdx = outBCIdxPart + outLoadHIdx * outWSize + outLoadWIdx;
        shTile[loadIdx] = outputGradTensor[outLoadIdx];
    }
    __syncthreads();
    // Check bounds for the calculated indexes after loading data
    if (inHIdx >= inHSize || inWIdx >= inWSize) return;
    // Calculate top left convolution indexes for the expanded output
    const int expandedHIdx = inHIdx - FILTER_PADD_SIZE;
    const int expandedWIdx = inWIdx - FILTER_PADD_SIZE;
    // Compute inverted convolution on the filter and expanded output region
    float convolutionSum = 0.0f;
    for (int filterYIdx = 0; filterYIdx < FILTER_SIZE; ++filterYIdx) {
        for (int filterXIdx = 0; filterXIdx < FILTER_SIZE; ++filterXIdx) {
            // Calculate the current expanded output index offset by the filter
            const int expCurrHIdx = expandedHIdx + filterYIdx;
            const int expCurrWIdx = expandedWIdx + filterXIdx;
            // Check whether the expanded region is occupied with value or not
            if (expCurrHIdx % STRIDE || expCurrWIdx % STRIDE) continue;
            // Calculate where in the shared memory tile is the needed value
            const int tileYIdx = expCurrHIdx / STRIDE - outHFirstNeededIdx;
            const int tileXIdx = expCurrWIdx / STRIDE - outWFirstNeededIdx;
            const float regionValue = shTile[tileYIdx * TILE_X_SIZE + tileXIdx];
            // Load the corresponding inverted filter value
            const int invrtFilterYIdx = (FILTER_SIZE - filterYIdx - 1);
            const int invrtFilterXIdx = (FILTER_SIZE - filterXIdx - 1);
            const float filterValue = shFilter[invrtFilterYIdx * FILTER_SIZE + invrtFilterXIdx];
            // Multiply the filter value with the corresponding region cell
            convolutionSum += regionValue * filterValue;
        }
    }
    // Calculate flat input index and save result
    const int inBCIdxPart = BCIdx * inHSize * inWSize;
    const int tIdx = inBCIdxPart + inHIdx * inWSize + inWIdx;
    inputGradTensor[tIdx] = convolutionSum;
}
