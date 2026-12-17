#pragma once



// Performs a tiled depthwise convolution forward pass
// The grid for this kernel is launched with a 2D configuration:
//  x-dimension: ceil(outWSize / BLOCK_X_SIZE) blocks
//  y-dimension: BSize * CSize * outHBlocks, where outHBlocks = ceil(outHSize / BLOCK_Y_SIZE)
template <
    int BLOCK_X_SIZE,
    int BLOCK_Y_SIZE,
    int FILTER_SIZE,
    int STRIDE
> __global__
void depthwiseConvForward(
        float* __restrict__ outputTensor,
        const float* __restrict__ inputTensor,
        const float* __restrict__ filtersTensor,
        const int CSize,
        const int outHSize,
        const int outWSize,
        const int outHBlocks,
        const int inHSize,
        const int inWSize) {
    static_assert(FILTER_SIZE % 2);
    // Calculate template inferred constants
    constexpr int THREADS_IN_BLOCK = BLOCK_Y_SIZE * BLOCK_X_SIZE;
    // Calculate filter size and filter padding
    constexpr int FILTER_FULL_SIZE = FILTER_SIZE * FILTER_SIZE;
    constexpr int FILTER_PADD_SIZE = FILTER_SIZE / 2;
    // Calculate the maximal tile sizes needed
    constexpr int TILE_SIZE_FIX = 2 * FILTER_PADD_SIZE - (STRIDE - 1);
    constexpr int TILE_Y_SIZE = BLOCK_Y_SIZE * STRIDE + TILE_SIZE_FIX;
    constexpr int TILE_X_SIZE = BLOCK_X_SIZE * STRIDE + TILE_SIZE_FIX;
    constexpr int TILE_FULL_SIZE = TILE_Y_SIZE * TILE_X_SIZE;
    // Define shared memory for filter an tile
    __shared__ float shFilter[FILTER_FULL_SIZE];
    __shared__ float shTile[TILE_FULL_SIZE];
    // Calculate W and flat B * C * H out index
    const int outWIdx = static_cast<int>(blockIdx.x) * BLOCK_X_SIZE + static_cast<int>(threadIdx.x);
    const int outBCHIdx = static_cast<int>(blockIdx.y) * BLOCK_Y_SIZE + static_cast<int>(threadIdx.y);
    // Calculate flat within block index
    const int tInBlockIdx = static_cast<int>(threadIdx.y) * BLOCK_X_SIZE + static_cast<int>(threadIdx.x);
    // Calculate helper divisor constants
    const int outHBlockSize = outHBlocks * BLOCK_Y_SIZE;
    const int outCHBlockSize = CSize * outHBlockSize;
    // Deconstruct the flat index into B, C and H out indexes
    const int BIdx = outBCHIdx / outCHBlockSize;
    const int outLeftoverIdx = outBCHIdx % outCHBlockSize;
    const int CIdx = outLeftoverIdx / outHBlockSize;
    const int outHIdx = outLeftoverIdx % outHBlockSize;
    // Load convolution filter to the shared memory
    for (int loadIdx = tInBlockIdx; loadIdx < FILTER_FULL_SIZE; loadIdx += THREADS_IN_BLOCK) {
        shFilter[loadIdx] = filtersTensor[CIdx * FILTER_FULL_SIZE + loadIdx];
    }
    // Calculate in padding offset W and H start indexes for the block
    const int inWStartOffsetIdx = static_cast<int>(blockIdx.x) * BLOCK_X_SIZE * STRIDE - FILTER_PADD_SIZE;
    const int inHStartOffsetIdx = static_cast<int>(blockIdx.y) % outHBlocks * BLOCK_Y_SIZE * STRIDE - FILTER_PADD_SIZE;
    // Calculate in B * C flat index part for input indexes
    const int BCIdx = BIdx * CSize + CIdx;
    const int inBCIdxPart = BCIdx * inHSize * inWSize;
    // Load the padded tiles into shared memory
    for (int loadIdx = tInBlockIdx; loadIdx < TILE_FULL_SIZE; loadIdx += THREADS_IN_BLOCK) {
        // Calculate in H and Y load indexes
        const int inLoadHIdx = inHStartOffsetIdx + loadIdx / TILE_X_SIZE;
        const int inLoadWIdx = inWStartOffsetIdx + loadIdx % TILE_X_SIZE;
        // Use zero padding if out of bounds
        if (inLoadHIdx < 0 || inLoadHIdx >= inHSize
                || inLoadWIdx < 0 || inLoadWIdx >= inWSize) {
            shTile[loadIdx] = 0.0f;
            continue;
        }
        // Calculate flat input index and load convoluted region cell to shared memory
        const int inLoadIdx = inBCIdxPart + inLoadHIdx * inWSize + inLoadWIdx;
        shTile[loadIdx] = inputTensor[inLoadIdx];
    }
    __syncthreads();
    // Check bounds for the calculated indexes after loading data
    if (outHIdx >= outHSize || outWIdx >= outWSize) return;
    // Calculate top left Y and X convolution indexes within the block
    const int tileYIdx = static_cast<int>(threadIdx.y) * STRIDE;
    const int tileXIdx = static_cast<int>(threadIdx.x) * STRIDE;
    // Compute convolution on the filter and region
    float convolutionSum = 0.0f;
    for (int filterYIdx = 0; filterYIdx < FILTER_SIZE; ++filterYIdx) {
        for (int filterXIdx = 0; filterXIdx < FILTER_SIZE; ++filterXIdx) {
            // Load the corresponding filter value
            const float filterValue = shFilter[filterYIdx * FILTER_SIZE + filterXIdx];
            // Calculate index of the corresponding cell
            const int convIdxYPart = (tileYIdx + filterYIdx) * TILE_X_SIZE;
            const int convIdxXPart = tileXIdx + filterXIdx;
            // Multiply the filter value with the corresponding region cell
            convolutionSum += shTile[convIdxYPart + convIdxXPart] * filterValue;
        }
    }
    // Calculate flat output index and save result
    const int outBCIdxPart = BCIdx * outHSize * outWSize;
    const int tIdx = outBCIdxPart + outHIdx * outWSize + outWIdx;
    outputTensor[tIdx] = convolutionSum;
}
