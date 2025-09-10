
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
// Forward declaration of the reduction helper function
__device__ float warpReduceSum(float sum, unsigned int threadNum);

// Main GEMV kernel
template <typename T>
__global__ void gemv_kernel(T* mat, half* vec, half* res, unsigned int n,
                            half scale, half zero_point) {
    // --- 1. Initialization and Thread Indexing ---
    float sum = 0.0f;
    
    // Get the unique ID for this thread within the thread block
    unsigned int thread_in_block = threadIdx.x; 
    
    // Calculate the row of the matrix this group of threads is working on
    unsigned int row_idx = blockIdx.y * blockDim.y + threadIdx.y;

    
    // Cast pointers to float4 to load 16 bytes (8 half values) at once
    float4* vec4 = reinterpret_cast<float4*>(vec);
    
    // The matrix pointer type depends on the template type T
    // For fp16, T* is half*, so mat_ptr is float4*
    // For int8, T* is int8_t*, so mat_ptr is half4*
    // etc.
    auto* mat_ptr = reinterpret_cast<decltype(mat)>(mat);
    
    /
    int num_iters = (n / blockDim.x) / 8;


    #pragma unroll
    for (int i = 0; i < num_iters; ++i) {
        // Calculate the index for the chunk of data to load
        unsigned int chunk_idx = thread_in_block + i * blockDim.x;

        // Load 8 `half` values from the vector (16 bytes)
        float4 vec_chunk = vec4[chunk_idx];

        // Load 8 values from the matrix row. The type depends on T.
        auto mat_chunk = mat_ptr[row_idx * (n / 8) + chunk_idx];
        
        // Unpack the loaded chunks into pairs of values (half2)
        const half2* vec_h = reinterpret_cast<const half2*>(&vec_chunk);
        const auto* mat_h = reinterpret_cast<const T*>(&mat_chunk);

        // Perform the dot product on the 8 pairs of values
        // For fp16: sum += vec * mat
        // For int8/int4: sum += vec * (mat - zero_point)
        for (int j = 0; j < 4; ++j) { // Process 4 half2 pairs
            if constexpr (std::is_same_v<T, half>) {
                sum += __half2float(vec_h[j].x) * __half2float(mat_h[j].x);
                sum += __half2float(vec_h[j].y) * __half2float(mat_h[j].y);
            } else { // For int8_t, uint4_2, etc.
                sum += __half2float(vec_h[j].x) * (static_cast<float>(mat_h[j].x) - __half2float(zero_point));
                sum += __half2float(vec_h[j].y) * (static_cast<float>(mat_h[j].y) - __half2float(zero_point));
            }
        }
    }

    // For quantized types, apply the scale factor after summing
    if constexpr (!std::is_same_v<T, half>) {
        sum *= __half2float(scale);
    }
    

    // Sum the partial results from all threads working on the same row
    sum = warpReduceSum(sum, blockDim.x);


    // This part handles cases where more than one warp (32 threads) works on a row
    if (blockDim.x > 32) {
        // Use shared memory to sum results between warps
        static __shared__ float warp_sums[32]; // Max 32 warps per block
        int warp_id = thread_in_block / 32;
        int lane_id = thread_in_block % 32;

        // The first thread in each warp writes its warp's sum to shared memory
        if (lane_id == 0) {
            warp_sums[warp_id] = sum;
        }
        __syncthreads(); // Wait for all warps to finish writing

        // The first warp now reads the sums from shared memory
        float final_sum = (thread_in_block < blockDim.x / 32) ? warp_sums[lane_id] : 0.0f;
        
        // The first warp performs a final reduction on the warp sums
        if (warp_id == 0) {
            final_sum = warpReduceSum(final_sum, blockDim.x / 32);
        }
        
        // The very first thread (thread 0) writes the final result
        if (thread_in_block == 0) {
            res[row_idx] = __float2half(final_sum);
        }
    } else { /
        
        if (thread_in_block == 0) {
            res[row_idx] = __float2half(sum);
        }
    }
}