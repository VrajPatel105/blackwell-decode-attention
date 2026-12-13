#include "kernels.cuh"
#include "utils.cuh"
#include <cuda_fp16.h>
#include <cmath>


namespace{

#define FULL_MASK 0xffffffff
constexpr int NUM_THREADS = 256;
constexpr int ELE_PER_THREAD = 32;
constexpr int THREADS_PER_WARP = 32;
constexpr int d_k = 128;
constexpr int S = 8; // the number we are splitting our one one head with 

    __global__ void decode_02_split(const half* q, const half* K, const half* V, half* o, float* m_ptr, float* l_ptr, float* o_ptr, size_t num_heads, size_t seq_len){

        // This is the first split kernel.
        // Here, the main idea is to get more blocks per SM. 
        // Compared to previous kernel 01, where one head was one block, here we will split one head into S blocks (chunk). 
        // this will result in more blocks being taken by a single SM, hence more work parallely within a block itself.

        const float scale = rsqrtf((float)d_k);

        // define the shared mem
        extern __shared__ float scores[];

        size_t bx = blockIdx.x;
        size_t tx = threadIdx.x;

        // bx is     0 1 2 3 , 4 5 6 7 , 8 9 10 11
        // head is   0 0 0 0 , 1 1 1 1 , 2 2 2  2 
        // chunk is  0 1 2 3 , 0 1 2 3 , 0 1 2  3

        size_t head = bx / S; // the current head 
        size_t chunk = bx % S; // current chunk within that head. 
        size_t rows_per_chunk = ceil_div(seq_len, S);
        
        size_t head_offset = head * seq_len * d_k;
        size_t chunk_offset = chunk * rows_per_chunk * d_k;

        size_t q_offset = head * d_k;
        size_t k_v_offset = head_offset + chunk_offset;

        size_t chunk_start_row = chunk * rows_per_chunk;
        size_t chunk_end_row = chunk_start_row + rows_per_chunk;
        if(chunk_start_row > seq_len) chunk_start_row  = seq_len; // clamp both start and end of the chunk's indexes
        if(chunk_end_row > seq_len) chunk_end_row = seq_len;
        size_t chunk_rows = chunk_end_row - chunk_start_row;

        size_t rows_per_phase = NUM_THREADS / (d_k / ELE_PER_THREAD); // 256 / (128 / 32) = 256 / 4 = 64
        size_t phases = ceil_div(chunk_rows, rows_per_phase);

        // load the q values into registeres since the q val does not change across phases since it's 1d [128];
        size_t col_start = tx * ELE_PER_THREAD % d_k;
        float q_value_register[ELE_PER_THREAD];

        for(int q_ele = 0; q_ele < ELE_PER_THREAD; q_ele++){
            q_value_register[q_ele] = __half2float(q[q_offset + col_start + q_ele]);
        }

        for(int ph = 0; ph < phases; ph++){

            const size_t row = ph * ELE_PER_THREAD * NUM_THREADS + tx * ELE_PER_THREAD;

            size_t k_address = k_v_offset + row;

            float accu = 0.0f;
            for(size_t k = 0; k < ELE_PER_THREAD; k++){
                if(k_address + k < (k_v_offset + d_k * chunk_rows)){
                    accu += q_value_register[k] * __half2float(K[k_address + k]);
                }
            }

            for(int offset = 2; offset > 0; offset--){
                
                accu += __shfl_down_sync(FULL_MASK, accu, offset);
            
            }

            size_t row_start_within_head = ph * rows_per_phase + tx / (d_k / ELE_PER_THREAD);

            if(tx % (d_k / ELE_PER_THREAD) == 0 && row_start_within_head < chunk_rows){
                scores[row_start_within_head] = accu * scale;
            }


        }

        __syncthreads();

        // using the m, l, o notation from online softmax 

        size_t total_iterations = ceil_div(chunk_rows, size_t(NUM_THREADS));
        float m = -INFINITY;
        for(size_t iteration = 0; iteration < total_iterations; iteration++){
            
            if( (iteration * NUM_THREADS + tx) < chunk_rows){
                float new_m = scores[ iteration * NUM_THREADS + tx];
                if(new_m > m){
                    m = new_m;
                }
            }
            
        }

        // now we will write the lane shuffle. now all those 256 threads have the local_max in there. 
        for(int offset = 16; offset > 0; offset /= 2){
            float new_m = __shfl_down_sync(FULL_MASK, m, offset);
            if(new_m > m){
                m = new_m;
            }
        }


        size_t warp_max_smem_index = chunk_rows + tx / THREADS_PER_WARP;

        if((tx % THREADS_PER_WARP) == 0 && warp_max_smem_index < ( chunk_rows + THREADS_PER_WARP)){
            scores[warp_max_smem_index] = m;
        }

        __syncthreads();

        for(size_t idx = 0; idx < (NUM_THREADS / THREADS_PER_WARP); idx++){

            float new_m = scores[chunk_rows + idx];
            if(new_m > m){
                m = new_m;
            }
            
        }

        __syncthreads();


        // part 2 : the numerator = exponent(scores[p] - m)
        // part 3 as well. we can just combine part 2 and 3 together. 
        float running_sum = 0.0f; // denominator
        for(size_t iteration = 0; iteration < total_iterations; iteration++){

            if( (iteration * NUM_THREADS + tx ) < chunk_rows){
                float new_score = expf(scores[iteration * NUM_THREADS + tx] - m);
                scores[iteration * NUM_THREADS + tx ] = new_score;
                running_sum += new_score;
            }

        }

        // now each thread has running_sum but it's still partial. so we again apply the same thread shuffling.
        
        for(int offset = 16; offset > 0; offset /= 2){
            running_sum += __shfl_down_sync(FULL_MASK, running_sum, offset);
        }

        size_t running_sum_smem_index = chunk_rows + tx / THREADS_PER_WARP; // we will override the previous shared mem 

        if((tx % THREADS_PER_WARP) == 0 && running_sum_smem_index < ( chunk_rows + THREADS_PER_WARP)){
            scores[running_sum_smem_index] = running_sum;
        }

        __syncthreads();

        float l = 0.0f;
        for(size_t idx = 0; idx < (NUM_THREADS / THREADS_PER_WARP); idx++){
            l += scores[chunk_rows + idx];
        }

        __syncthreads();

        // final phase : scores * V : [100] [100,128] -> [128]
        size_t col = tx % d_k;
        size_t row_group = tx / d_k;
        float acc = 0.0f;

        int total_ph = ceil_div(chunk_rows, size_t(2));
        for(size_t ph = 0; ph < total_ph; ph++){

            size_t p = row_group + 2 * ph;

            if(p < chunk_rows){
                float w = scores[p];
                float v = __half2float(V[k_v_offset + p * d_k + col]);
                acc += w * v;
            }

        }


        if (row_group == 1) {
            scores[chunk_rows + (NUM_THREADS / THREADS_PER_WARP) + tx - (NUM_THREADS / 2)] = acc;
        }

        __syncthreads();

        if (row_group == 0) {
            float final_sum = acc + scores[chunk_rows + (NUM_THREADS / THREADS_PER_WARP) + tx];
            o_ptr[bx * d_k + tx] = final_sum;
        }

        // write the k and v pointers as well

        if (tx == 0) {
            m_ptr[bx] = m;
            l_ptr[bx] = l;
        }

    }

    __global__ void decode_02_merge(const float* m_ptr, const float* l_ptr, const float* o_ptr, half* out, size_t num_heads, size_t seq_len){
        
        size_t bx = blockIdx.x;
        size_t tx = threadIdx.x;

        // we will have these main steps: 
        // get m from m_i (the mptr)
        // find the interium f_i. f_i = exp(m_i - m)
        // then rescale the l. l = f_i x l_i
        // find o = f_i x o_i
        // out = o / l

        // first step is to get find the m. 
        float m = -INFINITY;
        for(size_t i = 0; i < S; i++){
            float m_i = m_ptr[bx * S + i];
            if(m < m_i){
                m = m_i;
            }
        }

        // now we get the f_i which is the rescale factor. f_i = exp(m_i - m)
        float f_i = 0;
        float l = 0;
        float o_intermediate = 0; // naming differently to avoid conflict with the o in func signature
        for(size_t i = 0; i < S; i++){
            float m_i = m_ptr[bx * S + i];
            float l_i = l_ptr[bx * S + i];
            float o_i = o_ptr[(bx * S + i) * d_k + tx]; // here col is tx itself 
            
            f_i = expf((m_i - m));
            l += f_i * l_i;

            o_intermediate += f_i * o_i;
        }

        // final divide o = o_intermediate / l 
        out[bx * d_k + tx] = __float2half(o_intermediate / l);

    }

} // namespace

void decode_02_split_kv_fp16(const half* q, const half* K, const half* V, half* o, int num_heads, int seq_len, cudaStream_t stream){

    size_t total_blocks = num_heads * S;

    dim3 split_grid(total_blocks);
    dim3 split_block(NUM_THREADS);

    dim3 merge_grid(num_heads);
    dim3 merge_block(d_k);

    size_t scores_smem_bytes = sizeof(float) * ceil_div(seq_len, S);
    size_t max_per_warp_bytes = sizeof(float) * (NUM_THREADS / THREADS_PER_WARP);
    size_t c_loop_bytes = sizeof(float) * d_k;
    size_t shmem_bytes = scores_smem_bytes + max_per_warp_bytes + c_loop_bytes;

    // new buffer for merge step. We will have 3 seperate vectors for m, l and o. the m and l are scalars (one per chunk(block)) while the o is a vector [d_k] per chunk(block)
    // these are buffers for the online softmax
    static float *d_m = nullptr;
    static float *d_l = nullptr;
    static float *d_o = nullptr;


    if(d_m == nullptr || d_l == nullptr || d_o == nullptr){
        CUDA_CHECK(cudaMalloc((void**)&d_m, total_blocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&d_l, total_blocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&d_o, total_blocks * d_k * sizeof(float)));
    }

    decode_02_split<<<split_grid, split_block, shmem_bytes, stream>>>(q, K, V, o, d_m, d_l, d_o, num_heads, seq_len);
    decode_02_merge<<<merge_grid, merge_block, 0, stream>>>(d_m, d_l, d_o, o, num_heads, seq_len);
    CUDA_CHECK(cudaGetLastError());

}
// output 
// venv) vraj@Vraj:/mnt/c/dev/projects/blackwell-decode-attention$ ./build/decode 2
// len_1: PASS  max_err=0  nan=0  [02_split_kv_fp16]
// len_100: PASS  max_err=0.00022763  nan=0  [02_split_kv_fp16]
// len_1024: PASS  max_err=9.09865e-05  nan=0  [02_split_kv_fp16]
// len_4097: PASS  max_err=2.99141e-05  nan=0  [02_split_kv_fp16]
// len_8192: PASS  max_err=2.20686e-05  nan=0  [02_split_kv_fp16]


// example for different S that i tried manually. I will use 8192 as the reference size
// overall, S = 4 works very well compared to any other config.

// S = 1
// 1   01_single_block_fp16  8192  32  128  1    2.206862e-05  0      0.464576  134234112  288.94    779.09       37.09
// 2   02_split_kv_fp16      8192  32  128  1    2.206862e-05  0      0.468288  134234112  286.65    779.09       36.79

// S = 2
// 1   01_single_block_fp16  8192  32  128  1    2.206862e-05  0      0.462560  134234112  290.20    778.66       37.27
// 2   02_split_kv_fp16      8192  32  128  1    2.206862e-05  0      0.346048  134234112  387.91    778.66       49.82

// S = 4
// 1   01_single_block_fp16  8192  32  128  1    2.206862e-05  0      0.466624  134234112  287.67    640.63       44.90
// 2   02_split_kv_fp16      8192  32  128  1    2.206862e-05  0      0.269984  134234112  497.19    640.63       77.61

// S = 8
// 1   01_single_block_fp16  8192  32  128  1    2.206862e-05  0      0.466432  134234112  287.79    779.05       36.94
// 2   02_split_kv_fp16      8192  32  128  1    2.206862e-05  0      0.267968  134234112  500.93    779.05       64.30

// S = 16
// 1   01_single_block_fp16  8192  32  128  1    2.206862e-05  0      0.464640  134234112  288.90    779.87       37.04
// 2   02_split_kv_fp16      8192  32  128  1    2.206862e-05  0      0.269712  134234112  497.69    779.87       63.82

// cmd used for this 
// (venv) vraj@Vraj:/mnt/c/dev/projects/blackwell-decode-attention$ cmake --build build && ./build/decode
// SKIP_NCU=1 SKIP_NSYS=1 ./scripts/run_bench.sh s8 "RTX 5080 Laptop"
// you can just replace that s8 with your own tag <> :) heheh!