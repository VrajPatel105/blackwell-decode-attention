#include "kernels.cuh"
#include "utils.cuh"
#include <cuda_fp16.h>
#include <cmath>

// in this file,  we will have int8 paged tensors. make_fixtures_int8.py is the file that generates those fixtures

namespace{

#define FULL_MASK 0xffffffff
constexpr int NUM_THREADS = 256;
constexpr int ELE_PER_THREAD = 32;
constexpr int THREADS_PER_WARP = 32;
constexpr int d_k = 128;
constexpr int S = 32;
constexpr int BLOCK_SIZE = 64; // one block size for paged. basically length of how long on block is in the mem. 

    __global__ void decode_03_int8_paged(const half* q, const int8_t* K_pool, const int8_t* V_pool, 
                                    float* m_ptr, float* l_ptr, float* o_ptr, size_t num_heads, 
                                    size_t seq_len, const int* block_table, 
                                    const float* k_scale, const float* v_scale
        ){

        // block_table : [x] 1d = [1,3,7]
        // q : [head][d_k] fp16
        // expected : [head][d_k] fp32
        // k_pool v_pool : [10][32][64][128] k_pool[block][head][slot][d] int8
        // k_scale v_scale : [10][32] [blocks][head] fp32

        const float scale = rsqrtf((float)d_k);

        // define the shared mem
        extern __shared__ float scores[];

        size_t bx = blockIdx.x;
        size_t tx = threadIdx.x;

        size_t head = bx / S; // the current head 
        size_t chunk = bx % S; // current chunk within that head. 
        size_t rows_per_chunk = ceil_div(seq_len, S);

        size_t q_offset = head * d_k;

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


            size_t row_start_within_chunk = ph * rows_per_phase + tx / (d_k / ELE_PER_THREAD); // this already gives us the current row
            size_t slice_within_row = tx % (d_k / ELE_PER_THREAD); // this gives us the slice number. 

            // now which block holds that selected row 
            size_t row_in_sequence = chunk_start_row + row_start_within_chunk;
            size_t logical_block = row_in_sequence / BLOCK_SIZE; // the block within the block table this should lie in
            size_t slot_within_block = row_in_sequence % BLOCK_SIZE;
            
            float accu = 0.0f;
            if(row_in_sequence < chunk_end_row){
                // now that we have the exact block id that we want(logical_block) , we read that from the block_table
                size_t physical_block = block_table[logical_block];

                // now writing the final index that goes from block -> head -> slot -> slice 
                size_t which_block = physical_block * num_heads * BLOCK_SIZE * d_k;
                size_t which_head = head * BLOCK_SIZE * d_k;
                size_t which_slot = slot_within_block * d_k;
                size_t which_slice = slice_within_row * ELE_PER_THREAD;
                size_t k_pool_index = which_block + which_head + which_slot + which_slice;
                
                for(size_t k = 0; k < ELE_PER_THREAD; k++){
                    accu += q_value_register[k] * K_pool[k_pool_index + k];
                }
                
                // now multiply the block's scale
                size_t k_scale_index = physical_block * num_heads + head;
                accu *= k_scale[k_scale_index];

            }

            for(int offset = 2; offset > 0; offset--){
                
                accu += __shfl_down_sync(FULL_MASK, accu, offset);
            
            }


            if(tx % (d_k / ELE_PER_THREAD) == 0 && row_start_within_chunk < chunk_rows){
                scores[row_start_within_chunk] = accu * scale;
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

                size_t row_in_sequence = chunk_start_row + p;
                size_t logical_block = row_in_sequence / BLOCK_SIZE;
                size_t slot_within_block = row_in_sequence % BLOCK_SIZE;
                size_t physical_block = block_table[logical_block];
                size_t which_block = physical_block * num_heads * BLOCK_SIZE * d_k;
                size_t which_head = head * BLOCK_SIZE * d_k;
                size_t which_slot = slot_within_block * d_k;
                size_t v_pool_index = which_block + which_head + which_slot + col;
                size_t v_scale_index = physical_block * num_heads + head;


                float w = scores[p];
                float v = V_pool[v_pool_index];
                v = v * v_scale[v_scale_index];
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

    __global__ void decode_03_merge(const float* m_ptr, const float* l_ptr, const float* o_ptr, half* out, size_t num_heads){
        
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

void decode_03_int8_paged_split_kv(const half* q, const int8_t* K_pool, const int8_t* V_pool, half* o,
                                   int num_heads, int seq_len, int* block_table,
                                   float* k_scale, float* v_scale, cudaStream_t stream){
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

    decode_03_int8_paged<<<split_grid, split_block, shmem_bytes, stream>>>(q, K_pool, V_pool, d_m, d_l, d_o, num_heads, seq_len, block_table, k_scale, v_scale);
    decode_03_merge<<<merge_grid, merge_block, 0, stream>>>(d_m, d_l, d_o, o, num_heads);
    CUDA_CHECK(cudaGetLastError());

}

// output 

// (venv) vraj@Vraj:/mnt/c/dev/projects/blackwell-decode-attention$ ./build/decode 3
// len_1: PASS  max_err=0.000968933  nan=0  [03_int8_paged]
// len_100: PASS  max_err=0.000331998  nan=0  [03_int8_paged]
// len_1024: PASS  max_err=6.00517e-05  nan=0  [03_int8_paged]
// len_4097: PASS  max_err=3.01301e-05  nan=0  [03_int8_paged]
// len_8192: PASS  max_err=3.01376e-05  nan=0  [03_int8_paged]