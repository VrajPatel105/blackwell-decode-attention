// headers for io  (this contains the struct signature and  the func signature)
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <string>
#include <vector>
using namespace std;

struct Fixture{     
                    int H, D, L;
                    vector<half> q, K, V;
                    vector<float> expected;
                };

Fixture load_fixture(const string& folder);

// INT8 paged layout, written by oracle/make_fixtures_int8.py
struct PagedFixture{
                    int H, D, L;
                    int block_size, num_total_blocks;
                    vector<half> q;
                    vector<int8_t> K_pool, V_pool;      // [num_total_blocks, H, block_size, D]
                    vector<float> k_scale, v_scale;     // [num_total_blocks, H]
                    vector<int> block_table;            // [ceil(L / block_size)]
                    vector<float> expected;             // [H, D]
                };

PagedFixture load_paged_fixture(const string& folder);