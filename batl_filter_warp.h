#pragma once
#include <cstddef>
#include <cstdint>
void filter_and_rank(int64_t* top_buckets, int64_t n_R_topm, float* xb, int64_t ntotal, int64_t d, float* x, int64_t n, int64_t d2, int64_t* rcounts_proxy, int64_t R1, int64_t bucket_num, int64_t* rclass_order_proxy, int64_t R2, int64_t ntotal2, int64_t topm, int64_t k, float* distances, int64_t n_dis, int64_t d_dis, int64_t* labels, int64_t n_l, int64_t d_l, int64_t rank_batch_size, int64_t mf);