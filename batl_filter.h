#pragma once
#include <cstddef>
#include <cstdint>

float fvec_L2sqr_ref(const float* __restrict x, const float* __restrict y, size_t d);
void filter_and_rank(int64_t* top_buckets, int bucket_num, const float* xb, int64_t ntotal, int d, const float* x, int64_t n, int R, int64_t** rcounts, int64_t** rclass_order, int topm, int64_t k, float* distances, int64_t* labels, int rank_batch_size, int mf) ;
