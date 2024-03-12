#include "batl_filter.h"
#include <cassert>
#include <cstdio>


void filter_and_rank(int64_t* top_buckets, int64_t n_R_topm, float* xb, int64_t ntotal, int64_t d, float* x, int64_t n, int64_t d2, int64_t* rcounts_proxy, int64_t R1, int64_t bucket_num, int64_t* rclass_order_proxy, int64_t R2, int64_t ntotal2, int64_t topm, int64_t k, float* distances, int64_t n_dis, int64_t d_dis, int64_t* labels, int64_t n_l, int64_t d_l, int64_t rank_batch_size, int64_t mf) {
    assert(ntotal == ntotal2);
    assert(d == d2 && d == d_dis && d == d_l);
    assert(R1 == R2);
    assert(n_R_topm == n*R1*topm);
    int64_t** rcounts = new int64_t*[R1];
    int64_t** rclass_order = new int64_t*[R1];
    for(int64_t i=0;i<R1;++i){
        rcounts[i] = rcounts_proxy + i*bucket_num;
        rclass_order[i] = rclass_order_proxy + i*ntotal;
    }
    filter_and_rank(top_buckets, bucket_num, xb, ntotal, d, x, n, R1, rcounts, rclass_order, topm, k, distances, labels, rank_batch_size, mf);
}
