#include "batl_filter.h"
#include "batl_utils.h"
#include <cstring>
#include <random>
#include <algorithm>
#include <sys/time.h>
#include <vector>
#include <cmath>
#include <cassert>
#include <iostream>

#if defined(__GNUC__)
_Pragma("GCC push_options") \
_Pragma("GCC optimize (\"unroll-loops\")")
#endif
float fvec_L2sqr_ref(const float* __restrict x, const float* __restrict y, size_t d)
{
    size_t i;
    float res_ = 0;
    for (i = 0; i < d; i++) {
        const float tmp = x[i] - y[i];
        res_ += tmp * tmp;
    }
    return res_;
}

#if defined(__GNUC__)
_Pragma("GCC pop_options")
#endif

void filter_and_rank(int64_t* top_buckets, int bucket_num, const float* xb, int64_t ntotal, int d, const float* x, int64_t n, int R, int64_t** rcounts, int64_t** rclass_order, int topm, int64_t k, float* distances, int64_t* labels, int rank_batch_size, int mf) {

    //rank and filter
    assert(n%rank_batch_size == 0);
    int64_t R_m = (int64_t)R*topm;
    double rank_time = 0.0;
    double filter_time = 0.0;
    int num_batch=ceil(1.0*n/rank_batch_size);
    int buffer = std::max(1024,(int)(1.5*ntotal/bucket_num*topm));
    int *candSize = new int[rank_batch_size]();
    int64_t *candidates = new int64_t[rank_batch_size*buffer]();
    float *dist = new float[rank_batch_size*buffer]();
    int *order = new int[rank_batch_size*buffer];

    if(R==1){
        for(int i=0;i<num_batch;++i){
        //memset(counter,0,sizeof(uint8_t)*ntotal*rank_batch_size);
            double now_st=elapsed();
            for(int r=0;r<R;++r){
                #pragma omp parallel for
                for(int j=0; j<rank_batch_size; j++){
                    int &t = candSize[j];
                    int64_t candpos = j*buffer;
                    int64_t pos = rank_batch_size*i + j;
                    for(int l =0; l<topm; l++) {
                        int64_t cur_bucket = top_buckets[pos*R_m + topm*r+ l];
                        int64_t left_size = cur_bucket ? rcounts[r][cur_bucket-1] : 0;
                        int64_t bucketsz = rcounts[r][cur_bucket] - left_size;
                        for (int b=0; b<bucketsz; b++){
                            if(t<buffer){
                                int64_t &item_id = rclass_order[r][left_size + b];
                                int64_t idx = candpos+t;
                                candidates[idx] = item_id;
                                dist[idx] = fvec_L2sqr_ref(x+pos*d,xb+item_id*d,d);
                                ++t;
                            }
                        }
                    }
                }
            }
            filter_time += elapsed() -now_st;
            now_st = elapsed();
            #pragma omp parallel for
            for(int j=0; j<rank_batch_size; j++){
                int64_t offset = (int64_t)j*buffer;
                for(int l=0;l<buffer;++l){
                    order[offset + l] = l; 
                }
                std::partial_sort(order+offset,order+offset+k,order+offset+candSize[j],
                    [&](int left, int right) -> bool {
                        return dist[left+offset] < dist[right+offset];
                    });
                int64_t pos = rank_batch_size*i + j;
                for(int l=0;l<k;++l){
                    int o = order[offset+l];
                    labels[pos*k+l]=candidates[offset+o];
                    distances[pos*k+l]=dist[offset+o];
                }
                for(int l=0;l<buffer;++l){
                    candidates[offset + l] = 0;
                    dist[offset + l] = 0;
                }
                candSize[j]=0;
            }
            rank_time += elapsed() -now_st;
        }
    }
    else{
        uint8_t *counter = new uint8_t[ntotal*rank_batch_size]();

        for(int i=0;i<num_batch;++i){
            //memset(counter,0,sizeof(uint8_t)*ntotal*rank_batch_size);
            double now_st=elapsed();
            for(int r=0;r<R;++r){
                #pragma omp parallel for
                for(int j=0; j<rank_batch_size; j++){
                    int64_t pos = rank_batch_size*i + j;
                    for(int l =0; l<topm; l++) {
                        int64_t cur_bucket = top_buckets[pos*R_m + topm*r+ l];
                        int64_t left_size = cur_bucket ? rcounts[r][cur_bucket-1] : 0;
                        int64_t bucketsz = rcounts[r][cur_bucket] - left_size;
                        for (int b=0; b<bucketsz; b++){
                            counter[j*ntotal+rclass_order[r][left_size + b]]+=1;
                        }
                    }
                }
            }
            for(int r=0;r<R;++r){
                #pragma omp parallel for
                for(int j=0; j<rank_batch_size; j++){
                    int64_t pos = rank_batch_size*i + j;
                    int &t = candSize[j];
                    int64_t candpos = j*buffer;
                    //#pragma omp parallel for
                    for(int l =0; l<topm; l++) {
                        int64_t cur_bucket = top_buckets[pos*R_m + topm*r+ l];
                        int64_t left_size = cur_bucket ? rcounts[r][cur_bucket-1] : 0;
                        int64_t bucketsz = rcounts[r][cur_bucket] - left_size;
                        for (int b=0; b<bucketsz; b++){
                            int64_t &item_id = rclass_order[r][left_size + b];
                            uint8_t &now_counter = counter[j*ntotal+item_id];
                            if(now_counter>=mf){
                                if(t<buffer){
                                    int64_t idx = candpos+t;
                                    candidates[idx] = item_id;
                                    dist[idx] = fvec_L2sqr_ref(x+pos*d,xb+item_id*d,d);
                                    ++t;
                                }
                            }
                            now_counter=0;
                        }
                    }
                }
            }

            filter_time += elapsed() -now_st;
            now_st = elapsed();
            #pragma omp parallel for
            for(int j=0; j<rank_batch_size; j++){
                int64_t offset = (int64_t)j*buffer;
                for(int l=0;l<buffer;++l){
                    order[offset + l] = l; 
                }
                std::partial_sort(order+offset,order+offset+k,order+offset+candSize[j],
                    [&](int left, int right) -> bool {
                        return dist[left+offset] < dist[right+offset];
                    });
                int64_t pos = rank_batch_size*i + j;
                for(int l=0;l<k;++l){
                    int o = order[offset+l];
                    labels[pos*k+l]=candidates[offset+o];
                    distances[pos*k+l]=dist[offset+o];
                }
                int &s = candSize[j];
                for(int l=0;l<s;++l){
                    candidates[offset + l] = 0;
                    dist[offset + l] = 0;
                }
                s=0;
            }
            rank_time += elapsed() -now_st;
            // #pragma omp parallel for
            // for(int j=0; j<rank_batch_size; j++){
            //     int64_t pos = j*ntotal;
            //     for(int p=0;p<ntotal;++p){
            //         if()
            //     }
            // }
        }
        delete[] counter;
    }
    delete[] candSize;
    delete[] candidates;
    delete[] dist;
    delete[] order;
    std::cout<<"filter: "<<filter_time<<"\nrank: "<<rank_time<<'\n';
}
