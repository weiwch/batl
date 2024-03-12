%module batl_filter
%{
#define SWIG_FILE_WITH_INIT
void filter_and_rank(int64_t* top_buckets, int64_t n_R_topm, float* xb, int64_t ntotal, int64_t d, float* x, int64_t n, int64_t d2, int64_t* rcounts_proxy, int64_t R1, int64_t bucket_num, int64_t* rclass_order_proxy, int64_t R2, int64_t ntotal2, int64_t topm, int64_t k, float* distances, int64_t n_dis, int64_t d_dis, int64_t* labels, int64_t n_l, int64_t d_l, int64_t rank_batch_size, int64_t mf);
%}
%include "numpy.i"
%include "stdint.i"
%init %{
import_array();
%}
%apply (float* INPLACE_ARRAY2, int64_t DIM1, int DIM2 ){(float* xb, int64_t ntotal, int d)}
%apply (float* INPLACE_ARRAY2, int DIM1, int DIM2) {(float* x,int dim,int dim2)};

%numpy_typemaps(int64_t, NPY_LONGLONG, int64_t)
%numpy_typemaps(float, NPY_FLOAT, int64_t)
%apply (int64_t* IN_ARRAY1, int64_t DIM1) {(int64_t* top_buckets, int64_t n_R_topm)}
%apply (float* IN_ARRAY2, int64_t DIM1, int64_t DIM2) {(float* xb, int64_t ntotal, int64_t d)}
%apply (float* IN_ARRAY2, int64_t DIM1, int64_t DIM2) {(float* x, int64_t n, int64_t d2)}
%apply (int64_t* IN_ARRAY2, int64_t DIM1, int64_t DIM2) {(int64_t* rcounts_proxy, int64_t R1, int64_t bucket_num)}
%apply (int64_t* IN_ARRAY2, int64_t DIM1, int64_t DIM2) {(int64_t* rclass_order_proxy, int64_t R2, int64_t ntotal2)}
%apply (float* INPLACE_ARRAY2, int64_t DIM1, int64_t DIM2) {(float* distances, int64_t n_dis, int64_t d_dis)}
%apply (int64_t* INPLACE_ARRAY2, int64_t DIM1, int64_t DIM2) {(int64_t* labels, int64_t n_l, int64_t d_l)}
void filter_and_rank(int64_t* top_buckets, int64_t n_R_topm, float* xb, int64_t ntotal, int64_t d, float* x, int64_t n, int64_t d2, int64_t* rcounts_proxy, int64_t R1, int64_t bucket_num, int64_t* rclass_order_proxy, int64_t R2, int64_t ntotal2, int64_t topm, int64_t k, float* distances, int64_t n_dis, int64_t d_dis, int64_t* labels, int64_t n_l, int64_t d_l, int64_t rank_batch_size, int64_t mf);