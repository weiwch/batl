#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "IndexBATL.h"
#include <torch/script.h>

#include "batl_utils.h"
#ifdef USE_FAISS
#include <faiss/IndexFlat.h>
#endif
double elapsed2() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}
using namespace batl;

int main() {
    // torch::jit::script::Module model = torch::jit::load(std::string("../jitmodel2/") + std::to_string(0) + std::string(".jit.pt"));
    // torch::Tensor query = torch::ones({100,1,128},torch::TensorOptions().dtype(torch::kFloat).device(torch::Device(torch::kCUDA)));
    // torch::Tensor path = torch::ones({100,1},torch::TensorOptions().dtype(torch::kLong).device(torch::Device(torch::kCUDA)));
    // auto res = model.get_method("generate")({query,path}).toTensor();
    // std::cout<<res.sizes()<<" "<<res.index({0,0})<<std::endl;
    // return 0;
    MetricType metric = MetricType::METRIC_L2;
    IndexBATL index(128, 10 ,metric, 512, std::vector<int>({1024,512}), 4, 1, 64, 2048, 4096, 4);
    //faiss::IndexBATL index(128, 100 ,metric, 256, std::vector<int>({1024,256}), 4, 1, 64, 1024, 4096, 4); //512 -> 256 next try 2048-> 1024    
    //index.run();

    std::mt19937 rng;
    std::uniform_real_distribution<> distrib;
    
    size_t d;
    double t0 = elapsed2();

    {
        printf("[%.3f s] Loading train set\n", elapsed2() - t0);
        size_t nt;
        float* xt = fvecs_read("../sift1M/sift_learn.fvecs", &d, &nt);
        printf("[%.3f s] Training on %ld vectors\n", elapsed2() - t0, nt);


        printf("[%.3f s] Loading database\n", elapsed2() - t0);
        size_t nb, d2;
        float* xb = fvecs_read("../sift1M/sift_base.fvecs", &d2, &nb);
        assert(d == d2 || !"dataset does not have same dimension as train set");
        printf("Database size: %ld \n", nb);
        index.assign_base(nb, xb);


        const bool FIRST_RUN = false;
        if(FIRST_RUN){
#ifdef USE_FAISS
            faiss::IndexFlatL2 index_for_gt(d);
            index_for_gt.add(nb, xb);
            printf("[%.3f s] Gen ground truth for training set\n", elapsed2() - t0);

            printf("Finding the %d nearest.\n", index.n_label);
            idx_t* I = new idx_t[index.n_label * nt];
            float* D = new float[index.n_label * nt];

            printf("[%.3f s] Searching\n", elapsed2() - t0);
            fflush(stdout);
            index_for_gt.search(nt, xt, index.n_label, D, I);
            index_for_gt.~IndexFlatL2();
            delete[] D;

            printf("[%.3f s] Searching OK\n", elapsed2() - t0);
            fflush(stdout);
            index.assign_train(nt, xt, I);

            int *I_int = new int[index.n_label * nt];
            for(size_t i = 0; i < index.n_label * nt; ++i){
                I_int[i] = (int) I[i];
            }
            printf("Transfer OK\n");
            fflush(stdout);
            char fname[56];
            sprintf(fname, "../sift1M/sift_learn_l2_gts_%d.ivecs", index.n_label);
            fvecs_write(fname, index.n_label, nt, (float*) I_int);
            delete[] I_int;
#endif
        }
        else{
            printf("[%.3f s] Read ground truth for training set\n", elapsed2() - t0);
            char fname[56];
            sprintf(fname, "../sift1M/sift_learn_l2_gts_%d.ivecs", index.n_label);

            size_t nt2;
            size_t label_len;
            int* train_gt_int = ivecs_read(fname, &label_len, &nt2);

            assert(label_len == index.n_label || !"incorrect nb of labels in training set");
            assert(nt2 == nt || !"incorrect nb of items in training set");
        

            idx_t* train_gt = new idx_t[nt * label_len];
            for (int i = 0; i < nt * label_len; i++) {
                train_gt[i] = train_gt_int[i];
            }
            delete[] train_gt_int;
            index.assign_train(nt, xt, train_gt);
        }
    }

    //index.load("../model/");
    index.train(5000,20,50,5);
    index.save("../model_test/");
    //index.load("../model_test2/");
    //index.load_jit("../test_save_jit/");
    //index.train();
    //index.save("../model_d256_l100/");
    //printf("model load OK");
    //index.train();
    //index.save("../new2/");
    //index.run();
    size_t nq;
    float* xq;

    {
        printf("[%.3f s] Loading queries\n", elapsed2() - t0);

        size_t d2;
        xq = fvecs_read("../sift1M/sift_query.fvecs", &d2, &nq);
        assert(d == d2 || !"query does not have same dimension as train set");
    }

    size_t k;         // nb of results per query in the GT
    idx_t* gt; // nq * k matrix of ground-truth nearest-neighbors

    {
        printf("[%.3f s] Loading ground truth for %ld queries\n",
               elapsed2() - t0,
               nq);

        // load ground-truth and convert int to long
        size_t nq2;
        int* gt_int = ivecs_read("../sift1M/sift_groundtruth.ivecs", &k, &nq2);
        assert(nq2 == nq || !"incorrect nb of ground truth entries");

        gt = new idx_t[k * nq];
        for (int i = 0; i < k * nq; i++) {
            gt[i] = gt_int[i];
        }
    }
    int new_k=10;
    idx_t* I = new idx_t[new_k * nq];
    float* D = new float[new_k * nq];
    index.search(nq,xq,new_k,D,I);

    // for(int i=1;i<10;++i){
    //     for(int j=0;j<10;++j){
    //         printf("%ld : %.2f ",I[i*new_k+j],D[i*new_k+j]);
    //         float dist_gt = 0;
    //     }
    //     puts("------------------");
    //     for(int j=0;j<10;++j){
    //         float dist_gt = 0;
    //         for(int p=0;p<d;++p){
    //             float dlt = xq[i*d+p]-index.get_xb()[gt[i*k+j]*d+p];
    //             dist_gt += dlt*dlt;
    //         }
    //         printf("%ld : %.2f ",gt[i*k+j],dist_gt);
    //     }
    //     puts("");
    // }

    int shit = 0;
    for(int i=0;i<nq;++i){
        std::set<idx_t> st;
        int hit = 0;
        for(int j=0;j<new_k;++j){
            st.insert(gt[i*k+j]);
        }
        for(int j=0;j<new_k;++j){
            if(st.count(I[i*new_k+j])){
                hit++;
            }
        }
        //std::cout<<hit<<std::endl;
        shit+=hit;
        if(i>50&&hit==0){
            //printf("recall@%ld : %d -th: %.5f\n",new_k,i,1.0*shit/(i*new_k));
        }
    }
    printf("recall@%ld : %d %.5f\n",new_k,shit,1.0*shit/(nq*new_k));
    return 0;
}