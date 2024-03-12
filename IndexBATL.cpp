#include "IndexBATL.h"
#include <cstring>
#include <random>
#include <algorithm>
#include <sys/time.h>
#include <torch/script.h>
#include <vector>
#include <cmath>
#include <tuple>
#include "batl_filter.h"
#include "batl_utils.h"

#ifdef USE_FAISS
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#endif

namespace batl{

double elapsed() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

BATLTree::BATLTree(idx_t n, int n_bucktet, int n_branch, int init_method):ntotal(n),bucket_num(n_bucktet),n_tree_branch(n_branch),
        counts(nullptr), class_order(nullptr), card(nullptr){
    assert(n>0);
    bucket_order = new idx_t[ntotal];
    tree_height = ceil(log(bucket_num)/log(n_tree_branch));
    card = new idx_t[tree_height];
    card[tree_height-1] = 1;
    for(int i=tree_height-2;i>=0;--i){
        card[i]=card[i+1]*n_tree_branch;
    }
    num_all_leaf =  pow(n_tree_branch, tree_height);
    bucket2code = new idx_t[tree_height*bucket_num];
    #pragma omp parallel for
    for(int i=0;i<bucket_num;++i){
        for(int j=0,t=i;j<tree_height;++j){
            bucket2code[(i+1ll)*tree_height-j-1]=t%n_tree_branch;
            t/=n_tree_branch;
        }
    }
    if(init_method == 1){
        std::mt19937_64 rng;
        std::uniform_int_distribution<long long> distrib(0,bucket_num-1); //closed interval
        #pragma omp parallel for
        for(int i=0;i<ntotal;++i){
            bucket_order[i] = distrib(rng);
        }
        calc_from_bucket_order();
    }
    torch::jit::setGraphExecutorOptimize(false);
}

void BATLTree::calc_from_bucket_order() {
    delete[] counts;
    counts = new idx_t[bucket_num]();
    for(int i=0;i<ntotal;++i){
        ++counts[bucket_order[i]];
    }
    for(int i=1;i<bucket_num;++i){
        counts[i]+=counts[i-1];
    }
    delete[] class_order;
    class_order = new idx_t[ntotal];
    #pragma omp parallel for
    for(int i=0;i<ntotal;++i){
        class_order[i] = i;
    }
    std::sort(class_order,class_order+ntotal,
            [&](int left, int right) -> bool {
                return bucket_order[left] < bucket_order[right];
            });
}

void BATLTree::save(std::string fname) {
    FILE* f = fopen(fname.c_str(), "wb");
    fwrite(bucket_order, sizeof(idx_t), ntotal, f);
    fclose(f);
}

void BATLTree::load(std::string fname) {
    FILE* f = fopen(fname.c_str(), "rb");
    size_t total = fread(bucket_order, sizeof(idx_t), ntotal, f);
    // for(int i=0;i<20;++i){
    //     std::cout<<bucket_order[i]<<" ";
    // }
    //std::cout<<std::endl;
    //printf("%d %d %s", ntotal,total,fname.c_str());
    //fflush(stdout);
    assert(total == ntotal||!"Can't read the correct nb of items");
    fclose(f);
    calc_from_bucket_order();
    // for(int i=0;i<20;++i){
    //     std::cout<<class_order[i]<<" ";
    // }
}

torch::Tensor BaseModel::generatePath(torch::Tensor queries, int num_beams, int topk)
{
    //queries: [bs,1,dim]
    {
        torch::NoGradGuard no_grad;
        auto rep_queries = queries.repeat({1,num_beams,1}).view({queries.size(0)*num_beams,1,dim});
        auto cur_path = torch::full({queries.size(0)*num_beams,1},voc_size,torch::TensorOptions().dtype(torch::kLong).device(queries.device()));
        auto index_base = torch::arange(queries.size(0),torch::TensorOptions().dtype(torch::kLong).device(queries.device())).view({-1,1}).multiply_(num_beams);
        auto pred_scores = torch::full({queries.size(0),num_beams},-1e9,torch::TensorOptions().dtype(torch::kFloat32).device(queries.device()));
        pred_scores.index_put_({torch::indexing::Slice(),0},0);
        for(int i=1;i<=tgt_len;++i){
            //std::cout<<temp_res.sizes()<<std::endl;
            auto cur_log_prob = (this->generate(rep_queries,cur_path).index({torch::indexing::Slice(),-1,torch::indexing::Slice()})
                + pred_scores.view({-1,1})).view({queries.size(0),num_beams*voc_size});
            torch::Tensor indices;
            if(i<tgt_len){
                auto res = cur_log_prob.topk(num_beams,1);
                pred_scores.index_put_({torch::indexing::Slice(),torch::indexing::Slice()},std::get<0>(res));
                indices = std::get<1>(res);
            }else{
                indices = std::get<1>(cur_log_prob.topk(topk,1));
            }
            //std::cout<<indices.sizes()<<std::endl;
            cur_path = torch::cat({cur_path.index({(torch::trunc(torch::div(indices, voc_size)).to(torch::kLong) + index_base).view({-1})}), (indices%voc_size).view({-1,1})}, 1);
            //std::cout<<cur_path.sizes()<<std::endl;
        }
        return cur_path;//[bs*topk,tree_height+1]
    }
}

BaseModel::BaseModel(int query_dim, int tgt_voc_size, int max_tgt_len)
{
    voc_size = tgt_voc_size;
    tgt_len = max_tgt_len;
    dim = query_dim;
    model = nullptr;
}

torch::Tensor JitModel::generate(torch::Tensor queries,torch::Tensor paths){
    return jitmodel.get_method("generate")(std::vector<torch::jit::IValue>{queries,paths}).toTensor();
}

JitModel::JitModel(int query_dim, int tgt_voc_size, int max_tgt_len):BaseModel(query_dim,tgt_voc_size,max_tgt_len){}

void JitModel::eval()
{
    return;
}

torch::Tensor NativeModel::generate(torch::Tensor queries,torch::Tensor paths){
    return model->generate(queries, paths);
}

NativeModel::NativeModel(int query_dim, int tgt_voc_size, int max_tgt_len):BaseModel(query_dim,tgt_voc_size,max_tgt_len){}

void NativeModel::eval()
{
    model->eval();
}

IndexBATL::IndexBATL(
        int d,
        int n_label,
        MetricType metric,
        int d_model,
        std::vector<int> encoder_mlp,
        int n_head,
        int n_layer,
        int n_tree_branch,
        int intermediate_size,
        int bucket_num,
        int R)
        :d(d), metric(metric), n_label(n_label), d_model(d_model), encoder_mlp(encoder_mlp),
        n_head(n_head), n_layer(n_layer), n_tree_branch(n_tree_branch),
        intermediate_size(intermediate_size), bucket_num(bucket_num),
        R(R),vector_size(sizeof(float)*d),label_size(sizeof(idx_t)*n_label),ntrain(0),
        device(torch::Device(torch::kCPU)),cpu(torch::Device(torch::kCPU)){
            inited = 0;
            tree = new BATLTree*[R];
            models = new BaseModel*[R];
            if (torch::cuda::is_available()) {
                std::cout << "CUDA is available! Training on GPU." << std::endl;
                device = torch::Device(torch::kCUDA);
            }
        }

void IndexBATL::run(){
   
}

void IndexBATL::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels) const {
    const int retrieve_batch_size = 1000;
    const int num_beams=100;
    const float *xb = get_xb();
    //int R = 1;
    for(int i=0;i<R;++i){
        models[i]->eval();
    }
    //retrieve
    double st = elapsed();
    double time_only_infer = 0.0;
    int num_batch=ceil(1.0*n/retrieve_batch_size);
    const int topm = 100;//nb of bucket
    idx_t *top_buckets = new idx_t[n*R*topm]();
    idx_t R_m = topm*R;
    for(int i=0;i<num_batch;++i){
        {
            torch::NoGradGuard no_grad;
            int cur_size=std::min(retrieve_batch_size,(int)(n-(idx_t)retrieve_batch_size*i));
            auto batch_x = torch::from_blob((float*)x+retrieve_batch_size*i*d,{cur_size,1,d},torch::kFloat).to(device);
            for(int r=0;r<R;++r){
                int rh=tree[r]->tree_height;
                double infer_st = elapsed();
                torch::Tensor cur_path;
                // if(model[r]==nullptr){
                //     {
                //         torch::NoGradGuard no_grad;
                //         int tgt_len = tree[0]->tree_height;
                //         auto rep_queries = batch_x.repeat({1,num_beams,1}).view({batch_x.size(0)*num_beams,1,d});
                //         auto tmp_path = torch::full({batch_x.size(0)*num_beams,1},n_tree_branch,torch::TensorOptions().dtype(torch::kLong).device(batch_x.device()));
                //         auto index_base = torch::arange(batch_x.size(0),torch::TensorOptions().dtype(torch::kLong).device(batch_x.device())).view({-1,1}).multiply_(num_beams);
                //         auto pred_scores = torch::full({batch_x.size(0),num_beams},-1e9,torch::TensorOptions().dtype(torch::kFloat32).device(batch_x.device()));
                //         pred_scores.index_put_({torch::indexing::Slice(),0},0);
                //         for(int i=1;i<=tgt_len;++i){
                //             //std::cout<<temp_res.sizes()<<std::endl;
                //             auto x = std::vector<torch::jit::IValue>{rep_queries,tmp_path};
                //             auto tmpres = (jitmodel[r].get_method("generate")(x)).toTensor();
                //             auto cur_log_prob = (tmpres.index({torch::indexing::Slice(),-1,torch::indexing::Slice()})
                //                 + pred_scores.view({-1,1})).view({batch_x.size(0),num_beams*n_tree_branch});
                //             torch::Tensor indices;
                //             if(i<tgt_len){
                //                 auto res = cur_log_prob.topk(num_beams,1);
                //                 pred_scores.index_put_({torch::indexing::Slice(),torch::indexing::Slice()},std::get<0>(res));
                //                 indices = std::get<1>(res);
                //             }else{
                //                 indices = std::get<1>(cur_log_prob.topk(topm,1));
                //             }
                //             //std::cout<<indices.sizes()<<std::endl;
                //             tmp_path = torch::cat({tmp_path.index({(torch::trunc(torch::div(indices, n_tree_branch)).to(torch::kLong) + index_base).view({-1})}), (indices%n_tree_branch).view({-1,1})}, 1);
                //             //std::cout<<tmp_path.sizes()<<std::endl;
                //         }
                //         cur_path = tmp_path.to(cpu);
                //     }
                // }else{
                    cur_path = models[r]->generatePath(batch_x, num_beams, topm).to(cpu);
                //}
                //std::cout<<cur_path.sizes()<<std::endl;
                time_only_infer += elapsed() - infer_st;
                auto cur_path_a = cur_path.accessor<long,2>();//[bs*topk,tree_height+1]
                #pragma omp parallel for
                for(int p=0;p<cur_size;++p){
                    idx_t pos = retrieve_batch_size*i + p;
                    for(int q=0;q<topm;++q){
                        idx_t res = 0;
                        for(int l=1;l<=rh;++l){
                            res+=tree[r]->card[l-1]*cur_path_a[topm*p+q][l];
                        }
                        top_buckets[pos*R_m+topm*r+q] = res;
                    }
                }
            }
        }
    }
    std::cout<<"time_only_infer: "<<time_only_infer<<"\nretrieve: "<<elapsed()-st<<'\n';
#ifdef USE_FAISS
    const bool use_faiss = false;
    if(use_faiss){
        //init faiss
        idx_t *top_buckets_new = new idx_t[R*n*topm]();
        for(int i=0;i<n;++i){
            for(int j=0;j<R;++j){
                for(int k=0;k<topm;++k){
                    top_buckets_new[j*n*topm+i*topm+k] /*[j][i][k]*/= top_buckets[i*R*topm+j*topm+k];
                }
            }
        }
        delete[] top_buckets;
        int buffer = std::max(1024,(int)(1.5*ntotal/bucket_num));
        std::cout<<"buffer =="<<buffer<<std::endl;
        faiss::IndexFlatL2** quantizers = new faiss::IndexFlatL2*[R];
        faiss::IndexIVFFlat** indexes = new faiss::IndexIVFFlat*[R];
        
        for(int i=0;i<R;++i){
            quantizers[i] = new faiss::IndexFlatL2(d);
            indexes[i] = new faiss::IndexIVFFlat(quantizers[i],d,bucket_num);
            indexes[i]->is_trained = true;
            printf("Add core\n");
            fflush(stdout);
            indexes[i]->add_core(ntotal, get_xb(), nullptr, (faiss::idx_t*)tree[i]->bucket_order);
        }
        float *C = new float[R*n*topm]();
        float *D = new float[R*n*buffer]();
        idx_t *I = new idx_t[R*n*buffer]();
        std::pair<float,idx_t> *dipair = new std::pair<float,idx_t>[n*R*buffer];
        if(R==1){
            double search_st = elapsed();
            indexes[0]->nprobe = topm;
            indexes[0]->search_preassigned(n,x,k,(faiss::idx_t*)top_buckets_new,C,distances,(faiss::idx_t*)labels,false);
            std::cout<<"search: "<<elapsed()-search_st<<std::endl;
            return;
        }
        // searching
        double search_st = elapsed();
        for(int i=0;i<R;++i){
            indexes[i]->nprobe = topm;
            indexes[i]->search_preassigned(n,x,buffer,(faiss::idx_t*)top_buckets_new+i*n*topm,C+i*n*topm,D+i*n*buffer,(faiss::idx_t*)I+i*n*buffer,false);
            // printf("R == %d\n",i);
            // for(int j=0;j<2;++j){
            //     for(int k=0;k<buffer;++k){
            //         if(I[j*buffer+k]<0){
            //             continue;
            //         }
            //         printf("%d(%f) ",I[j*buffer+k],D[j*buffer+k]);
            //     }
            //     puts("");
            // }
        }
        std::cout<<"search: "<<elapsed()-search_st<<std::endl;
        
        double sort_st = elapsed();
        #pragma omp parallel for
        for(int i=0;i<n;++i){
            idx_t st = i*R*buffer;
            idx_t cnt = 0;
            for(int j=0;j<R;++j){
                int pos_st = j*n*buffer + i*buffer;
                for(int k=0;k<buffer;++k){
                    idx_t pos = pos_st + k;
                    if(I[pos]<0){
                        break;
                    }
                    dipair[st+cnt++]={D[pos],I[pos]};
                }
            }
            std::sort(dipair+st,dipair+st+cnt);
            idx_t fill_p = i*k, fill_ed = (i+1)*k, data_p=st, data_end = st + cnt;
            while(fill_p< fill_ed && data_p<data_end){
                distances[fill_p]=dipair[data_p].first;
                labels[fill_p]=dipair[data_p].second;
                ++fill_p;
                ++data_p;
                while(dipair[data_p-1].second==dipair[data_p].second){
                    ++data_p;
                }
            }
            while(fill_p < fill_ed){
                labels[fill_p++]=-1;
            }
            // if(i<10){
            //     for(int p=0;p<k;++p){
            //         printf("%d(%f) ",distances[i*k+p],labels[i*k+p]);
            //     }
            //     puts("");
            // }
        }
        std::cout<<"sort(more): "<<elapsed()-sort_st<<std::endl;
        return;
    }
#endif
    idx_t** rcounts = new idx_t*[R];
    idx_t** rclass_order = new idx_t*[R];
    for(int i=0;i<R;++i){
        rcounts[i] = tree[i]->counts;
        rclass_order[i] = tree[i]->class_order;
    }
    filter_and_rank(top_buckets, bucket_num, xb, ntotal, d, x, n, R, rcounts, rclass_order, topm, k, distances, labels, 50, 2);

}

void IndexBATL::save(std::string path) {

    for(int i=0;i<R;++i){
        torch::save(models[i]->model, path + std::to_string(i) + std::string(".pth"));
        tree[i]->save(path + std::to_string(i) + std::string(".bin"));
    }
}

void IndexBATL::load(std::string path) {
    if(!inited){
        for(int i=0;i<R;++i){
            tree[i] = new BATLTree(ntotal, bucket_num, n_tree_branch, 0);
            models[i] = new NativeModel(d,tree[i]->n_tree_branch,tree[i]->tree_height);
            models[i]->model = std::make_shared<TransformerModelImpl>(d,tree[0]->n_tree_branch,tree[0]->tree_height,d_model,encoder_mlp,n_head,n_layer, 0.1, intermediate_size);
        }
        inited = 1;
    }
    for(int i=0;i<R;++i){
        torch::load(models[i]->model, path + std::to_string(i) + std::string(".pth"));
        tree[i]->load(path + std::to_string(i) + std::string(".bin"));
    }

}

void IndexBATL::load_jit(std::string path)
{
    if(!inited){
        for(int i=0;i<R;++i){
            tree[i] = new BATLTree(ntotal, bucket_num, n_tree_branch, 0);
            models[i] = new JitModel(d,tree[i]->n_tree_branch,tree[i]->tree_height);
            //model[i] = nullptr;
            //jitmodel[i] = torch::jit::load(path + std::to_string(i) + std::string(".jit.pt"));
        }
        inited = 1;
    }
    for(int i=0;i<R;++i){
        tree[i]->load(path + std::to_string(i) + std::string(".bin"));
        models[i]->jitmodel = torch::jit::load(path + std::to_string(i) + std::string(".jit.pt"));
    }
}

void IndexBATL::assign_train(idx_t n, float* x, idx_t* label) {
    if (n == 0) {
        return;
    }
    ntrain = n;
    traindata = x;
    trainlabel = label;
}

void IndexBATL::train(int train_batch_size, int total_epoch, idx_t balance_batch_size, int balance_epoch_interval){
    if(!inited){
        for(int i=0;i<R;++i){
            tree[i] = new BATLTree(ntotal, bucket_num, n_tree_branch, 1);
            //model[i] = std::make_shared<TransformerModelImpl>(d,tree[0]->n_tree_branch,tree[0]->tree_height,d_model,encoder_mlp,n_head,n_layer, 0.1, intermediate_size);
            //model[i]->to(device);

            models[i] = new NativeModel(d,tree[i]->n_tree_branch,tree[i]->tree_height);
            models[i]->model = std::make_shared<TransformerModelImpl>(d,tree[i]->n_tree_branch,tree[i]->tree_height,d_model,encoder_mlp,n_head,n_layer, 0.1, intermediate_size);
            models[i]->model->to(device);
        }
        inited = 1;
    }
    assert(ntotal > 0 || !"No database to train");
    assert(ntrain > 0 || !"No training set to train");
    torch::optim::SGD** optimizer = new torch::optim::SGD*[R];
    for(int i=0;i<R;++i){
        optimizer[i] = new torch::optim::SGD(models[i]->model->parameters(), /*lr=*/0.01);
    }
    auto train_set = CustomDataset(d, ntrain, n_label, this->get_xt(), this->get_yt()).map(torch::data::transforms::Stack<>());
    auto train_loader =
      torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
          std::move(train_set), train_batch_size);


    int ih = tree[0]->tree_height;
    int dim2 = (1+ih);
    idx_t* temp_y = new idx_t[train_batch_size*dim2];
    double inference_time = 0;
    int intferenct_cnt = 0;
    double upd_time = 0;
    int upd_cnt = 0;
    for(int epoch = 0; epoch < total_epoch; ++epoch){
        for (auto& batch : *train_loader) {
            double st = elapsed();
            auto data = batch.data.to(device);
            auto targets = batch.target;
            auto t = targets.accessor<long,2>();
            for(int i=0;i<R;++i){
                models[i]->model->train();
                for(int j=0;j<train_batch_size;++j){
                    int bucket = tree[i]->bucket_order[t[j][0]];
                    for(int k=0;k<ih;++k){
                        temp_y[j*dim2+k+1]=tree[i]->bucket2code[bucket*ih+k];
                    }
                    temp_y[j*dim2]=n_tree_branch;
                }
                auto tensor_y = torch::from_blob(temp_y,{train_batch_size,dim2},torch::kI64);
                //std::cout<<data.sizes()<<' '<<tensor_y.sizes()<<std::endl;
                optimizer[i]->zero_grad();
                tensor_y = tensor_y.to(device);
                auto log_prob = models[i]->model->forward(data, tensor_y.index({torch::indexing::Slice(),torch::indexing::Slice(0, -1)}));
                //auto branch = model[i]->generateBranch(data, tensor_y.index({torch::indexing::Slice(),torch::indexing::Slice(0, -1)}),n_tree_branch);
                //std::cout<<branch.sizes()<<std::endl;
                //std::cout<<log_prob.sizes()<<std::endl;
                auto loss = -log_prob.gather(2, tensor_y.index({torch::indexing::Slice(),torch::indexing::Slice(1, torch::indexing::None)}).view({data.size(0), ih, 1})).sum(1).mean();
                std::cout<<i<<" : "<<loss<<"\n";
                loss.backward();
                optimizer[i]->step();
            }
            inference_time += elapsed() - st;
            ++intferenct_cnt;
        }
        std::cout<<"inference: "<<inference_time<<' '<<intferenct_cnt<<" "<<inference_time/intferenct_cnt<<'\n';
        std::cout<<"---------------------epoch "<<epoch<<" finished---------------------\n";
        //if(epoch<30 && epoch % 2 ==0){

        //continue;
        //if((epoch<50 && epoch % 2 ==0)||(epoch>=50&&epoch<100 && epoch % 5 ==0)||(epoch>=100&&epoch<150 && epoch % 10 ==0)){
        if((epoch+1)%balance_epoch_interval == 0){
            double st = elapsed();
            balance_update(balance_batch_size);
            upd_time += elapsed() - st;
            ++upd_cnt;
            std::cout<<"---------------------epoch "<<epoch<<" updating---------------------\n";

            std::cout<<"upd: "<<upd_time<<' '<<upd_cnt<<" "<<upd_time/upd_cnt<<'\n';
        }

    }
    delete[] temp_y;
}

void IndexBATL::balance_update(idx_t balance_batch_size) {
    for(int i=0;i<R;++i){
        models[i]->eval();
    }
    const double alpha = 1.0;
    const int nb = ceil(1.0*ntotal/balance_batch_size);
    idx_t *item_ids = new idx_t[ntotal];
    #pragma omp parallel for
    for(int i=0;i<ntotal;++i){
        item_ids[i]=i;
    }
    {
        torch::NoGradGuard no_grad;
        int max_tgt_len = tree[0]->tree_height;
        float* base = get_xb();
        for(int i=0;i<R;++i){
            idx_t* cur_bucket_order = new idx_t[ntotal]();
            auto cur_bucket_order_t = torch::from_blob(cur_bucket_order,{ntotal},torch::kI64);
            idx_t* cur_path = new idx_t[ntotal*max_tgt_len];
            auto cur_path_t = torch::from_blob(cur_path, {ntotal,max_tgt_len},torch::kI64);
            #pragma omp parallel for
            for(int j=0;j<ntotal*max_tgt_len;++j){
                cur_path[j]=n_tree_branch;
            }
            for(int l=1;l<=max_tgt_len;++l){
                std::random_shuffle(item_ids,item_ids+ntotal);
                int cur_bucket_num = pow(n_tree_branch, l);
                idx_t *cur_bucket_counts = new idx_t[cur_bucket_num]();
                auto cur_bucket_counts_t = torch::from_blob(cur_bucket_counts,{cur_bucket_num}, torch::kI64);
                int lim_bucket_counts = ceil(1.0*ntotal/ cur_bucket_num) * alpha;
                for(int j=0;j<ntotal;++j){
                    cur_bucket_order[j]*=n_tree_branch;
                }
                for(int j=0;j<nb;++j){
                    printf("R: %d: l: %d %d/%d\n",i,l,j,nb);
                    idx_t cur_size = std::min(balance_batch_size, ntotal-balance_batch_size*j);
                    float* batch_query=new float[cur_size*d];
                    idx_t* batch_cur_path=new idx_t[cur_size*l];
                    int batch_st = j*balance_batch_size;
                    #pragma omp parallel for
                    for(int k=0;k<cur_size;++k){
                        memcpy(batch_query+k*d, base+item_ids[batch_st+k]*d, sizeof(float)*d);
                        memcpy(batch_cur_path+k*l,cur_path+item_ids[batch_st+k]*max_tgt_len,sizeof(idx_t)*l);
                    }
                    auto batch_query_t = torch::from_blob(batch_query,{cur_size,1,d},torch::kFloat);
                    auto batch_cur_path_t = torch::from_blob(batch_cur_path,{cur_size,l},torch::kI64);
                    auto batch_index = models[i]->model->generateBranch(batch_query_t.to(device),batch_cur_path_t.to(device),n_tree_branch).to(cpu);
                    //std::cout<<batch_index.sizes()<<std::endl;
                    auto batch_item_ids = torch::from_blob(item_ids+batch_st,{cur_size},torch::kI64);
                    auto bucket_id = (cur_bucket_order_t.index({batch_item_ids}).view({-1,1}) + batch_index); //broadcast
                    auto index = (cur_bucket_counts_t.index({bucket_id.view({-1})}).view({cur_size, n_tree_branch}) >= lim_bucket_counts).to(torch::kInt).argmin(-1).view({-1,1});
                    if(l < max_tgt_len){
                        //for(int k=0;k<cur_size;++k){
                            //cur_path[item_ids[batch_st+k]*max_tgt_len+l]
                        //}
                        cur_path_t.index_put_({batch_item_ids,l},batch_index.gather(-1,index).view({-1}));
                    }
                    auto sel_bucket_id = bucket_id.gather(-1,index).view({-1});
                    cur_bucket_order_t.index_put_({batch_item_ids}, sel_bucket_id);
                    auto sel_bucket_id_a = sel_bucket_id.accessor<long,1>();
                    for(int k=0;k<cur_size;++k){
                        ++cur_bucket_counts[sel_bucket_id_a[k]];
                    }
                    delete[] batch_query;
                    delete[] batch_cur_path;
                }
                delete[] cur_bucket_counts;
            }
            delete[] tree[i]->bucket_order;
            tree[i]->bucket_order = cur_bucket_order;
            tree[i]->calc_from_bucket_order();
            delete[] cur_path;
        }
    }
    delete[] item_ids;
}

void IndexBATL::assign_base(idx_t n, float* x) {
    if (n == 0) {
        return;
    }
    ntotal = n;
    base = x;
}

float* IndexBATL::get_xb() {
    return (float*)base;
}

const float* IndexBATL::get_xb() const {
    return (const float*)base;
}

float* IndexBATL::get_xt() {
    return (float*)traindata;
}

const float* IndexBATL::get_xt() const {
    return (const float*)traindata;
}

idx_t* IndexBATL::get_yt() {
    return (idx_t*)trainlabel;
}

const idx_t* IndexBATL::get_yt() const {
    return (const idx_t*)trainlabel;
}

}