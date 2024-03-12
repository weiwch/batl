#pragma once

#include <torch/torch.h>
#include <vector>
#include <cmath>
#include <algorithm>

#include <sys/time.h>

namespace batl{

// 64-bit int
typedef int64_t idx_t;


enum MetricType {
    METRIC_INNER_PRODUCT = 0, ///< maximum inner product search
    METRIC_L2 = 1,            ///< squared L2 search
    METRIC_L1,                ///< L1 (aka cityblock)
    METRIC_Linf,              ///< infinity distance
};

struct EmbeddingLayerImpl : torch::nn::Module {
    torch::nn::Embedding voc_emb{nullptr}, position_encoder{nullptr};
    torch::nn::Dropout dropout{nullptr};
    torch::nn::LayerNorm layer_norm{nullptr};
    float* pe_arr;
    EmbeddingLayerImpl(int voc_size=4,int embed_dim=96,int max_seq_len = 10,float drop_out=0.1)
    :voc_emb(torch::nn::Embedding(torch::nn::EmbeddingOptions(voc_size+2,embed_dim).padding_idx(voc_size+1))),
    layer_norm(torch::nn::LayerNorm(torch::nn::LayerNormOptions({embed_dim}))),
    dropout(torch::nn::Dropout(torch::nn::DropoutOptions(drop_out)))
    {
        register_module("voc_emb", voc_emb);
        pe_arr = new float[max_seq_len*embed_dim];
        for(int i=0;i<max_seq_len;++i){
            for(int j=0;j<embed_dim;j+=2){
                pe_arr[i*embed_dim+j]=sin(i*1.0/(pow(10000.0, 2.0*i/embed_dim)));
                pe_arr[i*embed_dim+j+1]=cos(i*1.0/(pow(10000.0, 2.0*(i+1))/embed_dim));
            }
        }
        auto pe = torch::from_blob(pe_arr, {max_seq_len, embed_dim}, torch::kFloat);
        torch::nn::EmbeddingFromPretrainedOptions option;
        option.freeze(false);
        position_encoder = torch::nn::Embedding::from_pretrained(pe, option);
        register_module("position_encoder", position_encoder);
        register_module("layer_norm",layer_norm);
        register_module("dropout", dropout);
    }
    torch::Tensor forward(torch::Tensor seq) {
        //seq [bs,seq_len]
        //return [bs,seq_len,emb_dim]

        //std::cout<<seq.sizes()<<std::endl;
        auto x1 = voc_emb->forward(seq);
        //std::cout<<x1.sizes()<<std::endl;

        //std::cout<<position_encoder->weight.sizes()<<std::endl;
        auto x2 = position_encoder->weight.index({torch::indexing::Slice(0,seq.sizes()[1],torch::indexing::None)});

        //std::cout<<x2.sizes()<<std::endl;
        return dropout(layer_norm(x1+x2));
    }
    ~EmbeddingLayerImpl(){
        delete[] pe_arr;
    }
};
TORCH_MODULE(EmbeddingLayer);

struct EncoderImpl : torch::nn::Module {
    torch::nn::Sequential sequential_net;

    EncoderImpl(int input_dim, std::vector<int> hidden_layer){
        
        //std::vector<torch::nn::NamedAnyModule> module_lst;
        sequential_net->push_back(std::string("input"), torch::nn::Linear(torch::nn::LinearOptions(input_dim, hidden_layer[0])));
        // add init and bias later
        sequential_net->push_back(std::string("activate_input"), torch::nn::LeakyReLU());
        for(int i=1;i<hidden_layer.size();++i){
            sequential_net->push_back(std::string("linear_")+std::to_string(i),
                torch::nn::Linear(torch::nn::LinearOptions(hidden_layer[i-1], hidden_layer[i])));
            if(i!=hidden_layer.size()-1){
                sequential_net->push_back(std::string("activate_linear_")+std::to_string(i),
                    torch::nn::LeakyReLU());
            }
        }
        register_module("sequential_net", sequential_net);
    }

    torch::Tensor forward(torch::Tensor queries) {
        //queries : [bs,1,dim]
        return sequential_net->forward(queries);
    }
};
TORCH_MODULE(Encoder);

struct TransformerModelImpl : torch::nn::Module {
    std::shared_ptr<EmbeddingLayerImpl> decoder_embedding_layer = nullptr;
    std::shared_ptr<EncoderImpl> encoder = nullptr ;
    torch::nn::TransformerDecoder decoder = nullptr;
    torch::nn::Linear linear = nullptr;
    torch::Tensor tgt_mask;
    int voc_size;
    int tgt_len;
    int dim;
    TransformerModelImpl(int query_dim = 128,
                    int tgt_voc_size = 4,
                    int max_tgt_len = 15,
                    int d_model = 256,
                    std::vector<int> encoder_MLP={1024,256},
                    int n_head = 4,
                    int num_layers = 6,
                    float drop_out=0.1,
                    int intermediate_size=1024
                    ){
        assert(d_model==*encoder_MLP.rbegin());
        voc_size = tgt_voc_size;
        tgt_len = max_tgt_len;
        dim = query_dim;
        decoder_embedding_layer=std::make_shared<EmbeddingLayerImpl>(
                tgt_voc_size,
                d_model,
                max_tgt_len,
                drop_out
            );
        encoder = std::make_shared<EncoderImpl> (query_dim, encoder_MLP);
        decoder=torch::nn::TransformerDecoder(torch::nn::TransformerDecoderOptions(
            torch::nn::TransformerDecoderLayerOptions(d_model,n_head).dim_feedforward(intermediate_size).dropout(drop_out), num_layers));
        linear=torch::nn::Linear(torch::nn::LinearOptions(d_model,tgt_voc_size));
        register_module("decoder_embedding_layer",decoder_embedding_layer);
        register_module("encoder",encoder);
        register_module("decoder",decoder);
        register_module("linear",linear);
        
        tgt_mask = register_buffer("tgt_mask",torch::triu(torch::full({max_tgt_len,max_tgt_len},-std::numeric_limits<float>::infinity()),1));
    }
    torch::Tensor forward(torch::Tensor queries,torch::Tensor paths) {
        //queries: [bs,1,dim]
        //paths: [bs,seq_len]
        auto x1 = decoder_embedding_layer->forward(paths).permute({1, 0, 2});
        auto x2 = encoder->forward(queries).permute({1, 0, 2});
        //std::cout<<x1.sizes()<<"\n";
        //std::cout<<x2.sizes()<<"\n";
        auto msk = tgt_mask.index({torch::indexing::Slice(0, paths.sizes()[1], torch::indexing::None),torch::indexing::Slice(0, paths.sizes()[1], torch::indexing::None)});
        //::cout<<msk.sizes()<<"\n";
        //std::cout<<msk<<'\n';
        auto x3= decoder(x1,
            x2,
            msk);
        //std::cout<<x3.sizes()<<"\n";
        auto x4 = x3.permute({1, 0, 2});
        auto t = torch::nn::functional::log_softmax(
            linear(x4),
            torch::nn::functional::LogSoftmaxFuncOptions(-1)
        );
        //std::cout<<t.sizes()<<'\n';
        return t;
        //[bs, seq_len, voc_size]
    }
    torch::Tensor generate(torch::Tensor queries,torch::Tensor paths){
        //queries: [bs,1,dim]
        //paths: [bs,seq_len]
        //std::cout<<x1.sizes()<<"\n";
        //std::cout<<x2.sizes()<<"\n";
        //::cout<<msk.sizes()<<"\n";
        //std::cout<<msk<<'\n';
        //std::cout<<x3.sizes()<<"\n";
        return torch::nn::functional::log_softmax(
            linear(decoder(decoder_embedding_layer->forward(paths).permute({1, 0, 2}), encoder->forward(queries).permute({1, 0, 2})).permute({1, 0, 2})),
            torch::nn::functional::LogSoftmaxFuncOptions(-1)
        );
        //[bs, seq_len, voc_size]
    }
    torch::Tensor generateBranch(torch::Tensor queries,torch::Tensor paths, int topk){
        //queries: [bs,1,dim]
        //paths: [bs,seq_len]
        return std::get<1>(this->generate(queries, paths).index({torch::indexing::Slice(),-1,torch::indexing::Slice()}).view({queries.size(0),-1}).topk(topk,1));
        //[bs, voc_size]
    }
    torch::Tensor generatePath(torch::Tensor queries, int num_beams, int topk){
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
            return cur_path;
        }
        //[bs*topk,tree_height+1]
    }
};
TORCH_MODULE(TransformerModel);

class CustomDataset : public torch::data::datasets::Dataset<CustomDataset> {
    using Example = torch::data::Example<>;

    int d;
    int ntrain;
    int n_label;
    float* xt;
    idx_t* yt;

    public:
    CustomDataset(int d_, int ntrain_, int n_label_, float* xt_, idx_t* yt_):
    d(d_), ntrain(ntrain_),n_label(n_label_),xt(xt_),yt(yt_){}

    Example get(size_t index) {
        size_t data_index = index / n_label;
        auto tdata = torch::from_blob(xt+data_index*d, {1,d}, torch::kFloat);
        auto tlabel = torch::from_blob(yt + index, {1}, torch::kI64);
        return {tdata, tlabel};
    }

    torch::optional<size_t> size() const {
        return ntrain*n_label;
    }
};

class BaseModel{
public:
    int dim;
    int voc_size;
    int tgt_len;
    torch::jit::script::Module jitmodel;
    std::shared_ptr<TransformerModelImpl> model;
    virtual torch::Tensor generate(torch::Tensor queries,torch::Tensor paths) = 0;
    virtual void eval() = 0;
    torch::Tensor generatePath(torch::Tensor queries, int num_beams, int topk);
    BaseModel(int query_dim, int tgt_voc_size, int max_tgt_len);
};

class NativeModel : public BaseModel{
public:
    torch::Tensor generate(torch::Tensor queries,torch::Tensor paths);
    NativeModel(int query_dim, int tgt_voc_size, int max_tgt_len);
    void eval();
};

class JitModel : public BaseModel{
public:
    torch::Tensor generate(torch::Tensor queries,torch::Tensor paths);
    JitModel(int query_dim, int tgt_voc_size, int max_tgt_len);
    void eval();
};

struct BATLTree{
    idx_t ntotal;
    int bucket_num;
    int n_tree_branch;
    idx_t* counts;
    idx_t* bucket_order;
    idx_t* class_order;
    idx_t* card;
    idx_t* bucket2code;
    int tree_height;
    idx_t num_all_leaf;
    BATLTree(idx_t n, int n_bucktet, int n_branch, int init_method);


    void calc_from_bucket_order();
    void save(std::string fname);
    void load(std::string fname);
};

struct IndexBATL{
    int d;        ///< vector dimension
    idx_t ntotal; ///< total nb of indexed vectors
    MetricType metric;
    int n_label;
    int d_model;
    std::vector<int> encoder_mlp;
    int n_head;
    int n_layer;
    int n_tree_branch;
    int intermediate_size;
    int bucket_num;
    int R;

    int vector_size;
    idx_t ntrain;
    float* base;
    float* traindata;
    idx_t* trainlabel;

    int label_size;

    BATLTree** tree;
    std::shared_ptr<TransformerModelImpl>* model;
    BaseModel** models;

    torch::Device device;
    torch::Device cpu;

    int inited;
    IndexBATL(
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
            int R);
    
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels) const;
    
    void save(std::string path);

    void load(std::string path);

    void load_jit(std::string path);

    void run();
    
    void assign_train(idx_t n, float* x, idx_t* label);

    void train(int train_batch_size, int total_epoch, idx_t balance_batch_size, int balance_epoch_interval);

    void balance_update(idx_t balance_batch_size);

    void assign_base(idx_t n, float* x);

    float* get_xb();

    const float* get_xb() const;

    float* get_xt();

    const float* get_xt() const;

    idx_t* get_yt();

    const idx_t* get_yt() const;

};

}