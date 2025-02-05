# from lib2to3.pgen2 import token
# from operator import index
from math import ceil
import os
import struct
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from lib.Transformer_Model import PytorchTransformerModel as TransformerModel
from lib.Tree_Model import Tree
from lib.utils import k_center
import numpy as np
import time
from tqdm import tqdm
from joblib import Parallel, delayed
import gc
import faiss
from lib.batl_filter import filter_and_rank
from multiprocessing import Process
import faiss.contrib.torch_utils

class Trm4Rec:
    def __init__(self,
                 item_num = 1000,
                 d_model = 24,
                 query_dim=128,
                 encoder_MLP=[1024,256],
                 nhead = 4,
                 device = 'cuda',
                 num_layers = 4,
                 k = 2,#k branch on each tree
                 bucket_to_path_file=None,
                 code_to_bucket_file=None,
                 item_to_bucket_file=None,
                 tree_has_generated=False,
                 bucket_num = 4096,
                 init_way='random',
                 metric='l2',
                 data=None,
                 max_iters=100,
                 feature_ratio=0.8,
                 parall=4,
                 intermediate_size=1024,
                 drop_out=0.1,
                 pos_encode_type='learnable',
                 R = 1,
                 optimizer = lambda params: torch.optim.Adam(params, lr=1e-4, amsgrad=True)
                 ):
        assert data.shape[0]==item_num
        self.item_num = item_num
        self.bucket_num = bucket_num
        self.device = device
        self.k = k#k branch on each tree
        self.item_embedding=data
        self.R = R
        self.opti=optimizer


        # if tree_has_generated:
        #         self.tree=Tree(construct=False,device=device) 
        #         self.tree.read_tree(bucket_to_path_file=bucket_to_path_file,code_to_bucket_file=code_to_bucket_file,item_to_bucket_file=item_to_bucket_file,k=k)
        # else:
        self.tree_list = [Tree(data=data,max_iters=max_iters,feature_ratio=feature_ratio,\
                    item_num=item_num,k=k,init_way=init_way,parall=parall,device=device,metric=metric,bucket_num=self.bucket_num,construct= not tree_has_generated) for _ in range(self.R)]
        self.tgt_voc_size = k
        self.max_tgt_len = self.tree_list[0].tree_height

        self.query_dim = query_dim
        self.encoder_MLP = encoder_MLP
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.intermediate_size = intermediate_size
        self.drop_out = drop_out
        self.pos_encode_type = pos_encode_type
        self.model_list = [TransformerModel(
                                        query_dim=self.query_dim,
                                        encoder_MLP=self.encoder_MLP,
                                        tgt_voc_size=self.tgt_voc_size,
                                        max_tgt_len=self.max_tgt_len, 
                                        d_model=self.d_model, 
                                        nhead=self.nhead, 
                                        num_layers=self.num_layers,
                                        intermediate_size=self.intermediate_size,
                                        drop_out=self.drop_out,
                                        pos_encode_type=self.pos_encode_type).to(self.device) for _ in range(self.R)]
        self.optimizer_list=[optimizer(model.parameters()) for model in self.model_list] 
        self.batch_num = 0


    def _save_ith(self, path, i):
        with open(f"{path}/{i}.bin","wb") as f:
            self.tree_list[i].bucket_order.numpy().tofile(f)

    def save_jit(self, path):
        if not os.path.exists(path):
            os.mkdir(path)
        processes = []
        for i in range(self.R):
            p = Process(target=self._save_ith, args=(path, i))
            processes.append(p)
            p.start()
        for i in range(self.R):
            script_module = torch.jit.script(self.model_list[i])
            script_module.save(f"{path}/{i}.jit.pt")
        for p in processes:
            p.join()

    def save_for_retrain(self, path):
        self.save(path)
        for i in range(self.R):
            np.save(f"{path}/{i}", self.tree_list[i].bucket_to_path.cpu().numpy())

    def load_for_retrain(self, path):
        for i in range(self.R):
            self.tree_list[i].bucket_to_path = torch.from_numpy(np.load(f"{path}/{i}.npy")).to(self.device)
        self.load(path)

    def save(self, path):
        if not os.path.exists(path):
            os.mkdir(path)
        processes = []
        for i in range(self.R):
            p = Process(target=self._save_ith, args=(path, i))
            processes.append(p)
            p.start()
        for i in range(self.R):
            torch.save(self.model_list[i], f"{path}/{i}.pth")
        for p in processes:
            p.join()


    def load(self, path):
        for i in range(self.R):
            bucket_order = np.fromfile(f"{path}/{i}.bin",dtype=np.int64)
            bucket_order = torch.from_numpy(bucket_order)
            # print("loaded",bucket_order.shape)
            self.tree_list[i].update_index(bucket_order)
            self.model_list[i] = torch.load(f"{path}/{i}.pth", map_location=self.device)
        self.optimizer_list=[torch.optim.Adam(model.parameters(), lr=1e-4, amsgrad=True) for model in self.model_list] 
        
            

    def get_loss(self, batch_x, batch_y,seq_len=None):
        """
        batch_x: [bs,1,dim]
        batch_y: [bs,1]
        """
        loss_list = []
        for r in range(self.R):
            seq_len=seq_len if seq_len else self.tree_list[r].tree_height
            temp_y=torch.full((batch_y.shape[0],seq_len+1),\
                        self.tgt_voc_size,dtype=torch.int64,device=self.device)
            batch_y_bucket = self.tree_list[r].bucket_order[batch_y.view(-1)]
            temp_y[:,1:]=self.tree_list[r].bucket_to_path[batch_y_bucket][:,:seq_len]
            log_prob = self.model_list[r](batch_x.to(self.device),temp_y[:,:-1])#[bs,seq_len,tgt_voc_size]
            loss_list.append(-((log_prob.gather(index=temp_y[:,1:].view(batch_x.shape[0],\
                              seq_len,1),dim=2)).sum(1).mean()))
        return loss_list
    
    def update_models(self,batch_x,batch_y):
        """
        batch_x: [bs,embed_dim]
        batch_y: [bs,gt_num]
        """
        loss_list=[]
        for optimizer,loss in zip(self.optimizer_list,self.get_loss(batch_x,batch_y)):
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            #self.update_learning_rate(self.batch_num,optimizer)
            loss_list.append(loss.item())
        self.batch_num+=1
        return sum(loss_list)/len(loss_list)

    def predict(self,test_queries,item_embedding,topm,topk,metric,retrieve_batch_size,rank_batch_size=40,num_beams=100,norms=None,mf=2,test=False,use_faiss=False):
        #bucekt_num is number of the searched buckets at each partition
        assert test_queries.shape[0]%rank_batch_size==0
        for model in self.model_list:
            model.eval()
        num_batch=math.ceil(1.0*test_queries.shape[0]/retrieve_batch_size)
        # dim = item_embedding.shape[-1]
        dim = item_embedding.shape[-1]
        retrieve_time = time.time()
        # filter_time = 0
        # rerank_time = 0
        output = -1* np.ones([test_queries.shape[0],topk],dtype=np.int64)
        dist = np.empty([test_queries.shape[0],topk],dtype=np.float32)
        top_buckets_list = []
        for btN in range(num_batch):
            top_buckets=[None for _ in range(self.R)]
            batch_x = test_queries[btN*retrieve_batch_size:(btN+1)*retrieve_batch_size].to(self.device)
            with torch.no_grad():
                for r,model in enumerate(self.model_list):
                    # print(r)
                    cur_path=self.generatePath(batch_x,r,num_beams=num_beams,topk=topm)
                    top_buckets[r] = self.getAllBucket(cur_path[:,1:].view(batch_x.shape[0],topm,-1),r).cpu().numpy()
            top_buckets = np.transpose(np.array(top_buckets),(1,0,2))#shape is [R,batch_size,topk]->[batch_sze,R,topk]
            top_buckets_list.append(top_buckets)
        top_buckets = np.concatenate(top_buckets_list, axis=0)
        retrieve_time = time.time() - retrieve_time
        if use_faiss:
            # x_v = faiss.Float32Vector()
            # faiss.copy_array_to_vector(test_queries.numpy().reshape(-1),x_v)
            # self.faiss_index.nprobe = topm
            # assign_v = faiss.Int64Vector()
            # faiss.copy_array_to_vector(top_buckets.reshape(-1),assign_v)
            # D = np.empty((test_queries.shape[0], topk), dtype=np.float32)
            # D_v = faiss.Float32Vector()
            C = torch.zeros((test_queries.shape[0], topm), dtype=torch.float32)
            # C_v = faiss.Float32Vector()
            # faiss.copy_array_to_vector(C.reshape(-1),C_v)
            # faiss.copy_array_to_vector(D.reshape(-1),D_v)
            # I = np.empty((test_queries.shape[0], topk), dtype=np.int64)
            # I_v = faiss.Int64Vector()
            # faiss.copy_array_to_vector(I.reshape(-1),I_v)
            # self.faiss_index.search_preassigned(test_queries.shape[0],x_v.data(),topk,assign_v.data(),C_v.data(),D_v.data(),I_v.data(),False)
            st = time.time()
            self.faiss_index.nprobe = topm
            D, I = self.faiss_index.search_preassigned(test_queries.squeeze(1) ,topk, torch.from_numpy(top_buckets.reshape((test_queries.shape[0], topm))), C) #  
            tm = time.time()-st
            if test:
                return I.cpu().numpy().reshape(-1,topk), retrieve_time, tm
            return I.cpu().numpy().reshape(-1,topk)
        inv_lookup = []
        counts = []
        for r in range(self.R):
            inv_lookup.append(self.tree_list[r].class_order)
            counts.append(self.tree_list[r].counts)
        inv_lookup = np.ascontiguousarray(np.stack(inv_lookup, axis=0), dtype=np.int64)
        counts = np.ascontiguousarray(np.stack(counts, axis=0), dtype=np.int64)
        st = time.time()
        filter_and_rank(top_buckets.reshape(-1),self.item_embedding, test_queries.numpy().reshape(-1,dim), counts, inv_lookup, topm, topk, dist, output, rank_batch_size, mf)
        tm = time.time()-st
        if test:
            return output,retrieve_time, tm
        return output

    def predict_acc(self,test_queries,item_embedding,topm,topk,metric,retrieve_batch_size,rank_batch_size=40,num_beams=100,norms=None,mf=2,test=False,use_faiss=False):
        #bucekt_num is number of the searched buckets at each partition
        assert test_queries.shape[0]%rank_batch_size==0
        for model in self.model_list:
            model.eval()
        num_batch=math.ceil(1.0*test_queries.shape[0]/retrieve_batch_size)
        # dim = item_embedding.shape[-1]
        dim = item_embedding.shape[-1]
        # retrieve_time = 0
        # filter_time = 0
        # rerank_time = 0
        output = -1* np.ones([test_queries.shape[0],topk],dtype=np.int64)
        dist = np.empty([test_queries.shape[0],topk],dtype=np.float32)
        top_buckets_list = []
        for btN in range(num_batch):
            top_buckets=[None for _ in range(self.R)]
            batch_x = test_queries[btN*retrieve_batch_size:(btN+1)*retrieve_batch_size].to(self.device)
            with torch.no_grad():
                for r,model in enumerate(self.model_list):
                    # print(r)
                    cur_path=self.generatePath(batch_x,r,num_beams=num_beams,topk=topm)
                    top_buckets[r] = self.getAllBucket(cur_path[:,1:].view(batch_x.shape[0],topm,-1),r).cpu().numpy()
            top_buckets = np.transpose(np.array(top_buckets),(1,0,2))#shape is [R,batch_size,topk]->[batch_sze,R,topk]
            top_buckets_list.append(top_buckets)
        top_buckets = np.concatenate(top_buckets_list, axis=0)
        top_buckets = top_buckets.reshape(top_buckets.shape[0], -1)
        return top_buckets
        real_bucket = self.tree_list[0].bucket_order[np.arange(0,test_queries.shape[0])]
        # print(top_buckets.shape, real_bucket.shape)
        # print(real_bucket)
        t = 0
        for r,g in zip(top_buckets,real_bucket):
            # print(r,g.item())
            # break
            # print(r,g)
            res = len(set(r).intersection(set([g.item()])))
            t+=res
        
        return t
 
    def generatePath(self, batch_query,r, num_beams=100,topk=1):
        #batch_query [bs,1,dim]
        batch_size,_,emb_dim=batch_query.shape
        batch_query=batch_query.to(self.device).\
            repeat(1,num_beams,1).view(batch_size*num_beams,1,emb_dim)
        cur_path=torch.full((batch_size*num_beams,1),\
            self.tgt_voc_size,dtype=torch.int64,device=self.device)
        index_base=torch.arange(batch_size,device=self.device).view(-1,1)*num_beams
        pred_scores=torch.full((batch_size,num_beams),-1e9,device=self.device,dtype=torch.float32)
        pred_scores[:,0]=0
        for i in range(1,self.max_tgt_len+1):
            temp_result = self.model_list[r].generate(batch_query,cur_path)
            cur_log_prob = (temp_result[:,-1,:]\
                        +pred_scores.view(-1,1)).view(batch_size,num_beams*self.tgt_voc_size)
            if i < self.max_tgt_len:
                pred_scores[:,:],indices=cur_log_prob.topk(num_beams,largest=True,dim=1)
            else:
                _,indices=cur_log_prob.topk(topk,largest=True,dim=1)
            beam_ids=torch.div(indices,self.tgt_voc_size,rounding_mode='trunc')+index_base
            cur_path=torch.cat((cur_path[beam_ids.view(-1)],(indices%self.tgt_voc_size).view(-1,1)),dim=1)
        return cur_path#[batch_size*topk,tree_height+1]
    
    def getAllBucket(self, all_pred, r):
        batch_size, topk, _ =all_pred.shape
        bucket_id = (all_pred * self.tree_list[r].card).sum(-1).view(batch_size,topk)
        return bucket_id

    def generateBranch(self, batch_query, cur_path, r, topk=1):
        batch_size,_,emb_dim = batch_query.shape
        _, cur_len = cur_path.shape
        batch_query = batch_query.to(self.device).view(batch_size,1,emb_dim)
        cur_path = cur_path.to(self.device)
        temp_result = self.model_list[r].generate(batch_query,cur_path)
        cur_log_prob = temp_result[:,-1,:].view(batch_size, self.tgt_voc_size)
        _,indices=cur_log_prob.topk(topk,largest=True,dim=1)
        return indices
    

    def balance_update(self,item_embedding,batch_size=400,alpha=1):
        item_num, emb_dim = item_embedding.shape
        for model in self.model_list:
            model.eval()
        nb = math.ceil(1.0*item_embedding.shape[0]/batch_size)
        item_ids=np.arange(item_num)
        with torch.no_grad():
            for r in range(self.R):
                cur_path=torch.full((item_num,self.max_tgt_len),\
                    self.tgt_voc_size,dtype=torch.int64)
                item_to_code = torch.full((item_num,),0,dtype=torch.int64)
                for l in range(1, self.max_tgt_len+1):
                    np.random.shuffle(item_ids)
                    cur_bucket_counts = torch.zeros(self.k ** l,dtype=torch.int32)
                    max_bucket_counts = math.ceil(item_num / (self.k ** l)) * alpha
                    item_to_code = item_to_code * self.k
                    for i in tqdm(range(nb)):
                        batch_item_ids = item_ids[i*batch_size:(i+1)*batch_size]
                        batch_query = item_embedding[batch_item_ids].unsqueeze(1)
                        batch_cur_path = cur_path[batch_item_ids,:l]
                        batch_indices = self.generateBranch(batch_query, batch_cur_path,r, topk=self.k).cpu()
                        bucket_id = (item_to_code[batch_item_ids].view(-1,1) + batch_indices).view(-1)
                        index = (cur_bucket_counts[bucket_id].view(batch_query.shape[0],self.k) >= max_bucket_counts).int().argmin(dim=-1).view(-1,1)
                        if l < self.max_tgt_len:
                            cur_path[batch_item_ids,l] = batch_indices.gather(dim=-1, index=index).view(-1)
                        bucket_id = bucket_id.view(batch_query.shape[0],self.k).gather(dim=-1,index=index).view(-1)
                        item_to_code[batch_item_ids] = bucket_id
                        bucket_id, bucket_id_counts = torch.unique(bucket_id,sorted=False, return_counts=True)
                        cur_bucket_counts[bucket_id] += bucket_id_counts
                self.tree_list[r].update_index(item_to_code.cpu(),cur_bucket_counts.cpu())
        for model in self.model_list:
            model.train()
        self.batch_num = 0
        
    def getAllLeaf(self,all_pred):
        """
        all pred: [batch_size,topk,seq_len], have eliminated the starting symbol
        translate Decimal into tree_num-ary, i.e. find the result on each tree
        """
        leaf_num_of_sub_tree=self.k**(self.tree.tree_height-all_pred.shape[-1])
        leaf_start_id = (all_pred * self.tree.card[:all_pred.shape[-1]]).sum(-1).view(-1)
        #assert (leaf_start_id%leaf_num_of_sub_tree).sum()==0
        return (self.tree.code_to_bucket.view(-1,leaf_num_of_sub_tree)\
            [torch.div(leaf_start_id,leaf_num_of_sub_tree,rounding_mode='trunc')]).view(all_pred.shape[0],-1)

    def select_train_query_gz(self, vector_base, num_selected, stop_layer=1, bs=1000, num_beams=100):
        assert stop_layer <= self.max_tgt_len
        indicies = []
        for i in tqdm(range(self.bucket_num)):
            bucket_index = self.tree_list[0].class_order[self.tree_list[0].counts[i]:self.tree_list[0].counts[i+1]]
            bucket_vec = vector_base[bucket_index]
            index = k_center(bucket_vec, math.ceil(bucket_vec.shape[0] / vector_base.shape[0] * num_selected))
            selected_index = bucket_index[index]
            indicies.append(selected_index)
        indicies = torch.cat(indicies,dim=0)
        print(indicies.shape)
        indicies = torch.tensor(np.random.choice(indicies,size=(num_selected,),replace=False))
        return indicies
    
    def select_train_query_mc(self, vector_base, bucket, num_selected, stop_layer=3, bs=1000):
        assert stop_layer <= self.max_tgt_len
        for model in self.model_list:
            model.eval()
        num_batch=math.ceil(1.0*vector_base.shape[0] / bs)
        emb_dim=vector_base.shape[-1]
        prob_list = []
        with torch.no_grad():
            for btN in range(num_batch):
                batch_query = vector_base[btN*bs:(btN+1)*bs].unsqueeze(1)
                batch_size,_,emb_dim=batch_query.shape
                batch_query=batch_query.to(self.device)

                start_token = torch.full((batch_size,1),\
                        self.tgt_voc_size,dtype=torch.int64,device=self.device)
                bucket_path = self.tree_list[0].bucket_to_path[bucket][:stop_layer].repeat(batch_size,1).to(self.device)
                bucket_path = torch.cat([start_token,bucket_path],dim=1)

                temp_result = self.model_list[0].generate(batch_query,bucket_path[:,:-1])
                pred_scores = temp_result.gather(index=bucket_path[:,1:].unsqueeze(2),dim=-1).squeeze(-1)
                p = pred_scores.sum(-1)
                prob_list.append(p)
            prob_list = torch.cat(prob_list,dim=0)
            prob,indices = prob_list.topk(num_selected,largest=True)
        for model in self.model_list:
            model.train()
        return prob.cpu(),indices.cpu()
    
    def select_train_query_lmc(self, vector_base, bucket, num_selected, bs=1000):
        for model in self.model_list:
            model.eval()
        num_batch=math.ceil(1.0*vector_base.shape[0] / bs)
        emb_dim=vector_base.shape[-1]
        prob_list = []
        with torch.no_grad():
            for btN in range(num_batch):
                batch_query = vector_base[btN*bs:(btN+1)*bs].unsqueeze(1)
                batch_size,_,emb_dim=batch_query.shape
                batch_query=batch_query.to(self.device)

                start_token = torch.full((batch_size,1),\
                        self.tgt_voc_size,dtype=torch.int64,device=self.device)
                bucket_path = self.tree_list[0].bucket_to_path[bucket][:].repeat(batch_size,1).to(self.device)
                bucket_path = torch.cat([start_token,bucket_path],dim=1)

                temp_result = self.model_list[0].generate(batch_query,bucket_path[:,:])
                bucket_path = torch.cat([bucket_path,temp_result[:,-1,:].argmax(-1).unsqueeze(1)],dim=-1)

                pred_scores = temp_result.gather(index=bucket_path[:,1:].unsqueeze(2),dim=-1).squeeze(-1)
                p = pred_scores.sum(-1)
                prob_list.append(p)
            prob_list = torch.cat(prob_list,dim=0)
            prob,indices = prob_list.topk(num_selected,largest=True)
        for model in self.model_list:
            model.train()
        return prob.cpu(),indices.cpu()
    
    def select_train_query_cs(self, vector_base, bucket, num_selected, stop_layer=3, bs=1000,sample_base=80):
        assert stop_layer <= self.max_tgt_len
        for model in self.model_list:
            model.eval()
        num_batch=math.ceil(1.0*vector_base.shape[0] / bs)
        emb_dim=vector_base.shape[-1]
        prob_list = []
        with torch.no_grad():
            for btN in range(num_batch):
                batch_query = vector_base[btN*bs:(btN+1)*bs].unsqueeze(1)
                batch_size,_,emb_dim=batch_query.shape
                batch_query=batch_query.to(self.device)

                start_token = torch.full((batch_size,1),\
                        self.tgt_voc_size,dtype=torch.int64,device=self.device)
                bucket_path = self.tree_list[0].bucket_to_path[bucket].repeat(batch_size,1).to(self.device)
                bucket_path = torch.cat([start_token,bucket_path],dim=1)

                temp_result = self.model_list[0].generate(batch_query,bucket_path[:,:-1])
                pred_scores = temp_result.gather(index=bucket_path[:,1:].unsqueeze(2),dim=-1).squeeze(-1)
                p = pred_scores.sum(-1)
                prob_list.append(p)
            prob_list = torch.cat(prob_list,dim=0)
            prob,indices = prob_list.topk(sample_base,largest=True)
        prob = np.e**prob.cpu()
        uniform_prob = prob.numpy()/prob.numpy().sum()
        #print(uniform_prob)
        sample_index = np.random.choice(np.arange(sample_base),size=num_selected,replace=False,p=uniform_prob)
        for model in self.model_list:
            model.train()
        return prob[sample_index],indices[sample_index].cpu()
    
    def select_train_query_gd(self, query_index, iter_times=5, bs=1000, lr=1e-4):
        vector_base = self.item_embedding[query_index]
        num_batch=math.ceil(1.0*vector_base.shape[0] / bs)
        emb_dim = vector_base.shape[-1]
        x_list = []
        for btN in range(num_batch):
            batch_query = vector_base[btN*bs:(btN+1)*bs].unsqueeze(1)
            batch_x = torch.clone(batch_query)
            batch_x.requires_grad=True
            x_list.append(batch_x)
        all_loss_list = []
        for i in tqdm(range(iter_times)):
            loss_list = []
            for btN in range(num_batch):
                optimizer = torch.optim.Adam([x_list[btN]],lr=lr)
                batch_x = x_list[btN]
                batch_y = query_index[btN*bs:(btN+1)*bs]
                loss = self.get_loss(batch_x,batch_y)[0]
                loss_list.append(loss.item())
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            all_loss_list.append(np.mean(loss_list))
        print(all_loss_list)
        return x_list

    def select_train_query_cl(self, vector_base, num_selected, stop_layer=1, bs=1000, num_beams=100):
        assert stop_layer <= self.max_tgt_len
        for model in self.model_list:
            model.eval()
        num_batch=math.ceil(1.0*vector_base.shape[0] / bs)
        emb_dim=vector_base.shape[-1]
        prob_list = []
        with torch.no_grad():
            for btN in range(num_batch):
                batch_query = vector_base[btN*bs:(btN+1)*bs].unsqueeze(1)
                batch_size,_,emb_dim=batch_query.shape
                batch_query=batch_query.to(self.device).\
                    repeat(1,num_beams,1).view(batch_size*num_beams,1,emb_dim)
                cur_path=torch.full((batch_size*num_beams,1),\
                    self.tgt_voc_size,dtype=torch.int64,device=self.device)
                index_base=torch.arange(batch_size,device=self.device).view(-1,1)*num_beams
                pred_scores=torch.full((batch_size,num_beams),-1e9,device=self.device,dtype=torch.float32)
                pred_scores[:,0]=0
                for i in range(1, stop_layer+1):
                    temp_result = self.model_list[0].generate(batch_query,cur_path)
                    #print(temp_result[:,-1,:])
                    #print(batch_query.shape,cur_path.shape,temp_result.shape)
                    cur_log_prob = (temp_result[:,-1,:]\
                                +pred_scores.view(-1,1)).view(batch_size,num_beams*self.tgt_voc_size)
                    if i < stop_layer:
                        pred_scores[:,:],indices=cur_log_prob.topk(num_beams,largest=True,dim=1)
                    else:
                        p,indices=cur_log_prob.topk(1,largest=True,dim=1)
                        prob_list.append(p)
                    beam_ids=torch.div(indices,self.tgt_voc_size,rounding_mode='trunc')+index_base
                    cur_path=torch.cat((cur_path[beam_ids.view(-1)],(indices%self.tgt_voc_size).view(-1,1)),dim=1)
            prob_list = torch.cat(prob_list,dim=0).squeeze(1)
            _,indices = prob_list.topk(num_selected,largest=False)
        for model in self.model_list:
            model.train()
        return indices.cpu()
    
    def build_faiss_index(self):
        dim, measure = self.item_embedding.shape[-1],faiss.METRIC_L2
        nlist = self.bucket_num
        quantizier = faiss.IndexFlatL2(dim)
        self.faiss_index = faiss.IndexIVFFlat(quantizier, dim, nlist, measure)
        self.faiss_index.is_trained = True
        precomputed_idx = self.tree_list[0].bucket_order.numpy()
        x_v = faiss.Float32Vector()
        faiss.copy_array_to_vector(self.item_embedding.numpy().reshape(-1),x_v)
        xids = np.arange(self.item_num)
        xids_v = faiss.Int64Vector()
        faiss.copy_array_to_vector(xids.reshape(-1),xids_v)
        pre_v = faiss.Int64Vector()
        faiss.copy_array_to_vector(precomputed_idx.reshape(-1),pre_v)
        self.faiss_index.add_core(self.item_embedding.shape[0],x_v.data(),xids_v.data(),pre_v.data())
        self.faiss_index.parallel_mode = 2


    

