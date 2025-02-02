import enum
from operator import itemgetter
import torch
import torch.nn as nn
import math
import random
import numpy as np
from lib.KmeansTree import ConstructKmeansTree
import faiss
from tqdm import tqdm

class Tree:
    def __init__(self,data=None,max_iters=100,feature_ratio=1.0,item_num=1000, k=2,init_way='random',construct=True,parall=4,full_path=True,\
            device='cuda',metric='l2',bucket_num=4096):
        self.item_num = item_num
        self.bucket_num = bucket_num
        self.k = k
        self.device=device
        self.metric=metric
        self.tree_height = math.ceil((math.log(bucket_num,k)))
        self.card = torch.zeros(self.tree_height,dtype=torch.int64).to(device)
        self.max_iters = max_iters
        self.feature_ratio = feature_ratio
        self.parall = parall
        for i in range(self.tree_height):
            self.card[i] = self.k ** (self.tree_height - i - 1)# recover to the code
        if not construct:
            return
        if construct and full_path:
            self.init_bucket(init_way=init_way,data=data)

    def update_index(self, bucket_order, counts = None):
        # print(self.bucket_order[:20])
        self.bucket_order = bucket_order
        # print(self.bucket_order[:20])
        if counts is None:
            self.counts = torch.bincount(bucket_order, minlength = self.bucket_num)
           # print(self.counts.shape,"2!!!")
        else:
            # print(counts.shape,"3!!!")
            self.counts = counts
        # print(self.counts.shape,"!!!")
        self.counts = torch.cumsum(self.counts,dim=-1)
        self.class_order = np.argsort(self.bucket_order)

    def init_bucket(self,init_way='embkm',data=None):
        if init_way == 'random':
            bucket_order = torch.from_numpy(np.random.randint(0,self.bucket_num,self.item_num)).long()
            self.update_index(bucket_order)
            self.tree_height = math.ceil(math.log(self.bucket_num,self.k))
            self.card = torch.zeros(self.tree_height,dtype=torch.int64)
            for i in range(self.tree_height):
                self.card[i] = self.k ** (self.tree_height - i - 1)# recover to the code
            self.card = self.card.to(self.device)
            bucket_to_path_mat=torch.full((self.bucket_num,self.tree_height),-1,dtype=torch.int64)
            for i in range(self.bucket_num):
                t = i
                for j in range(self.tree_height):
                    bucket_to_path_mat[i][self.tree_height-j-1] = t % self.k
                    t = t / self.k
            self.bucket_to_path = bucket_to_path_mat.to(self.device)

        elif init_way.lower()=='datakm' or init_way.lower()=='embkm':
            
            quantizer = faiss.IndexFlat(data.shape[1]) 
            kmeans = faiss.IndexIVFFlat(quantizer, data.shape[1], self.bucket_num)
            kmeans.verbose = True
            kmeans.cp.niter = 10
            import time 
            st = time.time()
            kmeans.train(data)
            print("kmeans time : {}".format(time.time() - st))
            st = time.time()
            centroids_data = np.empty((self.bucket_num, data.shape[1]), dtype=np.float32)
            kmeans.quantizer.reconstruct_n(0, self.bucket_num, centroids_data)
            centroids_data = torch.from_numpy(centroids_data) # bucket id to center of bucket
            print("reconstruct_n time : ", time.time() - st)
            st = time.time()
            _, data_bucket_id = kmeans.quantizer.search(data,1)
            print("search time : {}", time.time() - st)
            print('kmeans done!')
            # print(data_bucket_id.shape, data_bucket_id)
            self.bucket_order = data_bucket_id.view(-1).numpy()
            self.construct_tree(centroids_data=centroids_data,max_iters=self.max_iters,feature_ratio=self.feature_ratio,parall=self.parall)

    def construct_tree(self, centroids_data=None,max_iters=100,feature_ratio=1.0,parall=4):
        self.tree_height = math.ceil(math.log(self.bucket_num,self.k))#root node is rooted on layer zero, the leaf lyaer id
        num_all_leaf_code = self.k ** self.tree_height#the number of leaf node
        bucket_to_code = torch.zeros((num_all_leaf_code,),dtype=torch.int64)
        self.bucket_to_path = {bucket_id:[] for bucket_id in range(self.bucket_num)}
        print('start to construct')
        assert centroids_data is not None
        
        assert centroids_data.shape[0]==self.bucket_num
        constructer=ConstructKmeansTree(parall=parall)
        #print(num_all_leaf_code)
        if centroids_data.shape[0]<=num_all_leaf_code:
            index=torch.cat([torch.arange(self.bucket_num),\
                torch.randint(low=0,high=self.bucket_num,size=(num_all_leaf_code-self.bucket_num,))],dim=0)
            index[:]=index[torch.randperm(index.nelement())]
            assert len(index)==num_all_leaf_code
            #data=None,k=4,max_iters=100
            #print('start to construct')
            bucket_ids,leaf_node_codes=constructer.train(centroids_data[index],self.k,max_iters=max_iters,feature_ratio=feature_ratio,metric=self.metric)
            start_code,end_code=leaf_node_codes.min().item(),leaf_node_codes.max().item()
            assert start_code==(self.k**self.tree_height-1)/(self.k-1) and end_code==(self.k**(self.tree_height+1)-1)/(self.k-1)-1
            #print(len(index),len(bucket_ids),len(leaf_node_codes))
            for i,j,code in zip(range(len(index)),bucket_ids,leaf_node_codes):
                assert i==j.item()
                real_bucket_id=index[i].item()                    
                reverse_path,tc=[],code.item()
                assert tc>=start_code and tc<=end_code
                for _ in range(self.tree_height):
                    reverse_path.append((tc-1)%self.k)
                    tc=(tc-1)//self.k
                self.bucket_to_path[code.item()-start_code].append(torch.LongTensor(reverse_path[::-1]))
                bucket_to_code[real_bucket_id] = code.item()-start_code

        bucket_order = bucket_to_code[self.bucket_order]

        self.update_index(bucket_order)

        self.card = torch.zeros(self.tree_height,dtype=torch.int64)
        for i in range(self.tree_height):
            self.card[i] = self.k ** (self.tree_height - i - 1)# recover to the code
        self.card = self.card.to(self.device)
        bucket_to_path_mat=torch.full((self.bucket_num,self.tree_height),-1,dtype=torch.int64)
        for bucket_id,paths in self.bucket_to_path.items():
            assert len(paths)>0
            bucket_to_path_mat[bucket_id]=paths[0]
        self.bucket_to_path = bucket_to_path_mat.to(self.device)
        
    def label_to_path(self, batch_y):
        """
        batch_y is[bs,1], it contains item ids
        given the item idd, obtain the path sequence
        """
        #print(self.bucket_to_path1[batch_y].shape)
        #return torch.LongTensor(self.bucket_to_path[batch_y].numpy())
        # return  torch.cat([random.sample(self.bucket_to_path[label],1)[0] \
        #     for label in batch_y.view(-1).numpy()],dim=-1).view(len(batch_y),1,self.tree_height)
        return  torch.cat([self.bucket_to_path[label][0] \
            for label in batch_y.view(-1).numpy()],dim=-1).view(len(batch_y),1,self.tree_height)
