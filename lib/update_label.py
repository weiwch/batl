import torch
from torch.utils.data import DataLoader, TensorDataset
from math import ceil
class UpdateLabel(object):
    def __init__(self,queries,items,genereator_list,candidate_num=100,\
                metric='l2',beam_size=100,labels=None,device='cuda'):
        self.queries=queries
        self.items=items
        self.generator_list=genereator_list
        self.candidate_num=candidate_num
        self.metric=metric#'l2','cosine','ip'
        self.labels=labels
        self.device=device

    def generate_training_batches(self,batch_size,beam_size=100,num_works=4):
        tensor_train_instances=TensorDataset(self.queries,self.labels)
        train_loader=DataLoader(dataset=tensor_train_instances,\
            batch_size=batch_size,shuffle=True,num_workers=num_works)
        while True:
            yield from train_loader










