from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import struct
import torch
from tqdm import tqdm

def iterate_minibatches(*tensors, batch_size=4096, shuffle=True, cycle=True, **kw):
    while True:
        yield from DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)
        if not cycle:
            break
def ivecs_read(fname):
    a = np.fromfile(fname, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy()

def fvecs_read(fname):
    return ivecs_read(fname).view('float32')

def fine_grain_rank(queries,candidate_ids,item_base,metric='l2',topk=20,device='cpu'):
    """
    queries: [bs,1,dim]
    candidate_ids: [bs,candidate_num]
    metric: l2 or ip
    """
    candidates=item_base[candidate_ids].to(device)
    #print(queries.device,candidate_ids.device,item_embedding.device)
    #print(queries.shape,candidate_ids.shape,item_embedding.shape)
    if metric=='l2':
        _,index=(((queries-candidates)**2).sum(-1)).topk(topk,dim=1,largest=False)
    elif metric=='ip':
        _,index=((queries*candidates).sum(-1)).topk(topk,dim=1,largest=True)
    else:
        pass
    return candidate_ids.gather(index=index,dim=1)

def update_learning_rate(t,optimizer=None, learning_rate_base=1e-3, warmup_steps=5000,
                            decay_rate=1./3, learning_rate_min=1e-5):
    """ Learning rate with linear warmup and exponential decay """
    lr = learning_rate_base * np.minimum(
        (t + 1.0) / warmup_steps,
        np.exp(decay_rate * ((warmup_steps - t - 1.0) / warmup_steps)),
    )
    lr = np.maximum(lr, learning_rate_min)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr

def k_center(vectors, k):
    vec_num = vectors.shape[0]
    k_centers_list = np.full(vec_num, 0)
    dist_list = np.full((2,vec_num),np.inf)
    # first center
    k_centers_list[0] = np.random.randint(0,vec_num)
    vectors_norm2 = (vectors**2).sum(-1)
    for i in tqdm(range(1,k)):
        v = k_centers_list[i-1]
        # compute distances with new center
        dist = vectors_norm2 + vectors_norm2[v] - 2 * np.matmul(vectors,vectors[v])
        dist_list[1,:] = dist
        min_dists = dist_list.min(0)
        # maintain the minimun distance for each point
        dist_list[0,:] = min_dists
        # select the new center
        new_center = min_dists.argmax()
        k_centers_list[i] = new_center
    return k_centers_list


def read_fbin(filename, start_idx=0, chunk_size=None):
    """ Read *.fbin file that contains float32 vectors
    Args:
        :param filename (str): path to *.fbin file
        :param start_idx (int): start reading vectors from this index
        :param chunk_size (int): number of vectors to read. 
                                 If None, read all vectors
    Returns:
        Array of float32 vectors (numpy.ndarray)
    """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else chunk_size
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.float32, 
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


def read_ibin(filename, start_idx=0, chunk_size=None):
    """ Read *.ibin file that contains int32 vectors
    Args:
        :param filename (str): path to *.ibin file
        :param start_idx (int): start reading vectors from this index
        :param chunk_size (int): number of vectors to read.
                                 If None, read all vectors
    Returns:
        Array of int32 vectors (numpy.ndarray)
    """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else chunk_size
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.int32, 
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)
