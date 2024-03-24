import torch
import math
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F
class EmbeddingLayer(nn.Module):
    def __init__(self, voc_size=4,embed_dim=96, max_seq_len = 10,\
                pos_encode_type='learnable',
                drop_out=0.1):
        super(EmbeddingLayer,self).__init__()
        # create constant 'pe' matrix with values dependant on 
        # pos and i
        #self.embed_dim=embed_dim
        self.dropout=nn.Dropout(p=drop_out)
        #idx=voc_size is 'start', idx=voc_size+1 is padding
        self.voc_emb=nn.Embedding(voc_size+2,embed_dim,padding_idx=voc_size+1)
        pe = torch.zeros((max_seq_len, embed_dim),dtype=torch.float32)
        for pos in range(max_seq_len):
            for i in range(0, embed_dim, 2):
                pe[pos, i] = \
                math.sin(pos / (10000 ** ((2.0 * i)/embed_dim)))
                pe[pos, i + 1] = \
                math.cos(pos / (10000 ** ((2.0 * (i + 1))/embed_dim)))
        if pos_encode_type=='hard':
            self.position_encoder=nn.Embedding.from_pretrained(pe,freeze=True)
        elif pos_encode_type=='learnable':
            self.position_encoder=nn.Embedding.from_pretrained(pe,freeze=False)
        else:
            pass
        self.layer_norm=nn.LayerNorm(embed_dim)
    def forward(self, seq):
        # seq [bs,seq_len]
        # return [bs,seq_len,emb_dim]
        return self.dropout(self.layer_norm(self.voc_emb(seq)+self.position_encoder.weight[:seq.shape[1]]))

class Encoder(nn.Module):
    def __init__(self,input_dim=128,hidden_layers=[1024,256]):
        super(Encoder,self).__init__()
        module_dict=OrderedDict()
        if hidden_layers and len(hidden_layers)>0:
            module_dict['input']=nn.Linear(input_dim,hidden_layers[0])
            self.init_weights(module_dict['input'])
            if len(hidden_layers)>1:
                module_dict['activate_input']=nn.LeakyReLU()
            for i,num in enumerate(hidden_layers[1:]):
                module_dict['linear_{}'.format(i+1)]=nn.Linear(hidden_layers[i],num)
                self.init_weights(module_dict['linear_{}'.format(i+1)])
                if i<len(hidden_layers)-2:
                    module_dict['activate_linear_{}'.format(i+1)]=nn.LeakyReLU()
        self.sequential_net=nn.Sequential(module_dict)
    def init_weights(self,m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)
        else:
            assert False
    def forward(self,queries):
        """
        queries: [bs,1,dim]
        """
        return self.sequential_net(queries)


class PytorchTransformerModel(nn.Module):
    def __init__(self,
                 query_dim=128,
                 tgt_voc_size = 4,
                 max_tgt_len = 15,
                 d_model = 256,
                 encoder_MLP=[1024,256],
                 nhead = 4,
                 num_layers = 6,
                 pos_encode_type='learnable',
                 drop_out=0.1,
                 intermediate_size=1024,
                 ):
        super(PytorchTransformerModel,self).__init__()
        if len(encoder_MLP)>0:
            assert d_model==encoder_MLP[-1]
        else:
            query_dim==d_model
        self.tgt_voc_size=tgt_voc_size

        self.decoder_embedding_layer=EmbeddingLayer(\
                voc_size=tgt_voc_size,\
                embed_dim=d_model,\
                max_seq_len = max_tgt_len,\
                pos_encode_type=pos_encode_type,
                drop_out=drop_out)
        self.encoder = torch.nn.ModuleList()
        for _ in range(2):
            self.encoder.append(Encoder(input_dim=query_dim,hidden_layers=encoder_MLP))
        self.decoder=nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
            d_model=d_model,\
            nhead=nhead,\
            dim_feedforward=intermediate_size,
            dropout=drop_out
            ),\
            num_layers=num_layers)
        self.linear=nn.Linear(d_model,tgt_voc_size)
        self.register_buffer('tgt_mask',\
            torch.nn.Transformer().generate_square_subsequent_mask(max_tgt_len))
    def forward(self,queries,paths,enc_id = 1):
        """
        queries: [bs,1,dim]
        paths: [bs, seq_len] 
        """
        return F.log_softmax(self.linear(self.decoder(\
                 self.decoder_embedding_layer(paths).permute((1, 0, 2)),\
                 self.encoder[enc_id](queries).permute((1, 0, 2)),\
                 tgt_mask=self.tgt_mask[:paths.shape[1],:paths.shape[1]]).permute((1, 0, 2))),dim=-1)#[bs,seq_len,tgt_voc_size]
    @torch.jit.export
    def generate(self,queries,paths,enc_id = 1):
        """
        queries: [bs,1,dim]
        paths: [bs, current_len] 
        """
        
        with torch.no_grad():
            return F.log_softmax(self.linear(self.decoder(\
                            self.decoder_embedding_layer(paths).permute((1, 0, 2)),\
                            self.encoder[enc_id](queries).permute((1, 0, 2))).permute((1, 0, 2))),dim=-1)#[bs,cur_len,tgt_voc_size]
    