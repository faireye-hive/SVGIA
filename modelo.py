"""A small causal Transformer. Text and drawing tokens share one vocabulary."""
import torch
from torch import nn
from vetor import VOCAB

class Model(nn.Module):
    def __init__(self, dim=384, layers=5, heads=6, context=256):
        super().__init__(); self.config=dict(dim=dim,layers=layers,heads=heads,context=context)
        self.emb=nn.Embedding(len(VOCAB),dim); self.pos=nn.Embedding(context,dim)
        block=nn.TransformerEncoderLayer(dim,heads,dim*4,dropout=0.0,batch_first=True,norm_first=True,activation='gelu')
        self.net=nn.TransformerEncoder(block,layers,enable_nested_tensor=False); self.norm=nn.LayerNorm(dim)
        self.head=nn.Linear(dim,len(VOCAB),bias=False); self.head.weight=self.emb.weight
        # Small embedding scale keeps the tied output logits well behaved.
        nn.init.normal_(self.emb.weight,std=0.02); nn.init.normal_(self.pos.weight,std=0.02)
        for block in self.net.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
            for linear in (block.self_attn.out_proj,block.linear1,block.linear2):
                nn.init.xavier_uniform_(linear.weight); nn.init.zeros_(linear.bias)
    def forward(self,x):
        t=x.shape[1]; mask=torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.norm(self.net(self.emb(x)+self.pos(torch.arange(t,device=x.device)),mask=mask)))
