"""A small causal Transformer. Text and drawing tokens share one vocabulary."""
import torch
from torch import nn
import torch.nn.functional as F
from svgia.vector.vetor import VOCAB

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
        # TransformerEncoderLayer's fused path assumes Linear.weight is a Tensor;
        # dynamic INT8 Linear exposes it as a packed-parameter accessor instead.
        if any(isinstance(layer.linear1, torch.ao.nn.quantized.dynamic.Linear) for layer in self.net.layers):
            h=self.emb(x)+self.pos(torch.arange(t,device=x.device))
            for layer in self.net.layers:
                z=layer.norm1(h)
                attended=layer.self_attn(z,z,z,attn_mask=mask,need_weights=False)[0]
                h=h+layer.dropout1(attended)
                h=h+layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(h))))))
            return self.head(self.norm(h))
        return self.head(self.norm(self.net(self.emb(x)+self.pos(torch.arange(t,device=x.device)),mask=mask)))

    def forward_with_cache(self, x, cache=None):
        """Incremental causal inference; cache stores per-layer projected K/V tensors.

        Existing parameter names and shapes are unchanged, so float checkpoints
        remain strictly loadable. A populated cache accepts exactly one token.
        """
        if x.ndim != 2 or x.shape[1] < 1:
            raise ValueError('entrada deve ter formato [batch, tokens]')
        if cache is not None and x.shape[1] != 1:
            raise ValueError('cache populado aceita um token por chamada')
        if cache is not None and len(cache) != len(self.net.layers):
            raise ValueError('cache incompatível com a quantidade de camadas')
        past = 0 if cache is None else cache[0][0].shape[2]
        end = past + x.shape[1]
        if end > self.config['context']:
            raise ValueError('limite de contexto atingido')
        h = self.emb(x) + self.pos(torch.arange(past, end, device=x.device))
        updated = []
        for i, layer in enumerate(self.net.layers):
            residual = h
            z = layer.norm1(h)
            attn = layer.self_attn
            q_w, k_w, v_w = attn.in_proj_weight.chunk(3, dim=0)
            if attn.in_proj_bias is None:
                q_b = k_b = v_b = None
            else:
                q_b, k_b, v_b = attn.in_proj_bias.chunk(3, dim=0)
            q = F.linear(z, q_w, q_b)
            k = F.linear(z, k_w, k_b)
            v = F.linear(z, v_w, v_b)
            batch, length, _ = q.shape
            heads = attn.num_heads
            width = q.shape[-1] // heads
            def split(t): return t.reshape(batch, length, heads, width).transpose(1, 2)
            q, k, v = split(q), split(k), split(v)
            if cache is not None:
                old_k, old_v = cache[i]
                k, v = torch.cat((old_k, k), dim=2), torch.cat((old_v, v), dim=2)
            attended = F.scaled_dot_product_attention(
                q, k, v, is_causal=(cache is None), dropout_p=0.0
            )
            attended = attended.transpose(1, 2).contiguous().reshape(batch, length, -1)
            h = residual + layer.dropout1(attn.out_proj(attended))
            h = h + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(h))))))
            updated.append((k, v))
        return self.head(self.norm(h)), updated
