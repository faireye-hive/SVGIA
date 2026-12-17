"""Safe loading and persistent CPU dynamic-INT8 checkpoints for Image."""
from pathlib import Path
import torch
from torch import nn
from svgia.data.dataset_io import separate_paths, staged_file
from .modelo import Model
from svgia.vector.vetor import VOCAB

FORMAT_VERSION = 1

class Int8Embedding(nn.Module):
    """Row-wise symmetric INT8 embedding with float lookup results."""
    def __init__(self, weight):
        super().__init__()
        scale=weight.detach().abs().amax(dim=1).clamp_min(1e-8)/127
        q=torch.round(weight.detach()/scale[:,None]).clamp(-127,127).to(torch.int8)
        self.register_buffer('qweight',q)
        self.register_buffer('scales',scale)
        self.num_embeddings,self.embedding_dim=q.shape
    def forward(self,ids):
        return self.qweight[ids].float()*self.scales[ids].unsqueeze(-1)

def _dynamic_int8(model):
    # MHA owns a Linear-shaped out_proj but accesses its .weight/.bias directly;
    # dynamically quantizing that child breaks the framework's MHA forward.
    selected = {name: torch.ao.quantization.default_dynamic_qconfig for name, module in model.named_modules()
                if isinstance(module, nn.Linear) and '.self_attn.' not in name}
    return torch.ao.quantization.quantize_dynamic(model, selected)

def _prepare_int8_model(model):
    model=_dynamic_int8(model)
    model.emb=Int8Embedding(model.emb.weight)
    return model

def load_image_model(path, *, threads=None):
    if threads is not None:
        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError('threads deve estar entre 1 e 64')
        torch.set_num_threads(threads)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck.get('vocab') != VOCAB:
        raise ValueError('checkpoint Image incompatível')
    model = Model(**ck['config'])
    if ck.get('quantization') == 'dynamic-int8':
        if ck.get('format_version') != FORMAT_VERSION:
            raise ValueError('formato INT8 incompatível')
        model = _prepare_int8_model(model)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck

def save_int8_checkpoint(source, target):
    source, target = Path(source).expanduser(), Path(target).expanduser()
    separate_paths(source, target)
    ck = torch.load(source, map_location='cpu', weights_only=True)
    if ck.get('vocab') != VOCAB or 'config' not in ck or 'model' not in ck:
        raise ValueError('checkpoint Image incompatível')
    model = Model(**ck['config'])
    model.load_state_dict(ck['model'])
    model.eval()
    quantized = _prepare_int8_model(model)
    out = {'format_version': FORMAT_VERSION, 'config': dict(ck['config']),
           'vocab': VOCAB, 'quantization': 'dynamic-int8',
           'quantized_modules': ['row-wise embedding', 'feed-forward Linear', 'output Linear'],
           'source_step': ck.get('step'), 'model': quantized.state_dict()}
    with staged_file(target) as temporary:
        torch.save(out, temporary)
        temporary.replace(target)
    return out
