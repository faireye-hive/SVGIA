"""Export a float Image checkpoint for ONNX Runtime on mobile."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from svgia.data.dataset_io import separate_paths, staged_file
from .modelo import Model
from svgia.vector.vetor import VOCAB

class OnnxImage(nn.Module):
    """ONNX-friendly full-prefix forward with explicit causal attention."""
    def __init__(self,model):
        super().__init__(); self.model=model
    def forward(self,tokens):
        m=self.model; length=tokens.shape[1]; batch=tokens.shape[0]
        h=m.emb(tokens)+m.pos(torch.arange(length,device=tokens.device))
        positions=torch.arange(length,device=tokens.device)
        causal=positions.unsqueeze(1)>=positions.unsqueeze(0)
        for layer in m.net.layers:
            z=layer.norm1(h); attention=layer.self_attn
            q_w,k_w,v_w=attention.in_proj_weight.chunk(3,dim=0)
            q_b,k_b,v_b=attention.in_proj_bias.chunk(3,dim=0)
            heads=attention.num_heads; width=q_w.shape[0]//heads
            q=F.linear(z,q_w,q_b).reshape(batch,length,heads,width).transpose(1,2)
            k=F.linear(z,k_w,k_b).reshape(batch,length,heads,width).transpose(1,2)
            v=F.linear(z,v_w,v_b).reshape(batch,length,heads,width).transpose(1,2)
            scores=(q@k.transpose(-2,-1))*(width**-0.5)
            scores=scores.masked_fill(~causal,-1e4)
            weights=torch.softmax(scores,dim=-1)
            attended=(weights@v).transpose(1,2).contiguous().reshape(batch,length,-1)
            h=h+layer.dropout1(attention.out_proj(attended))
            h=h+layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(h))))))
        return m.head(m.norm(h))

def export_model(checkpoint, output, *, opset=17, check_runtime=True):
    checkpoint=Path(checkpoint).expanduser(); output=Path(output).expanduser()
    manifest_path=output.with_suffix('.manifest.json')
    separate_paths(checkpoint,output,manifest_path)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if ck.get('vocab')!=VOCAB or 'config' not in ck or 'model' not in ck:
        raise ValueError('checkpoint Image incompatível')
    if ck.get('quantization'):
        raise ValueError('exporte um checkpoint float; INT8 PyTorch não é este formato mobile')
    model=Model(**ck['config']).eval()
    model.load_state_dict(ck['model'])
    export_model=OnnxImage(model).eval()
    torch.set_num_threads(1)
    tokens=torch.tensor([[1,2,3,4]],dtype=torch.long)
    manifest={'format':'ONNX','opset':opset,'input':'tokens','input_dtype':'int64',
              'input_shape':['batch=1','sequence<=context'], 'output':'logits',
              'output_dtype':'float32','output_shape':['batch=1','sequence','vocabulary'],
              'context':ck['config']['context'],'vocab':VOCAB,'source_quantization':'float32',
              'cache':'none; send the full prefix for each next-token call'}
    with staged_file(output) as temporary, staged_file(manifest_path) as temporary_manifest:
        fastpath=torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            torch.onnx.export(export_model,tokens,str(temporary),input_names=['tokens'],output_names=['logits'],
                              dynamic_axes={'tokens':{1:'sequence'},'logits':{1:'sequence'}},
                              opset_version=opset,dynamo=False,do_constant_folding=True)
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)
        import onnx
        graph=onnx.load(str(temporary)); onnx.checker.check_model(graph)
        if check_runtime:
            import numpy as np
            import onnxruntime as ort
            session=ort.InferenceSession(str(temporary),providers=['CPUExecutionProvider'])
            for ids in ([1],[1,12,29,4],[1,12,29,4,40,72,12]):
                sample=torch.tensor([ids],dtype=torch.long)
                with torch.inference_mode(): expected=model(sample).numpy()
                actual=session.run(['logits'],{'tokens':np.asarray(ids,dtype=np.int64)[None,:]})[0]
                np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=2e-5)
        temporary_manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
        temporary.replace(output)
        temporary_manifest.replace(manifest_path)
    return {'model':str(output),'bytes':output.stat().st_size,'manifest':str(manifest_path),
            'runtime_equivalence_checked':check_runtime,'opset':opset}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--opset',type=int,default=17); p.add_argument('--skip-runtime-check',action='store_true')
    a=p.parse_args()
    if a.opset<13: p.error('--opset deve ser 13 ou superior')
    try: result=export_model(a.model,a.out,opset=a.opset,check_runtime=not a.skip_runtime_check)
    except ValueError as exc: p.error(str(exc))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
