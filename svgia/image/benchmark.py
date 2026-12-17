"""Reproducible CPU size, resident-memory and cached-inference benchmark."""
import argparse
import io
import json
import os
import random
import resource
import threading
import time
from pathlib import Path
import torch
from .modelo_io import load_image_model
from svgia.vector.vetor import VOCAB

def rss_bytes():
    try:
        with open('/proc/self/statm',encoding='ascii') as f:
            resident_pages=int(f.read().split()[1])
        return resident_pages*os.sysconf('SC_PAGE_SIZE')
    except (OSError,ValueError,IndexError):
        highwater=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(highwater*(1 if os.uname().sysname=='Darwin' else 1024))

def run(path, *, seed=42, threads=4, warmup=2, runs=5, tokens=32):
    if min(threads,warmup,runs,tokens)<1: raise ValueError('all numeric options must be positive')
    torch.manual_seed(seed); random.seed(seed); torch.set_num_threads(threads)
    before=rss_bytes(); peak=[before]; stop=threading.Event()
    def sample():
        while not stop.is_set():
            try: peak[0]=max(peak[0],rss_bytes())
            except OSError: pass
            stop.wait(.005)
    monitor=threading.Thread(target=sample,daemon=True); monitor.start()
    model,ck=load_image_model(path)
    cfg=ck['config']; max_tokens=min(tokens,cfg['context']-1)
    prefix_len=min(12,cfg['context']-max_tokens)
    ids=torch.randint(0,len(VOCAB),(1,prefix_len),generator=torch.Generator().manual_seed(seed))
    next_ids=torch.randint(0,len(VOCAB),(max_tokens,),generator=torch.Generator().manual_seed(seed+1))
    def infer():
        with torch.inference_mode():
            _,cache=model.forward_with_cache(ids)
            for i in range(max_tokens):
                _,cache=model.forward_with_cache(next_ids[i:i+1].reshape(1,1),cache)
    for _ in range(warmup): infer()
    samples=[]
    for _ in range(runs):
        start=time.perf_counter(); infer(); samples.append(time.perf_counter()-start)
    stop.set(); monitor.join()
    param_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    param_count=sum(p.numel() for p in model.parameters())
    for module in model.modules():
        if isinstance(module,torch.ao.nn.quantized.dynamic.Linear):
            weight=module.weight(); bias=module.bias()
            param_count+=weight.numel()
            param_bytes+=weight.numel()*weight.element_size()+(bias.numel()*bias.element_size() if bias is not None else 0)
        elif hasattr(module,'qweight') and hasattr(module,'scales'):
            param_count+=module.qweight.numel()
            param_bytes+=module.qweight.numel()*module.qweight.element_size()+module.scales.numel()*module.scales.element_size()
    state_buffer=io.BytesIO(); torch.save(model.state_dict(),state_buffer)
    return {'checkpoint':str(path),'checkpoint_bytes':Path(path).stat().st_size,
            'parameter_count':param_count,'weight_bytes_estimate':param_bytes,
            'serialized_model_state_bytes':state_buffer.tell(),
            'quantization':ck.get('quantization','float32'),'seed':seed,'threads':threads,
            'warmup_runs':warmup,'measured_runs':runs,'prefix_tokens':prefix_len,'decode_tokens':max_tokens,
            'latency_seconds_mean':sum(samples)/len(samples),'latency_seconds_min':min(samples),
            'decode_ms_per_token_mean':sum(samples)/len(samples)*1000/max_tokens,
            'peak_rss_bytes':peak[0],'rss_before_load_bytes':before,
            'peak_rss_increase_bytes':max(0,peak[0]-before)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4); p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--runs',type=int,default=5); p.add_argument('--tokens',type=int,default=32)
    a=p.parse_args()
    print(json.dumps(run(a.model,seed=a.seed,threads=a.threads,warmup=a.warmup,runs=a.runs,tokens=a.tokens),indent=2))
if __name__=='__main__': main()
