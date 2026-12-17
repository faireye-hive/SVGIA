"""Tiny supervised text-to-motion network; separate checkpoint from image model."""
import argparse
import math
import json
from pathlib import Path
import random
import torch
from torch import nn
from .motion import WORDS, FRAMES, DIM, BOUNDS, MIN_DURATION, MAX_DURATION, features, validate

VERSION=1
OUTPUT=1+FRAMES*DIM
class MotionModel(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.width=width
        self.net=nn.Sequential(nn.Linear(len(WORDS),width),nn.GELU(),
            nn.Linear(width,width),nn.GELU(),nn.Linear(width,OUTPUT),nn.Tanh())
    def forward(self,x): return self.net(x)

def encode_clip(clip):
    clip=validate(clip)
    unit=lambda x,lo,hi: 2*(x-lo)/(hi-lo)-1
    return [unit(clip['duration'],MIN_DURATION,MAX_DURATION)]+[
        unit(x,*b) for row in clip['frames'] for x,b in zip(row,BOUNDS)]

def decode_clip(values):
    if len(values)!=OUTPUT or not all(math.isfinite(float(x)) for x in values): raise ValueError('saída inválida')
    def real(x,lo,hi): return lo+(max(-1.,min(1.,float(x)))+1)*(hi-lo)/2
    duration=real(values[0],MIN_DURATION,MAX_DURATION)
    frames=[[real(values[1+i*DIM+j],*b) for j,b in enumerate(BOUNDS)] for i in range(FRAMES)]
    return validate({'duration':duration,'frames':frames})

def read_data(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]
    if not rows: raise ValueError('dataset vazio')
    return (torch.tensor([features(row['prompt']) for row in rows],dtype=torch.float32),
            torch.tensor([encode_clip(row['clip']) for row in rows],dtype=torch.float32))

def save(path,model,opt,step):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save({'version':VERSION,'words':list(WORDS),'width':model.width,
                'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step},tmp)
    tmp.replace(path)

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['version']!=VERSION or ck['words']!=list(WORDS): raise ValueError('checkpoint Motion incompatível')
    model=MotionModel(ck['width']); model.load_state_dict(ck['model'])
    return model,ck

def train(a):
    if min(a.steps,a.batch,a.width,a.threads)<1: raise ValueError('valores devem ser positivos')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    x,y=read_data(a.data)
    vx,vy=read_data(a.validation) if a.validation else (None,None)
    start=0
    if a.resume:
        model,ck=load(a.model); start=ck['step']
    else: model=MotionModel(a.width)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001)
    if a.resume: opt.load_state_dict(ck['optimizer'])
    print(f'{sum(p.numel() for p in model.parameters()):,} parâmetros Motion; início={start}',flush=True)
    for step in range(start+1,a.steps+1):
        ix=torch.randint(len(x),(a.batch,))
        opt.zero_grad(set_to_none=True); pred=model(x[ix])
        loss=nn.functional.mse_loss(pred,y[ix]); loss.backward(); opt.step()
        if step==1 or step%100==0 or step==a.steps:
            msg=f'step {step} loss {loss.item():.6f}'
            if vx is not None:
                with torch.no_grad(): msg+=f' val {nn.functional.mse_loss(model(vx),vy).item():.6f}'
            print(msg,flush=True)
        if step%100==0 or step==a.steps: save(a.model,model,opt,step)

def infer(a):
    torch.set_num_threads(a.threads)
    model,_=load(a.model); model.eval()
    x=features(a.prompt)
    if not any(x): raise ValueError('prompt sem palavras conhecidas de movimento')
    with torch.no_grad(): clip=decode_clip(model(torch.tensor([x]))[0].tolist())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(clip,ensure_ascii=False,indent=2),encoding='utf8')
    print(a.out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    tr=sub.add_parser('train'); tr.add_argument('--data',default='data/motion.jsonl')
    tr.add_argument('--validation'); tr.add_argument('--steps',type=int,default=2000)
    tr.add_argument('--batch',type=int,default=64); tr.add_argument('--width',type=int,default=128)
    tr.add_argument('--seed',type=int,default=42); tr.add_argument('--resume',action='store_true')
    inf=sub.add_parser('infer'); inf.add_argument('prompt'); inf.add_argument('--out',type=Path,default=Path('motion.json'))
    for q in (tr,inf):
        q.add_argument('--model',type=Path,default=Path('checkpoints/motion.pt'))
        q.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    (train if a.mode=='train' else infer)(a)
if __name__=='__main__': main()
