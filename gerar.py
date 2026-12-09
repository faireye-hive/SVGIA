import argparse
from pathlib import Path
import torch
from modelo import Model
from vetor import STOI, VOCAB, ARITY, encode, render, allowed_parts
from componentes import COMP_COUNT
from modelo_io import load_image_model

@torch.no_grad()
def generate(model,prompt,temp=0.0,use_cache=True):
    prefix=[STOI['<BOS>'],*encode(prompt),STOI['<DRAW>']]; result=[]
    ctx=model.config['context']; device=next(model.parameters()).device
    cache=None
    next_logits=None
    if use_cache:
        next_logits,cache=model.forward_with_cache(torch.tensor([prefix],device=device))
        next_logits=next_logits[0,-1]
    def choose(allowed):
        nonlocal cache,next_logits
        if len(prefix)+len(result)>=ctx: raise ValueError('limite de contexto atingido')
        ids=[STOI[str(t)] for t in allowed]
        if len(ids)==1: ix=ids[0]
        else:
            logits=(next_logits if use_cache else model(torch.tensor([prefix+result],device=device))[0,-1])[ids]
            ix=ids[int(torch.multinomial(torch.softmax(logits/temp,dim=0),1))] if temp>0 else ids[int(logits.argmax())]
        result.append(ix)
        if use_cache:
            next_logits,cache=model.forward_with_cache(torch.tensor([[ix]],device=device),cache)
            next_logits=next_logits[0,-1]
        return VOCAB[ix]
    if ctx-len(prefix)<12: raise ValueError('prompt longo demais')
    choose(['PAL']); n=int(choose(range(1,min(16,(ctx-len(prefix)-8)//3)+1)))
    for _ in range(n*3): choose(range(256))
    count=0; layers=0; stack=[]; used=set()
    while True:
        remain=ctx-len(prefix)-len(result)
        reserve=1+len(stack) # END plus all open group closures
        need_shape=0 if count else 5
        allowed=['<END>'] if count and not stack else []
        if stack and remain>=reserve+need_shape: allowed+=['ENDPART']
        if not stack and layers<16 and remain>=2+reserve+need_shape: allowed+=['LAYER']
        parts=allowed_parts(stack,used)
        if parts and count<64 and remain>=2+reserve+1+need_shape: allowed+=['PART']
        if count<64: allowed += [op for op,arity in ARITY.items() if remain>=arity+1+reserve]
        if not allowed: raise ValueError('contexto insuficiente para terminar o desenho')
        op=choose(allowed)
        if op=='<END>': return ' '.join(VOCAB[i] for i in result)
        if op=='LAYER': choose(range(16)); layers+=1; continue
        if op=='PART':
            role=int(choose(parts)); stack.append(role); used.add(role); continue
        if op=='ENDPART': stack.pop(); continue
        if op=='COMP':
            choose(range(COMP_COUNT))
            choose(range(256)); choose(range(256))
            choose(range(1,65)); choose(range(1,65))
            choose(range(256)); choose(range(n)); choose(range(n))
        else:
            for _ in range(ARITY[op]-1): choose(range(256))
            choose(range(n))
        count+=1

def main():
    p=argparse.ArgumentParser(); p.add_argument('prompt'); p.add_argument('--model',default='checkpoints/modelo.pt'); p.add_argument('--out',default='resultado.svg'); p.add_argument('--size',type=int,default=512); p.add_argument('--temperature',type=float,default=0); p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=6); a=p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    model,_=load_image_model(a.model,threads=a.threads); drawing=generate(model,a.prompt,a.temperature)
    svg=render(drawing,a.size); path=Path(a.out); path.write_text(svg,encoding='utf8'); path.with_suffix('.txt').write_text(drawing,encoding='utf8'); print(drawing); print(path)
if __name__=='__main__': main()
