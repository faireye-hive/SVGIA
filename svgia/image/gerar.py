import argparse
import math
from pathlib import Path
import torch
from svgia.vector.vetor import STOI, VOCAB, ARITY, encode, render, allowed_parts
from svgia.vector.componentes import COMP_COUNT
from .modelo_io import load_image_model
from svgia.data.dataset_io import separate_paths, staged_file

@torch.no_grad()
def generate(model,prompt,temp=0.0,use_cache=True,*,seed=None):
    encoded=encode(prompt)
    if not encoded:
        raise ValueError('prompt deve conter pelo menos uma palavra')
    if not math.isfinite(temp) or temp<0:
        raise ValueError('temperatura deve ser finita e não negativa')
    prefix=[STOI['<BOS>'],*encoded,STOI['<DRAW>']]; result=[]
    ctx=model.config['context']; device=next(model.parameters()).device
    # Smallest valid drawing: PAL, count, RGB, CIRCLE + args, END.
    if ctx-len(prefix)<11:
        raise ValueError(f'prompt longo demais para contexto de {ctx} tokens')
    rng=torch.Generator(device=device).manual_seed(seed) if seed is not None and temp>0 else None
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
            if temp>0:
                scale=max(temp,torch.finfo(logits.dtype).tiny)
                weights=torch.softmax((logits-logits.max())/scale,dim=0)
                ix=ids[int(torch.multinomial(weights,1,generator=rng))]
            else:
                ix=ids[int(logits.argmax())]
        result.append(ix)
        if use_cache and ix!=STOI['<END>']:
            next_logits,cache=model.forward_with_cache(torch.tensor([[ix]],device=device),cache)
            next_logits=next_logits[0,-1]
        return VOCAB[ix]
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
    p=argparse.ArgumentParser(description='Gere o SVG e os tokens Image a partir de um prompt.')
    p.add_argument('prompt')
    p.add_argument('--model',default='checkpoints/modelo.pt')
    p.add_argument('--out',default='resultado.svg',type=Path)
    p.add_argument('--size',type=int,default=512)
    p.add_argument('--temperature',type=float,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--no-cache',action='store_true',help='execute a referência sem cache KV')
    a=p.parse_args()
    tokens_path=a.out.with_suffix('.txt')
    if a.out.suffix.lower()!='.svg':
        p.error('--out deve terminar em .svg; os tokens serão salvos em um .txt separado')
    if not 1<=a.size<=8192:
        p.error('size deve estar entre 1 e 8192')
    if not 0<=a.seed<(1<<63):
        p.error('seed deve estar entre 0 e 2^63 - 1')
    try:
        model_path, svg_path, tokens_path = separate_paths(a.model, a.out, tokens_path)
        model,_=load_image_model(model_path,threads=a.threads)
        drawing=generate(model,a.prompt,a.temperature,use_cache=not a.no_cache,seed=a.seed)
        svg=render(drawing,a.size)
        with staged_file(svg_path) as svg_stage, staged_file(tokens_path) as tokens_stage:
            svg_stage.write_text(svg,encoding='utf8')
            tokens_stage.write_text(drawing,encoding='utf8')
            tokens_stage.replace(tokens_path)
            svg_stage.replace(svg_path)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(drawing)
    print(a.out)


if __name__=='__main__':
    main()
