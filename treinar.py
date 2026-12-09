import argparse, json, random
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from modelo import Model
from vetor import STOI, VOCAB, encode

class Data(Dataset):
    def __init__(self,path,context):
        self.rows=[]
        with open(path,encoding='utf8') as f:
            for line in f:
                e=json.loads(line); prompt=[STOI['<BOS>'],*encode(e['prompt']),STOI['<DRAW>']]; drawing=[STOI[t] for t in e['drawing'].split()]; seq=prompt+drawing
                if len(seq)>context: raise ValueError('contexto insuficiente')
                self.rows.append((seq,len(prompt)))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def collate(rows):
    n=max(len(s) for s,_ in rows)-1; xs=[]; ys=[]
    for s,p in rows:
        xs.append(s[:-1]+[STOI['<PAD>']]*(n-len(s)+1))
        ys.append([-100]*(p-1)+s[p:]+[-100]*(n-len(s)+1))
    return torch.tensor(xs),torch.tensor(ys)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/train.jsonl'); p.add_argument('--steps',type=int,default=1000); p.add_argument('--batch',type=int,default=8); p.add_argument('--threads',type=int,default=6); p.add_argument('--dim',type=int,default=384); p.add_argument('--layers',type=int,default=5); p.add_argument('--heads',type=int,default=6); p.add_argument('--context',type=int,default=256); p.add_argument('--lr',type=float,default=0.0003); p.add_argument('--out',default='checkpoints/modelo.pt'); p.add_argument('--resume',action='store_true'); p.add_argument('--save-every',type=int,default=100); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a=p.parse_args()
    if min(a.steps,a.batch,a.save_every,a.threads)<1: p.error('valores devem ser positivos')
    torch.set_num_threads(a.threads); torch.manual_seed(42); random.seed(42)
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); start=0
    if a.resume:
        ck=torch.load(path,map_location=a.device,weights_only=True)
        if ck['vocab']!=VOCAB: raise ValueError('vocabulário incompatível')
        m=Model(**ck['config']).to(a.device); m.load_state_dict(ck['model']); start=ck['step']
    else: m=Model(a.dim,a.layers,a.heads,a.context).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    if a.resume: opt.load_state_dict(ck['optimizer'])
    ds=Data(a.data,m.config['context']); dl=DataLoader(ds,batch_size=a.batch,shuffle=True,collate_fn=collate); it=iter(dl)
    print(f'{sum(v.numel() for v in m.parameters()):,} parâmetros; {len(ds)} exemplos; início={start}',flush=True)
    for step in range(start+1,a.steps+1):
        try: x,y=next(it)
        except StopIteration: it=iter(dl); x,y=next(it)
        x,y=x.to(a.device),y.to(a.device); opt.zero_grad(set_to_none=True)
        logits=m(x); loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        if step==1 or step%10==0 or step==a.steps: print(f'step {step} loss {loss.item():.4f}',flush=True)
        if step%a.save_every==0 or step==a.steps:
            tmp=path.with_suffix('.tmp'); torch.save(dict(config=m.config,vocab=VOCAB,model=m.state_dict(),optimizer=opt.state_dict(),step=step),tmp); tmp.replace(path)
if __name__=='__main__': main()
