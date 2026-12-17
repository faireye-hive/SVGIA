"""Evaluate held-out token loss, generated SVGs, or Motion regression."""
import argparse
import json
import torch
from torch.utils.data import DataLoader
from svgia.image.modelo_io import load_image_model
from svgia.image.treinar import Data,collate
from svgia.motion.motion_model import load as load_motion,read_data
from svgia.image.gerar import generate
from .avaliar_imagem import generated_score

def image_score(model,data,batch=4,threads=1):
    torch.set_num_threads(threads); model.eval(); total=0.; count=0
    loader=DataLoader(Data(data,model.config['context']),batch_size=batch,shuffle=False,collate_fn=collate)
    with torch.inference_mode():
        for x,y in loader:
            logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')
            n=int((y!=-100).sum()); total+=loss.item(); count+=n
    if not count: raise ValueError('held-out image set has no target tokens')
    return {'examples':len(loader.dataset),'target_tokens':count,'token_cross_entropy':total/count}

def motion_score(model,data):
    x,y=read_data(data); model.eval()
    with torch.inference_mode(): pred=model(x)
    return {'examples':len(x),'output_values':y.numel(),'normalized_mse':torch.nn.functional.mse_loss(pred,y).item()}

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='kind',required=True)
    for kind in ('image','motion'):
        q=sub.add_parser(kind); q.add_argument('--model',required=True); q.add_argument('--data',required=True)
    image=sub.choices['image']
    image.add_argument('--threads',type=int,default=1)
    image.add_argument('--generate',type=int,default=0,metavar='N',help='avalia N SVGs realmente gerados em modo guloso')
    image.add_argument('--seed',type=int,default=42,help='seed para escolher os prompts de avaliação')
    image.add_argument('--samples-dir',help='diretório novo para SVGs, desenhos e relatório JSON')
    a=p.parse_args()
    try:
        if a.kind=='image':
            if a.generate<0 or (a.samples_dir is not None and not a.generate):
                raise ValueError('--generate deve ser positivo para usar --samples-dir')
            model,_=load_image_model(a.model,threads=a.threads)
            result=image_score(model,a.data,threads=a.threads)
            if a.generate:
                result['generation']=generated_score(
                    a.data, lambda prompt: generate(model,prompt), a.generate, a.seed, a.samples_dir)
        else:
            model,_=load_motion(a.model)
            result=motion_score(model,a.data)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    result.update(kind=a.kind,model=a.model,heldout_data=a.data)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
