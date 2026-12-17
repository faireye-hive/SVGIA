"""Create and assess a persistent dynamic INT8 CPU checkpoint for Image."""
import argparse
import io
from pathlib import Path
import torch
from svgia.data.dataset_io import separate_paths
from .modelo_io import load_image_model, save_int8_checkpoint
from svgia.vector.vetor import STOI, encode

@torch.no_grad()
def fidelity(source, quantized, prompt):
    tokens = [STOI['<BOS>'], *encode(prompt), STOI['<DRAW>']]
    x = torch.tensor([tokens])
    a = source(x).float()
    b = quantized(x).float()
    d = (a-b).abs()
    return {'logits_mae': d.mean().item(), 'logits_max_abs': d.max().item(),
            'top1_agreement': (a.argmax(-1)==b.argmax(-1)).float().mean().item()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('checkpoints/modelo-v05.pt'))
    p.add_argument('--out',type=Path,default=Path('checkpoints/modelo-v05-int8.pt'))
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if not 1<=a.threads<=64: p.error('--threads deve estar entre 1 e 64')
    a.model, a.out = a.model.expanduser(), a.out.expanduser()
    try: separate_paths(a.model,a.out)
    except ValueError as exc: p.error(str(exc))
    torch.set_num_threads(a.threads)
    source,_=load_image_model(a.model)
    save_int8_checkpoint(a.model,a.out)
    quantized,_=load_image_model(a.out)
    ck=torch.load(a.model,map_location='cpu',weights_only=True)
    buffer=io.BytesIO(); torch.save({'config':ck['config'],'vocab':ck['vocab'],'model':ck['model']},buffer)
    float_deployment_bytes=buffer.tell(); int8_bytes=a.out.stat().st_size
    print({'output':str(a.out),'training_checkpoint_bytes':a.model.stat().st_size,
           'float_inference_checkpoint_bytes':float_deployment_bytes,'int8_checkpoint_bytes':int8_bytes,
           'inference_checkpoint_reduction_percent':100*(1-int8_bytes/float_deployment_bytes),
           'fidelity':fidelity(source,quantized,'um personagem estilo anime com cabelo azul curto e olhos marrons camisa verde braços abaixados sorrindo')})
if __name__=='__main__': main()
