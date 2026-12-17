"""Compare equivalent character token sequences, not inference latency."""
import argparse,random
from svgia.vector.anatomia import character_example
from svgia.vector.vetor import COLORS, encode

def compare(count=1000,seed=42):
    raw=compact=0
    for i in range(count):
        a=character_example(random.Random(seed+i),COLORS,compact=False)
        b=character_example(random.Random(seed+i),COLORS,compact=True)
        assert a['prompt']==b['prompt']
        raw+=len(a['drawing'].split())
        compact+=len(b['drawing'].split())
    return raw,compact

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.count<1: p.error('count deve ser positivo')
    raw,compact=compare(a.count,a.seed)
    print(f'Tokens/desenho: livres={raw/a.count:.2f} componentes={compact/a.count:.2f}')
    print(f'Redução de tokens de desenho: {100*(1-compact/raw):.2f}%')
    print('Não mede RAM, qualidade nem latência de inferência.')
