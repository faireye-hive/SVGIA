"""Compact vector protocol, synthetic examples and safe SVG renderer."""
import random, re, json, argparse
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

SPECIAL = ['<PAD>', '<BOS>', '<DRAW>', '<END>', '<UNK>', 'PAL', 'LAYER', 'RECT', 'CIRCLE', 'ELLIPSE', 'TRI', 'CURVE']
NUMS = [str(i) for i in range(256)]
ARITY = {'RECT':5, 'CIRCLE':4, 'ELLIPSE':5, 'TRI':7, 'CURVE':9}
COLORS = {'vermelho':(220,55,65), 'azul':(65,120,220), 'verde':(55,155,95), 'amarelo':(245,200,65), 'roxo':(145,85,190), 'laranja':(235,130,50), 'rosa':(235,130,175), 'marrom':(135,85,55)}
WORDS = ['um','uma','círculo','quadrado','triângulo','casa','árvore','flor','gato','paisagem','com','e','à','esquerda','direita','centro','no','uma','vermelha','azul','verde','amarela','roxa','laranja','rosa','marrom'] + list(COLORS)
VOCAB = list(dict.fromkeys(SPECIAL+NUMS+WORDS))
STOI = {s:i for i,s in enumerate(VOCAB)}

def words(s): return re.findall(r'[^\W\d_]+', s.lower(), flags=re.UNICODE)
def encode(s): return [STOI.get(w,STOI['<UNK>']) for w in words(s)]
def decode(ids): return [VOCAB[i] for i in ids]

def example(r):
    kind=r.choice(['círculo','quadrado','triângulo','casa','árvore','flor','gato','paisagem'])
    color=r.choice(list(COLORS)); rgb=COLORS[color]
    pos=r.choice(['esquerda','centro','direita']); x={'esquerda':72,'centro':128,'direita':184}[pos]+r.randint(-8,8)
    y=128+r.randint(-10,10); s=r.randint(30,43)
    pal=[(242,243,238),rgb,(65,55,50),(125,80,48),(109,174,91),(145,204,237),(255,215,100),(255,235,210)]
    out=['PAL',len(pal),*(v for c in pal for v in c)]
    def cmd(op,*args): out.extend([op,*args])
    cmd('LAYER',0); cmd('RECT',0,0,255,255,0); cmd('LAYER',1)
    def house(cx,cy,sz):
        cmd('RECT',cx-sz,cy-sz//2,2*sz,sz+sz//2,1)
        cmd('TRI',cx-sz-8,cy-sz//2,cx,cy-sz-14,cx+sz+8,cy-sz//2,2)
        cmd('RECT',cx-8,cy+sz//3,16,sz-sz//3,3)
        cmd('RECT',cx-sz+6,cy,12,13,5); cmd('RECT',cx+sz-18,cy,12,13,5)
    def tree(cx,cy,sz):
        cmd('RECT',cx-6,cy,12,sz,3); cmd('CIRCLE',cx,cy-10,sz,4)
    if kind=='círculo': cmd('CIRCLE',x,y,s,1)
    elif kind=='quadrado': cmd('RECT',x-s,y-s,2*s,2*s,1)
    elif kind=='triângulo': cmd('TRI',x-s,y+s,x,y-s,x+s,y+s,1)
    elif kind=='casa': house(x,y,s)
    elif kind=='árvore':
        cmd('RECT',x-7,y,14,s,3); cmd('CIRCLE',x,y-12,s,1)
    elif kind=='flor':
        cmd('RECT',x-3,y,6,s+20,4)
        for dx,dy in [(0,-22),(22,0),(0,22),(-22,0)]: cmd('CIRCLE',x+dx,y+dy,16,1)
        cmd('CIRCLE',x,y,14,6)
    elif kind=='gato':
        cmd('TRI',x-s,y-12,x-s,y-s-15,x-5,y-18,1); cmd('TRI',x+s,y-12,x+s,y-s-15,x+5,y-18,1)
        cmd('ELLIPSE',x,y,s,s-5,1); cmd('CIRCLE',x-13,y-5,4,2); cmd('CIRCLE',x+13,y-5,4,2); cmd('TRI',x-5,y+5,x+5,y+5,x,y+11,2)
    else:
        cmd('RECT',0,0,255,150,5); cmd('RECT',0,150,255,105,4); cmd('CIRCLE',218,35,20,6); house(x,145,28); tree(45 if x>110 else 210,145,25)
    out.append('<END>')
    noun=('uma' if kind in ['casa','árvore','flor','paisagem'] else 'um')
    adj={'vermelho':'vermelha','amarelo':'amarela','roxo':'roxa'}.get(color,color) if noun=='uma' else color
    place='no centro' if pos=='centro' else 'à '+pos
    prompt=f'{noun} {kind} {adj} {place}' if kind!='paisagem' else f'uma paisagem com uma casa {adj} {place} e uma árvore'
    return {'prompt':prompt,'drawing':' '.join(map(str,out))}

def parse(tokens):
    if isinstance(tokens,str): tokens=tokens.split()
    i=0
    def take():
        nonlocal i
        if i>=len(tokens): raise ValueError('sequência incompleta')
        t=tokens[i]; i+=1; return t
    def num(lo=0,hi=255):
        t=take()
        if t not in NUMS or not lo<=int(t)<=hi: raise ValueError(f'número inválido: {t}')
        return int(t)
    if take()!='PAL': raise ValueError('PAL obrigatório')
    n=num(1,16); palette=[tuple(num() for _ in range(3)) for _ in range(n)]
    objects=[]; layer=0
    while True:
        op=take()
        if op=='<END>': break
        if op=='LAYER': layer=num(0,15); continue
        if op not in ARITY or len(objects)>=64: raise ValueError('comando inválido ou excesso de formas')
        args=[num() for _ in range(ARITY[op]-1)]+[num(0,n-1)]
        objects.append((layer,len(objects),op,args))
    if i!=len(tokens): raise ValueError('dados após END')
    return palette,objects

def render(tokens, size=512):
    if not 1<=size<=8192: raise ValueError('resolução inválida')
    palette,objects=parse(tokens)
    root=Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 255 255',width=str(size),height=str(size))
    for layer,idx,op,a in sorted(objects):
        attrs={'id':f'o{idx:03}', 'fill':'#%02x%02x%02x'%palette[a[-1]]}
        if op=='RECT': tag='rect'; attrs.update(zip(('x','y','width','height'),map(str,a[:-1])))
        elif op=='CIRCLE': tag='circle'; attrs.update(zip(('cx','cy','r'),map(str,a[:-1])))
        elif op=='ELLIPSE': tag='ellipse'; attrs.update(zip(('cx','cy','rx','ry'),map(str,a[:-1])))
        elif op=='TRI': tag='polygon'; attrs['points']=' '.join(f'{a[j]},{a[j+1]}' for j in (0,2,4))
        else: tag='path'; attrs['d']='M %d %d C %d %d %d %d %d %d Z'%tuple(a[:-1])
        SubElement(root,tag,attrs)
    return tostring(root,encoding='unicode')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=10000); p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default='data/train.jsonl'); p.add_argument('--preview',default='exemplo.svg'); a=p.parse_args()
    if a.count<1: p.error('--count deve ser positivo')
    r=random.Random(a.seed); path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8') as f:
        for i in range(a.count):
            e=example(r); f.write(json.dumps(e,ensure_ascii=False)+'\n')
            if i==0: Path(a.preview).write_text(render(e['drawing']),encoding='utf8')
    print(f'{a.count} exemplos em {path}; amostra em {a.preview}')
if __name__=='__main__': main()
