"""Compact vector protocol, synthetic examples and safe SVG renderer."""
import random, re, argparse, unicodedata
from .anatomia import character_example
from .estilos import STYLES, styled_example
from .componentes import COMP_COUNT, add_component
from svgia.data.dataset_io import separate_paths, staged_file, write_jsonl_row
from xml.etree.ElementTree import Element, SubElement, tostring

SPECIAL = ['<PAD>', '<BOS>', '<DRAW>', '<END>', '<UNK>', 'PAL', 'LAYER', 'RECT', 'CIRCLE', 'ELLIPSE', 'TRI', 'CURVE']
NUMS = [str(i) for i in range(256)]
NUMBER_TOKENS = frozenset(NUMS)
ARITY = {'RECT':5, 'CIRCLE':4, 'ELLIPSE':5, 'TRI':7, 'CURVE':9}
COLORS = {'vermelho':(220,55,65), 'azul':(65,120,220), 'verde':(55,155,95), 'amarelo':(245,200,65), 'roxo':(145,85,190), 'laranja':(235,130,50), 'rosa':(235,130,175), 'marrom':(135,85,55)}
WORDS = ['um','uma','círculo','quadrado','triângulo','casa','árvore','flor','gato','paisagem','com','e','à','esquerda','direita','centro','no','uma','vermelha','azul','verde','amarela','roxa','laranja','rosa','marrom'] + list(COLORS)
ARITY.update(PATH2=15, PATH3=21, COMP=8)
VOCAB = list(dict.fromkeys(SPECIAL+NUMS+WORDS+['PATH2','PATH3','coração','folha','nuvem','de','do','da','lado','acima','abaixo']))
# Group roles are fixed, unique within one scene, and nested by anatomy.
PART_NAMES = ('personagem','cabeca','cabelo','olho-esquerdo','olho-direito','boca','tronco','braco-esquerdo','braco-direito','perna-esquerda','perna-direita')
PART_PARENTS = (None,0,1,1,1,1,0,0,0,0,0)
VOCAB += ['PART','ENDPART','personagem','cabelo','camisa','braços','levantados','abaixados','sorrindo','sério','COMP']
VOCAB += ['estilo','cartoon','chibi','anime','curto','longo','espetado','olhos','vermelhos','azuis','verdes','amarelos','roxos','marrons']
STOI = {s:i for i,s in enumerate(VOCAB)}

def allowed_parts(stack, used):
    parent=stack[-1] if stack else None
    return [i for i,p in enumerate(PART_PARENTS) if p==parent and i not in used]

def words(s): return re.findall(r'[^\W\d_]+', unicodedata.normalize('NFC', s).lower(), flags=re.UNICODE)
def encode(s): return [STOI.get(w,STOI['<UNK>']) for w in words(s)]
def decode(ids): return [VOCAB[i] for i in ids]

def example_legacy(r):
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

def example_v02(r):
    # Keep half the original curriculum; add curved silhouettes and relations.
    if r.random() < 0.5:
        return example_legacy(r)
    kinds = ['coração', 'folha', 'nuvem', 'casa', 'árvore', 'flor']
    paired = r.random() < 0.75
    first, second = r.sample(kinds, 2)
    c1, c2 = r.sample(list(COLORS), 2)
    pal = [(242,243,238), COLORS[c1], COLORS[c2], (75,54,43), (120,190,230), (80,150,85), (250,210,80)]
    out = ['PAL', len(pal), *(v for color in pal for v in color)]
    def cmd(op, *args): out.extend([op, *args])
    cmd('LAYER', 0); cmd('RECT', 0, 0, 255, 255, 0)
    def draw(kind, x, y, s, c):
        # Local grid (-10..10), scaled to keep all coordinates in bounds.
        def shape(op, coords, color=c):
            xy = [round((x if i % 2 == 0 else y) + v*s/10) for i,v in enumerate(coords)]
            cmd(op, *xy, color)
        if kind == 'coração':
            shape('PATH2', [0,9,-20,-5,-7,-15,0,-5,7,-15,20,-5,0,9])
        elif kind == 'folha':
            shape('PATH2', [-8,8,-12,-9,3,-12,9,-9,12,3,1,12,-8,8])
        elif kind == 'nuvem':
            shape('PATH3', [-9,3,-14,-3,-6,-10,-2,-5,2,-15,12,-9,9,-2,17,8,-14,10,-9,3])
        elif kind == 'casa':
            cmd('RECT', x-s, y-s//2, 2*s, s+s//2, c)
            shape('TRI', [-10,-5,0,-12,10,-5], 3)
            cmd('RECT', x-s//4, y, max(1,s//2), s, 3)
            cmd('RECT', x+s//3, y-s//3, max(1,s//3), max(1,s//3), 4)
        elif kind == 'árvore':
            cmd('RECT', x-s//5, y, max(1,2*(s//5)), s, 3)
            shape('PATH3', [-8,2,-15,-8,-4,-13,0,-8,7,-15,14,-5,8,2,5,10,-5,10,-8,2])
        else:
            cmd('RECT', x-2,y,4,s,5)
            for dx,dy in [(0,-1),(1,0),(0,1),(-1,0)]:
                cmd('CIRCLE',x+dx*s//2,y+dy*s//2,max(1,s//2),c)
            cmd('CIRCLE',x,y,max(1,s//3),6)
    def describe(kind, color):
        feminine = kind != 'coração'
        adj = {'vermelho':'vermelha','amarelo':'amarela','roxo':'roxa'}.get(color,color) if feminine else color
        return ('uma' if feminine else 'um') + ' ' + kind + ' ' + adj
    if paired:
        relation = r.choice(['à esquerda de','à direita de','acima de','abaixo de'])
        positions = {'à esquerda de':((62,128),(193,128)), 'à direita de':((193,128),(62,128)), 'acima de':((128,62),(128,193)), 'abaixo de':((128,193),(128,62))}
        for layer, (kind, (x,y)) in enumerate(zip((first,second),positions[relation]),1):
            cmd('LAYER',layer); draw(kind,x+r.randint(-4,4),y+r.randint(-4,4),r.randint(20,27),layer)
        article = 'do' if second=='coração' else 'da'
        prompt = describe(first,c1)+' '+relation[:-2]+article+' '+describe(second,c2).split(' ',1)[1]
    else:
        cmd('LAYER',1); draw(first,128,128,r.randint(25,42),1)
        prompt=describe(first,c1)+' no centro'
    out.append('<END>')
    return {'prompt':prompt, 'drawing':' '.join(map(str,out))}

def example(r):
    draw=r.random()
    if draw<0.40: return styled_example(r,COLORS)
    if draw<0.60: return character_example(r,COLORS,compact=r.random()<0.8)
    return example_v02(r)

def parse_scene(tokens):
    if isinstance(tokens,str): tokens=tokens.split()
    i=0
    def take():
        nonlocal i
        if i>=len(tokens): raise ValueError('sequência incompleta')
        t=tokens[i]; i+=1; return t
    def num(lo=0,hi=255):
        t=take()
        if t not in NUMBER_TOKENS or not lo<=int(t)<=hi: raise ValueError(f'número inválido: {t}')
        return int(t)
    if take()!='PAL': raise ValueError('PAL obrigatório')
    n=num(1,16); palette=[tuple(num() for _ in range(3)) for _ in range(n)]
    objects=[]; layer=0; stack=[]; used=set(); paths={}
    while True:
        op=take()
        if op=='<END>':
            if stack: raise ValueError('grupo não fechado')
            break
        if op=='LAYER':
            if stack: raise ValueError('camada dentro de grupo')
            layer=num(0,15); continue
        if op=='PART':
            role=num(0,len(PART_NAMES)-1)
            if role not in allowed_parts(stack,used): raise ValueError('hierarquia ou ID de grupo inválido')
            stack.append(role); used.add(role); continue
        if op=='ENDPART':
            if not stack: raise ValueError('ENDPART sem PART')
            stack.pop(); continue
        if op not in ARITY or len(objects)>=64: raise ValueError('comando inválido ou excesso de formas')
        if op=='COMP':
            args=[num(0,COMP_COUNT-1),num(),num(),num(1,64),num(1,64),num(),num(0,n-1),num(0,n-1)]
        else:
            args=[num() for _ in range(ARITY[op]-1)]+[num(0,n-1)]
        paths[len(objects)]=tuple(stack)
        objects.append((layer,len(objects),op,args))
    if i!=len(tokens): raise ValueError('dados após END')
    return palette,objects,paths

def parse(tokens):
    palette,objects,_=parse_scene(tokens)
    return palette,objects

def add_primitive(parent,op,coords,attrs):
    a=coords
    if op=='RECT': tag='rect'; attrs.update(zip(('x','y','width','height'),map(str,a)))
    elif op=='CIRCLE': tag='circle'; attrs.update(zip(('cx','cy','r'),map(str,a)))
    elif op=='ELLIPSE': tag='ellipse'; attrs.update(zip(('cx','cy','rx','ry'),map(str,a)))
    elif op=='TRI': tag='polygon'; attrs['points']=' '.join(f'{a[j]},{a[j+1]}' for j in (0,2,4))
    else:
        tag='path'
        attrs['d']='M %d %d'%tuple(a[:2])+' '+' '.join('C %d %d %d %d %d %d'%tuple(a[j:j+6]) for j in range(2,len(a),6))+' Z'
    SubElement(parent,tag,attrs)

def render(tokens, size=512):
    if not 1<=size<=8192: raise ValueError('resolução inválida')
    palette,objects,paths=parse_scene(tokens)
    root=Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 255 255',width=str(size),height=str(size))
    groups={}
    for layer,idx,op,a in sorted(objects):
        parent=root
        for role in paths[idx]:
            if role not in groups:
                groups[role]=SubElement(parent,'g',{'id':'g-'+PART_NAMES[role]})
            parent=groups[role]
        attrs={'id':f'o{idx:03}', 'fill':'#%02x%02x%02x'%palette[a[-1]]}
        if op=='COMP':
            add_component(parent,attrs,a,palette,add_primitive)
        else:
            add_primitive(parent,op,a[:-1],attrs)
    return tostring(root,encoding='unicode')

def validate_image_row(row, context=256, *, allow_unk=False):
    if not isinstance(row, dict):
        raise ValueError('linha deve ser um objeto JSON')
    prompt, drawing = row.get('prompt'), row.get('drawing')
    if not isinstance(prompt, str) or not isinstance(drawing, str):
        raise ValueError('prompt e drawing devem ser textos')
    prompt_tokens = encode(prompt)
    if not prompt_tokens:
        raise ValueError('prompt sem palavras')
    drawing_tokens = drawing.split()
    needed = len(prompt_tokens) + len(drawing_tokens) + 2  # BOS + DRAW
    if needed > context:
        raise ValueError(f'contexto insuficiente: precisa {needed} tokens, máximo {context}')
    unknown = prompt_tokens.count(STOI['<UNK>'])
    if unknown and not allow_unk:
        raise ValueError(f'prompt tem {unknown} palavra(s) fora do vocabulário SVGIA')
    _, shapes, _ = parse_scene(drawing_tokens)
    if not shapes:
        raise ValueError('drawing deve conter pelo menos uma forma')
    return tuple(words(prompt)), tuple(drawing_tokens), unknown


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', default='data/train.jsonl')
    p.add_argument('--preview', default='exemplo.svg')
    p.add_argument('--characters-only', action='store_true')
    p.add_argument('--raw-characters', action='store_true')
    p.add_argument('--style', choices=STYLES)
    p.add_argument('--context', type=int, default=256, help='máximo de tokens por exemplo')
    a = p.parse_args()
    if a.style and a.raw_characters:
        p.error('--style não suporta --raw-characters')
    if a.raw_characters and not a.characters_only:
        p.error('--raw-characters requer --characters-only')
    if a.count < 1 or a.context < 1:
        p.error('--count e --context devem ser positivos')
    rng = random.Random(a.seed)
    try:
        dataset, preview = separate_paths(a.out, a.preview)
        with staged_file(dataset) as dataset_stage, staged_file(preview) as preview_stage:
            with dataset_stage.open('w', encoding='utf8', newline='\n') as file:
                for number in range(1, a.count + 1):
                    if a.style:
                        row = styled_example(rng, COLORS, a.style)
                    elif a.characters_only:
                        row = character_example(rng, COLORS, compact=not a.raw_characters)
                    else:
                        row = example(rng)
                    try:
                        validate_image_row(row, a.context)
                    except ValueError as exc:
                        raise ValueError(f'exemplo gerado {number}: {exc}') from exc
                    write_jsonl_row(file, row)
                    if number == 1:
                        preview_stage.write_text(render(row['drawing']), encoding='utf8')
            preview_stage.replace(preview)
            dataset_stage.replace(dataset)
    except (OSError, RuntimeError, ValueError) as exc:
        p.error(str(exc))
    print(f'{a.count} exemplos em {dataset}; amostra em {preview}')


if __name__ == '__main__':
    main()
