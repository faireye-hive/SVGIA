"""SVGIA 0.8: one prompt -> drawing + motion -> animated SVG.

Procedural demo and neural modes are deliberately separate. No automatic
fallback unless --fallback-demo is supplied. Only one supported action.
"""
import argparse
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path
from vetor import COLORS, VOCAB, parse_scene, render
from estilos import STYLES, HAIRS, styled_example
from motion import ACTIONS, sample, validate, animate_svg, write_frames
from rig import Rig

ALIASES={
    'acenar':('acenar','acenando','acene','dar tchau','dando tchau'),
    'caminhar':('caminhar','caminhando','caminhe','andar','andando'),
    'correr':('correr','correndo','corra','dar uma corrida'),
    'pular':('pular','pulando','pule','saltar','saltando'),
    'dancar':('dancar','dancando','dance','fazer uma danca'),
    'inclinar':('inclinar a cabeca','inclinando a cabeca','incline a cabeca','balancar a cabeca'),
}
COLOR_FORMS={
    'vermelho':('vermelho','vermelha','vermelhos','vermelhas'),
    'azul':('azul','azuis'),'verde':('verde','verdes'),
    'amarelo':('amarelo','amarela','amarelos','amarelas'),
    'roxo':('roxo','roxa','roxos','roxas'),'laranja':('laranja',),
    'rosa':('rosa',),'marrom':('marrom','marrons'),
}
COLOR_LOOKUP={form:key for key,forms in COLOR_FORMS.items() for form in forms}
UNSUPPORTED_COLORS={'preto','preta','pretos','pretas','branco','branca','brancos','brancas','cinza','cinzas','castanho','castanhos','castanha','castanhas','loiro','loira','loiros','loiras'}
SHIRT_ADJ={'vermelho':'vermelha','amarelo':'amarela','roxo':'roxa'}
EYE_ADJ={'vermelho':'vermelhos','azul':'azuis','verde':'verdes','amarelo':'amarelos','roxo':'roxos','marrom':'marrons'}

def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFD',text.lower()) if unicodedata.category(c)!='Mn')

def has(text,phrase):
    return re.search(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)',text) is not None

def parse_prompt(prompt):
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>2000:
        raise ValueError('prompt vazio ou muito longo')
    text=norm(prompt)
    actions=[key for key,aliases in ALIASES.items() if any(has(text,a) for a in aliases)]
    if len(actions)!=1: raise ValueError('descreva exatamente uma ação suportada: acenar, caminhar, correr, pular, dançar ou inclinar a cabeça')
    action=actions[0]
    style_matches=[style for style in STYLES if has(text,style)]
    if len(style_matches)>1: raise ValueError('escolha apenas um estilo')
    style=style_matches[0] if style_matches else 'anime'
    slow=any(has(text,p) for p in ('devagar','lentamente','lento','lenta'))
    fast=any(has(text,p) for p in ('rapido','rapida','rapidamente','depressa'))
    if slow and fast: raise ValueError('velocidade ambígua')
    speed='devagar' if slow else 'rápido' if fast else 'normal'
    left=any(has(text,p) for p in ('esquerda','esquerdo'))
    right=any(has(text,p) for p in ('direita','direito'))
    if left and right: raise ValueError('lado ambíguo')
    side='esquerda' if left else 'direita'
    # Extract attributes locally after their noun, stopping at the next field.
    attrs={'hair':'azul','shirt':'verde','eyes':'marrom','cut':'curto','smile':True}
    explicit=set()
    for match in re.finditer(r'\b(cabelos?|camisa|camiseta|roupa|olhos?)\b',text):
        noun=match.group(1)
        key='hair' if noun.startswith('cabelo') else 'eyes' if noun.startswith('olho') else 'shirt'
        tail=re.split(r'\b(?:e|com|cabelos?|camisa|camiseta|roupa|olhos?)\b|[,;.]',text[match.end():],maxsplit=1)[0]
        tokens=re.findall(r'\w+',tail)[:4]
        if UNSUPPORTED_COLORS.intersection(tokens):
            raise ValueError('cor não disponível no vocabulário de imagem 0.5: '+', '.join(sorted(UNSUPPORTED_COLORS.intersection(tokens))))
        colors={COLOR_LOOKUP[w] for w in tokens if w in COLOR_LOOKUP}
        if len(colors)>1: raise ValueError('mais de uma cor no campo '+key)
        if colors:
            attrs[key]=colors.pop(); explicit.add(key)
        if key=='hair':
            cuts={w for w in tokens if w in HAIRS}
            if len(cuts)>1: raise ValueError('corte de cabelo ambíguo')
            if cuts: attrs['cut']=cuts.pop(); explicit.add('cut')
    happy=any(has(text,w) for w in ('sorrindo','sorridente','feliz'))
    serious=any(has(text,w) for w in ('serio','seria','neutro','neutra'))
    if happy and serious: raise ValueError('expressão ambígua')
    if serious: attrs['smile']=False; explicit.add('smile')
    elif happy: explicit.add('smile')
    if has(text,'levantados'): raise ValueError('a animação requer pose inicial com braços abaixados')
    visual=f"um personagem estilo {style} com cabelo {attrs['hair']} {attrs['cut']} e olhos {EYE_ADJ.get(attrs['eyes'],attrs['eyes'])} camisa {SHIRT_ADJ.get(attrs['shirt'],attrs['shirt'])} braços abaixados "+('sorrindo' if attrs['smile'] else 'sério')
    movement=f'{ACTIONS[action][0]} {speed} para a {side}'
    return {'style':style,'attributes':attrs,'explicit_attributes':sorted(explicit),
            'action':action,'speed':speed,'side':side,'image_prompt':visual,'motion_prompt':movement}

def require_neutral(drawing):
    Rig(drawing)
    _,objects,paths=parse_scene(drawing)
    for role,expected in [(7,4),(8,5)]:
        matches=[a for _,idx,op,a in objects if op=='COMP' and paths[idx][-1:]==(role,)]
        if len(matches)!=1 or matches[0][0]!=expected:
            raise ValueError('personagem sem pose inicial neutra compatível')

def demo_image(plan,seed):
    return styled_example(random.Random(seed),COLORS,plan['style'],neutral_arms=True,attributes=plan['attributes'])['drawing']

def demo_motion(plan,seed):
    return sample(random.Random(seed),plan['action'],plan['speed'],plan['side'])['clip']

def neural_image(plan,path,seed,threads,attempts,temperature):
    import torch
    from modelo import Model
    from gerar import generate
    torch.set_num_threads(threads); torch.manual_seed(seed)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['vocab']!=VOCAB: raise ValueError('checkpoint Image incompatível')
    model=Model(**ck['config']); model.load_state_dict(ck['model']); model.eval()
    last=None
    for i in range(attempts):
        try:
            drawing=generate(model,plan['image_prompt'],temperature if i==0 or temperature>0 else 0.7)
            require_neutral(drawing)
            return drawing
        except ValueError as exc: last=exc
    raise ValueError(f'Image não produziu personagem rigável em {attempts} tentativa(s): {last}')

def neural_motion(plan,path,threads):
    import torch
    from motion_model import load,decode_clip
    from motion import features
    torch.set_num_threads(threads)
    model,_=load(path); model.eval()
    with torch.no_grad():
        result=model(torch.tensor([features(plan['motion_prompt'])],dtype=torch.float32))[0]
    if not torch.isfinite(result).all(): raise ValueError('Motion produziu saída não finita')
    return decode_clip(result.tolist())

def run(prompt, *, demo=False, fallback=False, image_model=None, motion_model=None,
        seed=42, threads=4, attempts=3, temperature=0.0, drawing=None):
    if type(threads) is not int or not 1<=threads<=64 or type(attempts) is not int or not 1<=attempts<=10:
        raise ValueError('threads ou tentativas fora dos limites')
    if not math.isfinite(temperature) or not 0<=temperature<=2: raise ValueError('temperatura inválida')
    plan=parse_prompt(prompt)
    sources={}; warnings=[]
    if drawing is not None:
        require_neutral(drawing); sources['image']='provided'
        warnings.append('Desenho fornecido: atributos visuais do prompt não são aplicados.')
    elif demo:
        drawing=demo_image(plan,seed); sources['image']='procedural'
    else:
        try:
            drawing=neural_image(plan,image_model,seed,threads,attempts,temperature)
            sources['image']='neural'
        except (OSError,ValueError,RuntimeError,ImportError,KeyError,TypeError) as exc:
            if not fallback: raise
            warnings.append('Image: '+str(exc)); drawing=demo_image(plan,seed); sources['image']='procedural-fallback'
    if demo:
        clip=demo_motion(plan,seed); sources['motion']='procedural'
    else:
        try:
            clip=neural_motion(plan,motion_model,threads); sources['motion']='neural'
        except (OSError,ValueError,RuntimeError,ImportError,KeyError,TypeError) as exc:
            if not fallback: raise
            warnings.append('Motion: '+str(exc)); clip=demo_motion(plan,seed); sources['motion']='procedural-fallback'
    require_neutral(drawing)
    return drawing,validate(clip),{'prompt':prompt,'plan':plan,'sources':sources,'warnings':warnings,'seed':seed,
                                  'image_model':str(image_model) if image_model else None,'motion_model':str(motion_model) if motion_model else None}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt'); p.add_argument('--demo',action='store_true')
    p.add_argument('--fallback-demo',action='store_true')
    p.add_argument('--image-model',type=Path,default=Path('checkpoints/modelo-v05.pt'))
    p.add_argument('--motion-model',type=Path,default=Path('checkpoints/motion.pt'))
    p.add_argument('--drawing',type=Path); p.add_argument('--out',type=Path,default=Path('animacao.svg'))
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--attempts',type=int,default=3); p.add_argument('--temperature',type=float,default=0)
    p.add_argument('--size',type=int,default=512); p.add_argument('--fps',type=int,default=24)
    p.add_argument('--frames',type=Path); p.add_argument('--loop',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    a=p.parse_args()
    try:
        if a.plan_only:
            print(json.dumps(parse_prompt(a.prompt),ensure_ascii=False,indent=2)); return
        if a.out.suffix.lower()!='.svg' or not 1<=a.size<=8192 or not 1<=a.fps<=60:
            raise ValueError('saída deve ser .svg, resolução 1–8192 e fps 1–60')
        drawing,clip,meta=run(a.prompt,demo=a.demo,fallback=a.fallback_demo,
            image_model=a.image_model,motion_model=a.motion_model,seed=a.seed,
            threads=a.threads,attempts=a.attempts,temperature=a.temperature,
            drawing=a.drawing.read_text(encoding='utf8') if a.drawing else None)
        svg=animate_svg(drawing,clip,a.size,a.loop)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(svg,encoding='utf8')
        a.out.with_suffix('.txt').write_text(drawing,encoding='utf8')
        a.out.with_suffix('.motion.json').write_text(json.dumps(clip,ensure_ascii=False,indent=2),encoding='utf8')
        a.out.with_suffix('.meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
        if a.frames: print('quadros:',write_frames(drawing,clip,a.frames,a.fps,a.size))
        for warning in meta['warnings']: print('AVISO:',warning,file=sys.stderr)
        print(json.dumps(meta['sources'],ensure_ascii=False),a.out)
    except (ValueError,OSError,RuntimeError,ImportError,KeyError,TypeError) as exc: p.error(str(exc))
if __name__=='__main__': main()
