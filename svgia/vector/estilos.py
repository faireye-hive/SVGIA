"""Small procedural style curriculum. No neural inference in this module."""
from random import Random

STYLES=('cartoon','chibi','anime')
HAIRS=('curto','longo','espetado')
STYLE_CONFIG={
    # head y, head scale x/y, eye id, eye scale, torso y/scale, leg y/scale
    'cartoon':(61,16,16,20,16,105,16,153,16),
    'chibi':(69,20,19,12,19,121,12,157,11),
    'anime':(53,15,17,11,15,101,16,153,19),
}
HAIR_IDS={'curto':13,'longo':14,'espetado':15}

def styled_example(r,colors,style=None,neutral_arms=False,attributes=None):
    style=r.choice(STYLES) if style is None else style
    if style not in STYLES: raise ValueError('estilo inválido')
    hair,shirt,eyes=r.sample(list(colors),3)
    cut=r.choice(HAIRS)
    smile=r.choice((True,False))
    raised=r.choice((True,False))
    if neutral_arms: raised=False
    if attributes is not None:
        hair=attributes.get('hair',hair); shirt=attributes.get('shirt',shirt); eyes=attributes.get('eyes',eyes)
        cut=attributes.get('cut',cut); smile=attributes.get('smile',smile)
        if any(c not in colors for c in (hair,shirt,eyes)) or cut not in HAIRS or type(smile) is not bool:
            raise ValueError('atributos visuais inválidos')
    skin=r.choice([(245,210,178),(211,159,116),(145,97,72)])
    x=128+r.randint(-5,5)
    hy,hx,hs,eye,es,ty,ts,ly,ls=STYLE_CONFIG[style]
    # Two colours per component; shadows and highlights have their own slots.
    dark=lambda rgb: tuple(round(c*0.78) for c in rgb)
    light=lambda rgb: tuple(round(c+(255-c)*0.32) for c in rgb)
    pal=[(242,243,238),skin,colors[hair],colors[shirt],(48,52,73),
         (40,32,40),(255,255,255),(160,75,80),dark(skin),dark(colors[shirt]),
         light(colors[hair]),colors[eyes]]
    out=['PAL',len(pal),*(v for c in pal for v in c)]
    def cmd(op,*args): out.extend([op,*args])
    def part(role): cmd('PART',role)
    def end(): cmd('ENDPART')
    def comp(kind,dx,y,c1,c2=None,sx=16,sy=16,rot=0):
        cmd('COMP',kind,x+dx,y,sx,sy,rot,c1,c1 if c2 is None else c2)
    cmd('LAYER',0); cmd('RECT',0,0,255,255,0)
    cmd('LAYER',1); part(0)
    for role,dx in [(9,-11),(10,11)]:
        part(role); comp(8,dx,ly,4,5,sx=14,sy=ls); end()
    for role,sign in [(7,-1),(8,1)]:
        part(role)
        comp((6 if raised else 4)+(sign==1),sign*round(24*ts/16),ty+5,1,sx=ts,sy=ts)
        end()
    part(6)
    comp(9,0,ty,3,sx=ts,sy=ts)
    comp(19,0,ty,9,sx=ts,sy=ts)
    end()
    part(1)
    # Neck before head; keep the face and its features in the same group.
    cmd('RECT',x-7,hy+20,14,max(1,ty-hy-12),1)
    comp(16 if style=='anime' else 17,0,hy,1,5,sx=hx,sy=hs)
    comp(18,0,hy,8,sx=hx,sy=hs)
    part(2)
    comp(HAIR_IDS[cut],0,hy,2,10,sx=hx,sy=hs)
    end()
    for role,sign in [(3,-1),(4,1)]:
        part(role)
        comp(eye,sign*round(14*hx/16),hy+4,6,11,sx=es,sy=es)
        end()
    part(5); comp(2 if smile else 3,0,hy+round(19*hs/16),7,sx=14,sy=14); end()
    end(); end(); cmd('<END>')
    pose='levantados' if raised else 'abaixados'
    mood='sorrindo' if smile else 'sério'
    adj={'vermelho':'vermelha','amarelo':'amarela','roxo':'roxa'}.get(shirt,shirt)
    eyeadj={'vermelho':'vermelhos','azul':'azuis','verde':'verdes','amarelo':'amarelos','roxo':'roxos','laranja':'laranja','rosa':'rosa','marrom':'marrons'}[eyes]
    prompt=f'um personagem estilo {style} com cabelo {hair} {cut} e olhos {eyeadj} camisa {adj} braços {pose} {mood}'
    return {'prompt':prompt,'drawing':' '.join(map(str,out))}

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .vetor import COLORS,render
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',default='previews')
    a=p.parse_args()
    folder=Path(a.out); folder.mkdir(parents=True,exist_ok=True)
    for name in STYLES:
        e=styled_example(Random(a.seed),COLORS,name)
        (folder/(name+'.svg')).write_text(render(e['drawing']),encoding='utf8')
        print(name,len(e['drawing'].split()),e['prompt'])
