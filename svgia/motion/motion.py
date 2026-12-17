"""Motion protocol, synthetic curriculum and SVG animation. No PyTorch required."""
import argparse
import json
import math
import random
import re
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement
from .rig import Rig, LIMITS, finite, fmt, tag
from svgia.vector.estilos import STYLES, styled_example
from svgia.vector.vetor import COLORS

JOINTS=tuple(LIMITS)
FRAMES=9
DIM=len(JOINTS)+2
BOUNDS=tuple(LIMITS.values())+((-255,255),(-255,255))
ACTIONS={
    'acenar':('acenar','dar tchau','acene'),
    'caminhar':('caminhar','andar','caminhe'),
    'correr':('correr','corra','dar uma corrida'),
    'pular':('pular','saltar','pule'),
    'dancar':('dançar','dance','fazer uma dança'),
    'inclinar':('inclinar a cabeça','incline a cabeça','balançar a cabeça'),
}
SPEEDS={'devagar':1.5,'normal':1.0,'rápido':0.7}
SIDES=('esquerda','direita')
MIN_DURATION=0.5
MAX_DURATION=8.0
WORDS=tuple(sorted(set(re.findall(r'[^\W\d_]+',' '.join(
    [p for variants in ACTIONS.values() for p in variants]+list(SPEEDS)+list(SIDES)+
    ['personagem','por','favor','para','a','o','um','uma','com','mão','lado','movimento']),flags=re.UNICODE))))

def features(prompt):
    words=set(re.findall(r'[^\W\d_]+',prompt.lower(),flags=re.UNICODE))
    return [float(word in words) for word in WORDS]

def validate(clip):
    if not isinstance(clip,dict) or set(clip)!={'duration','frames'}:
        raise ValueError('clip exige duration e frames')
    duration=finite(clip['duration'],MIN_DURATION,MAX_DURATION)
    frames=clip['frames']
    if not isinstance(frames,list) or len(frames)!=FRAMES:
        raise ValueError(f'clip exige {FRAMES} quadros-chave')
    result=[]
    for row in frames:
        if not isinstance(row,list) or len(row)!=DIM: raise ValueError('quadro inválido')
        result.append([finite(x,*bounds) for x,bounds in zip(row,BOUNDS)])
    return {'duration':duration,'frames':result}

def sample(r,action=None,speed=None,side=None):
    action=action or r.choice(tuple(ACTIONS))
    speed=speed or r.choice(tuple(SPEEDS))
    side=side or r.choice(SIDES)
    sign=1 if side=='direita' else -1
    amp=r.uniform(0.85,1.10)
    base={'acenar':2.4,'caminhar':3.0,'correr':1.8,'pular':1.4,'dancar':3.2,'inclinar':2.0}[action]
    duration=base*SPEEDS[speed]*r.uniform(0.95,1.05)
    frames=[]
    for i in range(FRAMES):
        u=i/(FRAMES-1); phase=2*math.pi*u
        s=math.sin(phase); lift=math.sin(math.pi*u)
        a={}; dx=dy=0
        hand='direito' if sign==1 else 'esquerdo'
        if action=='acenar':
            # In SVG, negative rotation raises the screen-right arm outward.
            a['ombro-'+hand]=-sign*95*lift
            a['cotovelo-'+hand]=-sign*(35+25*math.sin(phase*2))*lift
            a['cabeca']=-sign*8*lift
        elif action in ('caminhar','correr'):
            stride=35 if action=='correr' else 23
            a.update({'quadril-esquerdo':stride*s,'quadril-direito':-stride*s,
                      'joelho-esquerdo':-35*max(0,-s),'joelho-direito':-35*max(0,s),
                      'ombro-esquerdo':-stride*s,'ombro-direito':stride*s})
            dx=sign*65*(u-0.5); dy=-abs(s)*(5 if action=='correr' else 2)
        elif action=='pular':
            dy=-48*lift**2
            for h,d in [('esquerdo',1),('direito',-1)]:
                a['quadril-'+h]=d*18*lift
                a['joelho-'+h]=-35*lift
                a['ombro-'+h]=d*65*lift
        elif action=='dancar':
            a.update({'raiz':9*s,'cabeca':-12*s,'ombro-esquerdo':50*lift+20*s,
                      'ombro-direito':-50*lift+20*s,'cotovelo-esquerdo':45*lift,
                      'cotovelo-direito':-45*lift,'quadril-esquerdo':15*s,'quadril-direito':-15*s})
            dx=12*s; dy=-6*abs(s)
        else:
            a['cabeca']=sign*30*lift
        frames.append([round(amp*a.get(j,0),4) for j in JOINTS]+[round(dx,4),round(dy,4)])
    prompt=f'{r.choice(ACTIONS[action])} {speed} para a {side}'
    return {'prompt':prompt,'clip':validate({'duration':duration,'frames':frames})}

def interpolate(clip,t):
    clip=validate(clip)
    t=finite(t,0,clip['duration'])
    x=t/clip['duration']*(FRAMES-1)
    i=min(int(x),FRAMES-2); alpha=x-i
    a,b=clip['frames'][i:i+2]
    row=[p+(q-p)*alpha for p,q in zip(a,b)]
    return dict(zip(JOINTS,row[:-2])),tuple(row[-2:])

def animate_svg(drawing,clip,size=512,loop=False):
    clip=validate(clip)
    rig=Rig(drawing,size)
    # Root translation gets a separate wrapper to preserve rotation order.
    person=rig.joints['raiz'][0]
    index=list(rig.root).index(person)
    rig.root.remove(person)
    wrapper=Element(tag('g'),{'id':'motion-translation'})
    wrapper.append(person); rig.root.insert(index,wrapper)
    frames=clip['frames']
    def animation(node,kind,values):
        SubElement(node,tag('animateTransform'),{
            'attributeName':'transform','type':kind,'values':';'.join(values),
            'keyTimes':';'.join(fmt(i/(FRAMES-1)) for i in range(FRAMES)),
            'dur':fmt(clip['duration'])+'s','calcMode':'linear',
            'repeatCount':'indefinite' if loop else '1','fill':'freeze'})
    for i,name in enumerate(JOINTS):
        node,pivot=rig.joints[name]
        # Replace the static rotation with the first keyframe.
        from .rig import rotate
        node.set('transform',rotate(frames[0][i],pivot))
        animation(node,'rotate',[' '.join(fmt(x) for x in (row[i],*pivot)) for row in frames])
    wrapper.set('transform','translate('+ ' '.join(fmt(x) for x in frames[0][-2:])+')')
    animation(wrapper,'translate',[' '.join(fmt(x) for x in row[-2:]) for row in frames])
    return rig.svg()

def write_frames(drawing,clip,folder,fps=24,size=512):
    clip=validate(clip)
    if type(fps) is not int or not 1<=fps<=60: raise ValueError('fps inválido')
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    rig=Rig(drawing,size)
    count=math.ceil(clip['duration']*fps)
    for i in range(count+1):
        angles,xy=interpolate(clip,min(i/fps,clip['duration']))
        (folder/f'frame-{i:04}.svg').write_text(rig.set_pose(angles,xy).svg(),encoding='utf8')
    return count+1

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=10000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,default=Path('data/motion.jsonl'))
    p.add_argument('--demo',choices=tuple(ACTIONS))
    p.add_argument('--drawing',type=Path)
    p.add_argument('--style',choices=STYLES,default='anime')
    p.add_argument('--svg',type=Path,default=Path('movimento.svg'))
    p.add_argument('--clip',type=Path,help='JSON de movimento existente')
    p.add_argument('--frames',type=Path)
    p.add_argument('--fps',type=int,default=24)
    p.add_argument('--loop',action='store_true')
    a=p.parse_args()
    rng=random.Random(a.seed)
    if a.demo or a.clip:
        clip=validate(json.loads(a.clip.read_text(encoding='utf8'))) if a.clip else sample(rng,a.demo)['clip']
        drawing=a.drawing.read_text(encoding='utf8') if a.drawing else styled_example(random.Random(a.seed),COLORS,a.style,neutral_arms=True)['drawing']
        a.svg.parent.mkdir(parents=True,exist_ok=True)
        a.svg.write_text(animate_svg(drawing,clip,loop=a.loop),encoding='utf8')
        a.svg.with_suffix('.motion.json').write_text(json.dumps(clip,ensure_ascii=False,indent=2),encoding='utf8')
        if a.frames: print('quadros:',write_frames(drawing,clip,a.frames,a.fps))
        print(a.svg)
    else:
        if a.count<1: p.error('--count deve ser positivo')
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open('w',encoding='utf8') as f:
            for _ in range(a.count): f.write(json.dumps(sample(rng),ensure_ascii=False)+'\n')
        print(a.out)
if __name__=='__main__': main()
