"""SVGIA 0.6: deterministic 2D rigid-joint rig, independent of PyTorch.

Only known compact limb components are riggable. The input is the numeric
drawing protocol, never arbitrary SVG. Limb silhouettes are replaced with
jointed vector segments in the rigged output; the source drawing is unchanged.
"""
import argparse
import json
import math
from pathlib import Path
from random import Random
from xml.etree.ElementTree import Element, SubElement, fromstring, tostring, register_namespace
from svgia.vector.vetor import parse_scene, render, PART_NAMES, COLORS
from svgia.vector.estilos import STYLES, styled_example

NS='http://www.w3.org/2000/svg'
register_namespace('',NS)
def tag(name): return '{'+NS+'}'+name

LIMITS={
    'raiz':(-180,180), 'cabeca':(-45,45),
    'ombro-esquerdo':(-180,180), 'ombro-direito':(-180,180),
    'cotovelo-esquerdo':(-150,150), 'cotovelo-direito':(-150,150),
    'quadril-esquerdo':(-100,100), 'quadril-direito':(-100,100),
    'joelho-esquerdo':(-120,120), 'joelho-direito':(-120,120),
}

def finite(value,lo,hi):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError(f'valor deve estar entre {lo} e {hi}')
    return float(value)

def fmt(x): return f'{x:.6f}'.rstrip('0').rstrip('.') or '0'
def rotate(angle,pivot):
    return 'rotate('+ ' '.join(fmt(v) for v in (angle,*pivot))+')'

def line(parent,a,b,width,color):
    SubElement(parent,tag('line'),dict(x1=str(a[0]),y1=str(a[1]),x2=str(b[0]),y2=str(b[1]),
        stroke=color, **{'stroke-width':str(width),'stroke-linecap':'round'}))

def ellipse(parent,x,y,rx,ry,color):
    SubElement(parent,tag('ellipse'),dict(cx=str(x),cy=str(y),rx=str(rx),ry=str(ry),fill=color))

class Rig:
    def __init__(self,drawing,size=512):
        palette,objects,paths=parse_scene(drawing)
        self.root=fromstring(render(drawing,size))
        self.nodes={n.get('id'):n for n in self.root.iter() if n.get('id')}
        self.joints={}
        def group(role):
            node=self.nodes.get('g-'+PART_NAMES[role])
            if node is None: raise ValueError('parte ausente: '+PART_NAMES[role])
            return node
        def comp(role,ids,only=False):
            matches=[(idx,a) for _,idx,op,a in objects
                     if paths[idx] and paths[idx][-1]==role and op=='COMP' and a[0] in ids]
            direct=[idx for _,idx,_,_ in objects if paths[idx] and paths[idx][-1]==role]
            if len(matches)!=1 or (only and len(direct)!=1):
                raise ValueError('componente incompatível: '+PART_NAMES[role])
            idx,a=matches[0]
            return self.nodes[f'o{idx:03}'],a
        def color(i): return '#%02x%02x%02x'%palette[i]
        def joint(name,node,pivot):
            node.set('data-joint',name)
            self.joints[name]=(node,tuple(pivot))
        person=group(0)
        head=group(1)
        _,face=comp(1,(10,16,17))
        _,left=comp(9,(8,),True)
        _,right=comp(10,(8,),True)
        joint('raiz',person,((left[1]+right[1])/2,(left[2]+right[2])/2))
        joint('cabeca',head,(face[1],face[2]+25*face[4]/16))
        for role,side,sign in [(7,'esquerdo',-1),(8,'direito',1)]:
            node,a=comp(role,(4,6) if sign==-1 else (5,7),True)
            kind,x,y,sx,sy,rot,c1,c2=a
            # Keep the original component placement/scale/rotation wrapper.
            # Joint coordinates below are local to that wrapper.
            for child in list(node): node.remove(child)
            raised=kind in (6,7)
            shoulder=(0,8)
            elbow=(sign*(23 if raised else 13),-10 if raised else 29)
            wrist=(sign*(33 if raised else 13),-45 if raised else 54)
            upper=SubElement(node,tag('g'),{'id':'j-ombro-'+side})
            line(upper,shoulder,elbow,13,color(c1))
            lower=SubElement(upper,tag('g'),{'id':'j-cotovelo-'+side})
            line(lower,elbow,wrist,11,color(c1))
            ellipse(lower,*wrist,7,8,color(c1))
            joint('ombro-'+side,upper,shoulder)
            joint('cotovelo-'+side,lower,elbow)
        for role,side in [(9,'esquerdo'),(10,'direito')]:
            node,a=comp(role,(8,),True)
            for child in list(node): node.remove(child)
            upper=SubElement(node,tag('g'),{'id':'j-quadril-'+side})
            line(upper,(0,0),(0,30),16,color(a[6]))
            lower=SubElement(upper,tag('g'),{'id':'j-joelho-'+side})
            line(lower,(0,30),(0,61),15,color(a[6]))
            ellipse(lower,0,64,12,6,color(a[7]))
            joint('quadril-'+side,upper,(0,0))
            joint('joelho-'+side,lower,(0,30))
        self.set_pose({})

    def set_pose(self,angles,translation=(0,0)):
        """Set absolute relative-to-rest angles, not incremental rotations."""
        if not isinstance(angles,dict) or set(angles)-self.joints.keys():
            raise ValueError('articulação desconhecida')
        if not isinstance(translation,(tuple,list)) or len(translation)!=2:
            raise ValueError('translação deve ter dois valores')
        dx,dy=(finite(x,-255,255) for x in translation)
        # Validate every parameter before mutating the SVG.
        validated={name:finite(angles.get(name,0),*LIMITS[name]) for name in self.joints}
        for name,(node,pivot) in self.joints.items():
            transform=rotate(validated[name],pivot)
            if name=='raiz': transform=f'translate({fmt(dx)} {fmt(dy)}) '+transform
            node.set('transform',transform)
        return self

    def svg(self): return tostring(self.root,encoding='unicode')

    def metadata(self):
        return {'version':1,'coordinates':'SVG local, positive rotation clockwise',
                'joints':{name:{'pivot':list(pivot),'limits':list(LIMITS[name]),
                   'svg_id':node.get('id')} for name,(node,pivot) in self.joints.items()}}

POSES={
    'repouso':{},
    'aceno':{'ombro-direito':-65,'cotovelo-direito':-50,'cabeca':-8},
    'passo':{'quadril-esquerdo':25,'quadril-direito':-25,
             'joelho-esquerdo':-25,'joelho-direito':35,
             'ombro-esquerdo':-20,'ombro-direito':20},
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drawing',type=Path,help='arquivo .txt de comandos SVGIA')
    p.add_argument('--style',choices=STYLES,default='anime')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--size',type=int,default=512)
    p.add_argument('--out',type=Path,default=Path('rig-demo'))
    p.add_argument('--angle',action='append',default=[],help='nome=graus; pode repetir')
    a=p.parse_args()
    drawing=a.drawing.read_text(encoding='utf8') if a.drawing else styled_example(Random(a.seed),COLORS,a.style)['drawing']
    custom={}
    try:
        for value in a.angle:
            name,angle=value.split('=',1); custom[name]=float(angle)
        rig=Rig(drawing,a.size)
        if custom: rig.set_pose(custom)
    except ValueError as exc: p.error(str(exc))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'original.svg').write_text(render(drawing,a.size),encoding='utf8')
    (a.out/'drawing.txt').write_text(drawing,encoding='utf8')
    (a.out/'rig.json').write_text(json.dumps(rig.metadata(),ensure_ascii=False,indent=2),encoding='utf8')
    for name,pose in POSES.items():
        (a.out/(name+'.svg')).write_text(rig.set_pose(pose).svg(),encoding='utf8')
    if custom: (a.out/'personalizado.svg').write_text(rig.set_pose(custom).svg(),encoding='utf8')
    print(f'{len(rig.joints)} articulações; arquivos em {a.out}')
if __name__=='__main__': main()
