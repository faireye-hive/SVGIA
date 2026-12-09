"""Fixed, numeric-only vector components. Scale 16 = native size.

The library contains geometry, not images; all paths remain editable SVG.
Each tuple is (primitive, local coordinates, color slot).
"""
from xml.etree.ElementTree import SubElement

def arm(sign, raised):
    if raised:
        points=[0,0,sign*14,-6,sign*24,-28,sign*32,-44,
                sign*45,-33,sign*22,13,0,16]
        hand=[sign*33,-45,7,8]
    else:
        points=[0,0,sign*18,5,sign*22,32,sign*19,53,
                sign*6,58,sign*6,24,0,16]
        hand=[sign*13,54,7,8]
    return [('PATH2',points,0),('ELLIPSE',hand,0)]

NAMES=('olho','cabelo','sorriso','boca-neutra','braco-esquerdo-baixo',
       'braco-direito-baixo','braco-esquerdo-alto','braco-direito-alto',
       'perna','tronco','cabeca')
TEMPLATES=(
    [('ELLIPSE',[0,0,8,6],0),('ELLIPSE',[0,0,4,5],1)],
    [('PATH3',[-31,2,-43,-48,3,-48,19,-30,38,-26,37,-9,30,5,17,-12,-11,-18,-31,2],0)],
    [('CURVE',[-9,-3,-3,11,4,11,9,-3],0)],
    [('ELLIPSE',[0,0,6,2],0)],
    arm(-1,False),arm(1,False),arm(-1,True),arm(1,True),
    [('RECT',[-8,0,16,61],0),('ELLIPSE',[0,64,12,6],1)],
    [('PATH2',[-25,0,-35,15,-31,46,-23,54,8,60,32,55,29,7],0)],
    [('RECT',[-8,25,16,23],0),('ELLIPSE',[0,0,31,33],0)],
)
COMP_COUNT=len(TEMPLATES)

def translated(kind,x,y,c1,c2):
    """Expand an unscaled, unrotated component into original protocol commands."""
    for op,coords,slot in TEMPLATES[kind]:
        args=list(coords)
        if op in ('RECT','ELLIPSE'):
            args[0]+=x; args[1]+=y
        else:
            args=[value+(x if i%2==0 else y) for i,value in enumerate(args)]
        yield op, [*args,(c1,c2)[slot]]

def add_component(parent, attrs, a, palette, add_primitive):
    kind,x,y,sx,sy,rot,c1,c2=a
    # No arbitrary strings from model output. All transformations are bounded numbers.
    group=SubElement(parent,'g',{'id':attrs['id'],
        'data-component':NAMES[kind],
        'transform':f'translate({x} {y}) rotate({rot*360/256:g}) scale({sx/16:g} {sy/16:g})'})
    for op,coords,slot in TEMPLATES[kind]:
        color=(c1,c2)[slot]
        add_primitive(group,op,coords,{'fill':'#%02x%02x%02x'%palette[color]})
