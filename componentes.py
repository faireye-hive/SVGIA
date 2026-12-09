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

# Version 0.5: append only; old component IDs retain their exact geometry.
NAMES += ('olho-anime','olho-chibi','cabelo-curto','cabelo-longo',
          'cabelo-espetado','rosto-anime','rosto-chibi','sombra-rosto',
          'sombra-camisa','olho-cartoon','brilho-cabelo')
TEMPLATES += (
    [('PATH2',[-12,0,-8,-12,7,-12,12,0,7,8,-8,8,-12,0],1),
     ('PATH2',[-10,0,-6,-8,6,-8,10,0,6,6,-6,6,-10,0],0),
     ('ELLIPSE',[1,0,4,6],1),('ELLIPSE',[-1,-3,1,2],0)],
    [('ELLIPSE',[0,0,9,12],1),('ELLIPSE',[-3,-5,3,3],0),
     ('ELLIPSE',[3,5,2,2],0)],
    [('PATH3',[-32,5,-42,-44,6,-45,25,-30,38,-20,38,-4,29,9,
              17,-12,-8,-17,-32,5],0),
     ('CURVE',[-24,-24,-8,-39,17,-34,25,-23],1)],
    [('PATH3',[-33,10,-47,-42,8,-49,29,-28,46,-18,37,34,41,49,
              22,40,15,-15,-33,10],0),
     ('CURVE',[-22,-28,-9,-39,14,-34,24,-24],1)],
    [('TRI',[-30,-3,-36,-36,-9,-20],0),
     ('TRI',[-18,-19,1,-50,16,-20],0),
     ('TRI',[8,-18,35,-40,32,6],0),
     ('PATH2',[-32,6,-44,-33,36,-39,33,6,14,-14,-9,-14,-32,6],0),
     ('CURVE',[-18,-20,-8,-31,12,-31,22,-18],1)],
    [('PATH3',[-32,-12,-30,-38,31,-38,32,-12,34,8,19,27,0,34,
              -20,27,-34,10,-32,-12],1),
     ('PATH3',[-30,-12,-28,-36,29,-36,30,-12,32,7,17,25,0,32,
              -18,25,-32,9,-30,-12],0)],
    [('ELLIPSE',[0,0,36,32],1),('ELLIPSE',[0,-1,34,30],0)],
    [('PATH2',[28,-10,31,8,20,25,0,30,17,12,18,1,28,-10],0)],
    [('PATH2',[6,3,21,2,27,2,29,7,31,30,27,52,8,56],0)],
    [('ELLIPSE',[0,0,9,7],1),('ELLIPSE',[0,0,7,5],0),
     ('ELLIPSE',[1,0,3,4],1),('ELLIPSE',[0,-2,1,1],0)],
    [('CURVE',[-20,0,-7,-12,13,-12,23,0],0)],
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
