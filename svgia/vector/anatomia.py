"""Synthetic character curriculum with equivalent raw and compact geometry."""
from .componentes import translated

def character_example(r, colors, compact=True):
    hair, shirt = r.sample(list(colors), 2)
    raised = r.choice([False, True])
    smile = r.choice([False, True])
    x = 128+r.randint(-9,9)
    skin = r.choice([(245,210,178),(211,159,116),(145,97,72)])
    pal = [(242,243,238), skin, colors[hair], colors[shirt],
           (48,52,73), (38,32,34), (255,255,255), (160,75,80)]
    out = ['PAL',len(pal),*(v for c in pal for v in c)]
    def cmd(op,*a): out.extend([op,*a])
    def part(role): cmd('PART',role)
    def end(): cmd('ENDPART')
    def component(kind,dx,y,c1,c2=None):
        if c2 is None: c2=c1
        if compact:
            cmd('COMP',kind,x+dx,y,16,16,0,c1,c2)
        else:
            for op,args in translated(kind,x+dx,y,c1,c2): cmd(op,*args)
    cmd('LAYER',0); cmd('RECT',0,0,255,255,0)
    cmd('LAYER',1); part(0)
    for role,dx in [(9,-12),(10,12)]:
        part(role); component(8,dx,153,4,5); end()
    for role,sign in [(7,-1),(8,1)]:
        part(role); component((6 if raised else 4)+(sign==1),sign*24,111,1); end()
    part(6); component(9,0,105,3); end()
    part(1); component(10,0,61,1)
    part(2); component(1,0,61,2); end()
    for role,dx in [(3,-12),(4,12)]:
        part(role); component(0,dx,62,6,5); end()
    part(5)
    if smile: component(2,0,80,7)
    else: cmd('ELLIPSE',x,80,6,2,7)
    end(); end(); end()
    cmd('<END>')
    pose='levantados' if raised else 'abaixados'
    mood='sorrindo' if smile else 'sério'
    adj={'vermelho':'vermelha','amarelo':'amarela','roxo':'roxa'}.get(shirt,shirt)
    prompt=f'um personagem com cabelo {hair} e camisa {adj} com braços {pose} {mood}'
    return {'prompt':prompt,'drawing':' '.join(map(str,out))}
