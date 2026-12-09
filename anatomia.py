"""Synthetic articulated character examples, no external dependencies."""
def character_example(r, colors):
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
    def ellipse(dx,y,rx,ry,c): cmd('ELLIPSE',x+dx,y,rx,ry,c)
    def rect(dx,y,w,h,c): cmd('RECT',x+dx,y,w,h,c)
    def path(op,points,c):
        cmd(op,*(x+v if i%2==0 else v for i,v in enumerate(points)),c)
    cmd('LAYER',0); rect(-x,0,255,255,0)
    cmd('LAYER',1); part(0)
    for role,dx in [(9,-20),(10,4)]:
        part(role); rect(dx,153,16,61,4); ellipse(dx+8,217,12,6,5); end()
    for role,sign in [(7,-1),(8,1)]:
        part(role)
        # Arms are closed cubic silhouettes, attached at the shoulder.
        if raised:
            path('PATH2',[sign*24,111,sign*38,105,sign*48,83,sign*56,67,
                          sign*69,78,sign*46,124,sign*24,127],1)
            ellipse(sign*57,66,7,8,1)
        else:
            path('PATH2',[sign*24,111,sign*42,116,sign*46,143,sign*43,164,
                          sign*30,169,sign*30,135,sign*24,127],1)
            ellipse(sign*37,165,7,8,1)
        end()
    part(6)
    path('PATH2',[-25,105,-35,120,-31,151,-23,159,8,165,32,160,29,112],3)
    end()
    part(1)
    rect(-8,86,16,23,1); ellipse(0,61,31,33,1)
    part(2)
    path('PATH3',[-31,63,-43,13,3,13,19,31,38,35,37,52,30,66,
                  17,49,-11,43,-31,63],2)
    end()
    for role,dx in [(3,-12),(4,12)]:
        part(role); ellipse(dx,62,8,6,6); ellipse(dx,62,4,5,5); end()
    part(5)
    if smile: path('CURVE',[-9,77,-3,91,4,91,9,77],7)
    else: ellipse(0,80,6,2,7)
    end(); end(); end()
    cmd('<END>')
    pose='levantados' if raised else 'abaixados'
    mood='sorrindo' if smile else 'sério'
    adj={'vermelho':'vermelha','amarelo':'amarela','roxo':'roxa'}.get(shirt,shirt)
    prompt=f'um personagem com cabelo {hair} e camisa {adj} com braços {pose} {mood}'
    return {'prompt':prompt,'drawing':' '.join(map(str,out))}
