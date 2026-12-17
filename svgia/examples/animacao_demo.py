"""Manual keyframes. This is renderer-side animation, not learned motion."""
from pathlib import Path
from xml.etree.ElementTree import fromstring, SubElement, tostring, register_namespace
from svgia.vector.vetor import render


def main():
    NS='http://www.w3.org/2000/svg'; register_namespace('',NS)
    scene='PAL 3 173 216 237 94 170 97 228 132 57 LAYER 0 RECT 0 0 255 255 0 RECT 0 195 255 60 1 LAYER 1 CIRCLE 40 150 20 2 <END>'
    root=fromstring(render(scene))
    ball=next(o for o in root if o.get('id')=='o002')
    SubElement(ball,f'{{{NS}}}animateTransform',{'attributeName':'transform','type':'translate','values':'0 0;80 -100;160 0;80 -100;0 0','keyTimes':'0;0.25;0.5;0.75;1','dur':'4s','repeatCount':'indefinite'})
    Path('animacao.svg').write_text(tostring(root,encoding='unicode'),encoding='utf8')
    print('animacao.svg — abra em um navegador')


if __name__ == '__main__':
    main()
