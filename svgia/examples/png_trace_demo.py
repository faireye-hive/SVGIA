"""Reproduce the PNG→SVG synthetic face benchmark without external assets."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
from svgia.vector.png_to_svg import Settings, convert


def run(out,evaluate=False):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    p=out/'source.png'
    im=Image.new('L',(480,580),255);d=ImageDraw.Draw(im)
    d.ellipse((105,64,375,440),outline=0,width=5)
    d.arc((75,30,405,420),180,359,fill=0,width=8)
    d.line([(75,224),(100,99),(175,54),(214,105),(280,55),(382,118),(405,224)],fill=0,width=6,joint='curve')
    for cx in (172,308):
        d.arc((cx-43,186,cx+43,243),180,360,fill=0,width=5)
        d.arc((cx-43,190,cx+43,247),0,180,fill=0,width=4)
        d.ellipse((cx-19,194,cx+19,240),fill=0)
        d.ellipse((cx-12,199,cx-2,209),fill=255)
        d.arc((cx-46,151,cx+45,183),200,345,fill=0,width=4)
    d.line([(240,242),(226,291),(245,296)],fill=0,width=3,joint='curve')
    d.arc((209,314,271,351),0,180,fill=0,width=4)
    d.line([(188,418),(183,475),(100,518),(45,565)],fill=0,width=5,joint='curve')
    d.line([(292,418),(297,475),(380,518),(435,565)],fill=0,width=5,joint='curve')
    im.save(p)
    reports={}
    for label,settings in [
        ('smooth',Settings(engine='potrace',background='white')),
        ('training',Settings(engine='potrace',background='white',precision=0,grid_scale=2)),
        ('exact',Settings(engine='exact',background='white')),
    ]:
        svg,report=convert(p,settings,evaluate)
        (out/(label+'.svg')).write_text(svg+'\n',encoding='utf-8')
        reports[label]=report
    (out/'report.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf-8')
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out');parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run(args.out,args.evaluate),indent=2))
