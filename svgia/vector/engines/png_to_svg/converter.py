"""Trace monochrome PNGs into editable SVG paths; optionally measure raster fidelity.

Pillow + NumPy for image I/O. Optional system libpotrace for smooth Bézier
curves. Exact mode uses a pixel-boundary algorithm and needs no native tracer.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes as C
from ctypes.util import find_library
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache

from PIL import Image, ImageFilter
import numpy as np

from ..vec1 import codec as vec
from ..vec2 import codec as vec2

Q='{'+vec.NS+'}'
MAX_PIXELS=16_000_000
MAX_EDGES=500_000
MAX_FILES=10_000


def fail(s):raise ValueError(s)


@dataclass(frozen=True)
class Settings:
    engine:str='auto'
    threshold:str|int='auto'
    invert:bool=False
    max_side:int=0
    background:str='transparent'
    despeckle:int=0
    smooth:float=1.0
    tolerance:float=.2
    precision:int=2
    grid_scale:int=1
    compound:bool=False
    thickness:float=0.0
    rounding:float=0.0

    def __post_init__(self):
        if self.engine not in ('auto','potrace','exact'):fail('motor inválido')
        if self.threshold!='auto' and (type(self.threshold)is not int or not 0<=self.threshold<=255):fail('threshold deve ser auto ou inteiro 0–255')
        if not 0<=self.max_side<=8192:fail('max-side inválido')
        if self.background not in ('transparent','white'):fail('fundo inválido')
        if not 0<=self.despeckle<=100_000:fail('despeckle inválido')
        if not math.isfinite(self.smooth) or not 0<=self.smooth<=1.334:fail('smooth fora de 0–1.334')
        if not math.isfinite(self.tolerance) or not 0<=self.tolerance<=10:fail('tolerance fora de 0–10')
        if type(self.grid_scale)is not int or self.grid_scale not in (1,2,4,8):fail('grid-scale deve ser 1, 2, 4 ou 8')
        if type(self.precision)is not int or not 0<=self.precision<=6:fail('precision fora de 0–6')
        if not math.isfinite(self.thickness) or not -8<=self.thickness<=8:fail('thickness fora de -8–8 pixels')
        if not math.isfinite(self.rounding) or not 0<=self.rounding<=4:fail('rounding fora de 0–4 pixels')


def otsu(gray):
    """Choose a threshold on [0,255]; for constant input use the midpoint."""
    hist=np.bincount(gray.reshape(-1),minlength=256).astype(np.float64)
    if np.count_nonzero(hist)==1:return 127
    weight=np.cumsum(hist); total=weight[-1]
    cumulative=np.cumsum(hist*np.arange(256))
    numerator=(cumulative[-1]*weight-cumulative*total)**2
    denom=weight*(total-weight)
    scores=np.divide(numerator,denom,out=np.zeros_like(numerator),where=denom>0)
    # Equal maxima commonly occur for binary input; use center of the plateau.
    return int(np.flatnonzero(scores==scores.max()).mean())


def image_gray(path,settings):
    """Read PNG, composite transparency appropriately, keep source size."""
    with Image.open(path) as im:
        if im.format!='PNG':fail('apenas PNG é aceito')
        if getattr(im,'n_frames',1)!=1:fail('PNG animado não é aceito')
        w,h=im.size
        if w<1 or h<1 or w*h>MAX_PIXELS:fail('PNG excede limite de 16 megapixels')
        rgba=im.convert('RGBA')
    base=Image.new('RGBA',rgba.size,(0,0,0,255) if settings.invert else (255,255,255,255))
    base=Image.alpha_composite(base,rgba).convert('L')
    if settings.max_side and max(base.size)>settings.max_side:
        base.thumbnail((settings.max_side,settings.max_side),Image.Resampling.LANCZOS)
    gray=np.asarray(base,dtype=np.uint8)
    if settings.invert:gray=255-gray
    threshold=otsu(gray) if settings.threshold=='auto' else settings.threshold
    # Alpha zero maps to white even when tracing inverse foreground.
    return gray,(w,h),threshold


def image_mask(path,settings):
    gray,size,threshold=image_gray(path,settings)
    return np.ascontiguousarray(gray<=threshold),size,threshold


def refine_mask(mask, settings, gray=None, threshold=127):
    """Adjust black-region width and regularize local irregularities.

    Units are pixels of the thresholded input (after max_side). The width
    adjustment is a total delta, split across the two edges of a line.
    Supersampling limits quantization for small, low-resolution line art.
    """
    if not settings.thickness and not settings.rounding:
        return mask, 1
    h,w=mask.shape
    factor=min(4,max(1,math.isqrt(MAX_PIXELS//(h*w))))
    # Retain the original aspect ratio and avoid creating ink in an empty image.
    if not mask.any():
        return np.zeros((h*factor,w*factor),dtype=bool),factor
    # Interpolate original luminance, not stair-stepped binary edges. This
    # preserves subpixel information from antialiased source artwork.
    if gray is None:gray=np.where(mask,0,255).astype(np.uint8)
    work=Image.fromarray(gray).resize(
        (w*factor,h*factor),Image.Resampling.LANCZOS)
    if settings.rounding:
        # Low-pass regularization smooths short contour oscillations, not
        # semantic anatomy. Some tiny marks may disappear at high strengths.
        work=work.filter(ImageFilter.GaussianBlur(settings.rounding*factor))
    ink=np.asarray(work)<=threshold
    if settings.thickness and ink.any():
        try:
            from scipy.ndimage import distance_transform_edt
        except ImportError:
            fail('thickness exige SciPy: python -m pip install scipy')
        radius=math.floor(abs(settings.thickness)*factor/2+0.5)
        if settings.thickness>0:
            # Isotropic dilation, including diagonal directions.
            ink=distance_transform_edt(~ink)<=radius
        else:
            # Treat outside the image as background when eroding at the edge.
            padded=np.pad(ink,1,constant_values=False)
            ink=distance_transform_edt(padded)[1:-1,1:-1]>radius
    return np.ascontiguousarray(ink),factor


# Minimal bindings to the public Potrace 1.x C ABI. The system library is
# optional and not vendored. Verified with libpotrace 1.16.
class _Params(C.Structure):
    _fields_=[('turdsize',C.c_int),('turnpolicy',C.c_int),('alphamax',C.c_double),
              ('opticurve',C.c_int),('opttolerance',C.c_double)]

class _Bitmap(C.Structure):
    _fields_=[('w',C.c_int),('h',C.c_int),('dy',C.c_int),('map',C.POINTER(C.c_ulong))]

class _Point(C.Structure):
    _fields_=[('x',C.c_double),('y',C.c_double)]

class _Curve(C.Structure):
    _fields_=[('n',C.c_int),('tag',C.POINTER(C.c_int)),('c',C.POINTER(_Point*3))]

class _Path(C.Structure):pass
_PathPtr=C.POINTER(_Path)
_Path._fields_=[('area',C.c_int),('sign',C.c_int),('curve',_Curve),('next',_PathPtr),
                ('childlist',_PathPtr),('sibling',_PathPtr),('priv',C.c_void_p)]

class _State(C.Structure):
    _fields_=[('status',C.c_int),('plist',_PathPtr),('priv',C.c_void_p)]


@lru_cache(maxsize=1)
def load_potrace():
    path=find_library('potrace')
    if not path:return None
    try:
        lib=C.CDLL(path)
        lib.potrace_version.restype=C.c_char_p
        version=lib.potrace_version().decode('ascii')
        if not version.startswith('potracelib 1.'):return None
        lib.potrace_param_default.argtypes=[];lib.potrace_param_default.restype=C.POINTER(_Params)
        lib.potrace_param_free.argtypes=[C.POINTER(_Params)];lib.potrace_param_free.restype=None
        lib.potrace_trace.argtypes=[C.POINTER(_Params),C.POINTER(_Bitmap)];lib.potrace_trace.restype=C.POINTER(_State)
        lib.potrace_state_free.argtypes=[C.POINTER(_State)];lib.potrace_state_free.restype=None
        return lib,version
    except (OSError,AttributeError,UnicodeError):return None


def number(x,precision):
    if not math.isfinite(x):fail('coordenada não finita')
    s=f'{x:.{precision}f}'
    if '.' in s:s=s.rstrip('0').rstrip('.')
    return '0' if s=='-0' else s


def potrace_paths(mask,settings,sampling=1):
    found=load_potrace()
    if found is None:fail('libpotrace ausente; instale libpotrace0 ou use --engine exact')
    lib,version=found
    h,w=mask.shape
    # Potrace uses bottom-up scanlines and most-significant bit at left.
    wordbytes=C.sizeof(C.c_ulong);bitwidth=8*wordbytes;stride=(w+bitwidth-1)//bitwidth
    padded=np.zeros((h,stride*bitwidth),dtype=np.uint8)
    padded[:,:w]=mask[::-1]
    packed=np.packbits(padded,axis=1,bitorder='big')
    words=np.ascontiguousarray(packed.view(np.dtype(f'>u{wordbytes}')).astype(np.dtype(f'u{wordbytes}')))
    bm=_Bitmap(w,h,stride,words.ctypes.data_as(C.POINTER(C.c_ulong)))
    params=lib.potrace_param_default()
    if not params:fail('Potrace não alocou parâmetros')
    state=None
    try:
        params.contents.turdsize=settings.despeckle*sampling**2
        params.contents.turnpolicy=4  # deterministic minority rule
        params.contents.alphamax=settings.smooth
        params.contents.opticurve=1
        params.contents.opttolerance=settings.tolerance*sampling
        state=lib.potrace_trace(params,C.byref(bm))
        if not state or state.contents.status!=0:fail('Potrace não concluiu')
        p=state.contents.plist; entries=[];count=0
        def point(x):return number(x.x*settings.grid_scale,settings.precision)+' '+number((h-x.y)*settings.grid_scale,settings.precision)
        def curve(path):
            nonlocal count
            c=path.contents.curve
            if c.n<1 or c.n>MAX_EDGES:fail('curva fora do limite')
            count+=c.n
            if count>MAX_EDGES:fail('curvas demais; reduza max-side ou limpe ruído')
            out=['M',point(c.c[c.n-1][2])]
            for i in range(c.n):
                typ=c.tag[i];q=c.c[i]
                if typ==1:out.extend(('C',point(q[0]),point(q[1]),point(q[2])))
                elif typ==2:out.extend(('L',point(q[1]),'L',point(q[2])))
                else:fail('segmento Potrace desconhecido')
            out.append('Z');return ' '.join(out)
        # Serialize each contour once, preserving direct holes with their
        # outer black component. Nested black islands remain separate paths.
        while p:
            if len(entries)>=vec.MAX_NODES:fail('contornos demais')
            entries.append((p,curve(p)))
            p=p.contents.next
        if settings.compound:return ([' '.join(d for _,d in entries)] if entries else []),version
        geom={C.addressof(ptr.contents):d for ptr,d in entries}
        used=set();paths=[]
        for ptr,d in entries:
            if ptr.contents.sign!=ord('+'):continue
            sub=[d];used.add(C.addressof(ptr.contents));child=ptr.contents.childlist
            while child:
                addr=C.addressof(child.contents)
                if child.contents.sign==ord('-'):
                    if addr not in geom:fail('estrutura Potrace inválida')
                    sub.append(geom[addr]);used.add(addr)
                child=child.contents.sibling
            paths.append(' '.join(sub))
        if len(used)!=len(entries):fail('hierarquia de contornos incompleta')
        return paths,version
    finally:
        if state:lib.potrace_state_free(state)
        lib.potrace_param_free(params)


def exact_paths(mask,grid_scale=1):
    """Follow clockwise pixel-cell boundaries, compress collinear segments.

    Even-odd fill preserves holes, diagonal contacts and separate islands.
    Single compound path avoids independently filling a white hole.
    """
    h,w=mask.shape
    padded=np.pad(mask,1)
    m=padded[1:-1,1:-1]
    boundaries=(m&~padded[:-2,1:-1], m&~padded[1:-1,2:],
                m&~padded[2:,1:-1],m&~padded[1:-1,:-2])
    if sum(int(np.count_nonzero(b)) for b in boundaries)>MAX_EDGES:
        fail('contorno exato grande demais; reduza --max-side ou use potrace')
    graph=defaultdict(set)
    # starting vertex offsets, then directions E,S,W,N.
    for direction,(dy,dx) in enumerate(((0,0),(0,1),(1,1),(1,0))):
        ys,xs=np.nonzero(boundaries[direction])
        for y,x in zip(ys.tolist(),xs.tolist()):graph[(x+dx,y+dy)].add(direction)
    steps=((1,0),(0,1),(-1,0),(0,-1));contours=[]
    # Deterministic ordering; avoid O(edges²) min(graph) each time.
    for start in sorted(graph,key=lambda p:(p[1],p[0])):
        while graph.get(start):
            current=start;direction=min(graph[start]);points=[start];last=None
            while True:
                outgoing=graph[current];outgoing.remove(direction)
                if not outgoing:del graph[current]
                if last is not None and direction!=last:points.append(current)
                dx,dy=steps[direction];current=(current[0]+dx,current[1]+dy)
                last=direction
                if current==start:break
                candidates=graph.get(current)
                if not candidates:fail('contorno aberto inesperado')
                direction=next(d for d in ((last+1)%4,last,(last+3)%4,(last+2)%4) if d in candidates)
            # If first and final direction agree, start is redundant.
            if len(points)>2 and last==_direction(points[0],points[1]):points=points[1:]
            if len(points)<3:fail('contorno degenerado')
            contours.append('M '+' L '.join(f'{x*grid_scale} {y*grid_scale}' for x,y in points)+' Z')
    if graph:fail('arestas não consumidas')
    return [' '.join(contours)] if contours else []


def _direction(a,b):
    return 0 if b[0]>a[0] else 2 if b[0]<a[0] else 1 if b[1]>a[1] else 3


def make_svg(paths,original_size,shape,background,grid_scale=1):
    h,w=(n*grid_scale for n in shape);ow,oh=original_size
    root=ET.Element(Q+'svg',{'viewBox':f'0 0 {w} {h}','width':str(ow),'height':str(oh)})
    if background=='white':ET.SubElement(root,Q+'rect',{'width':str(w),'height':str(h),'fill':'#fff'})
    if paths:
        g=ET.SubElement(root,Q+'g',{'id':'ink','data-component':'ink','fill':'#000','fill-rule':'evenodd'})
        for i,d in enumerate(paths):
            ET.SubElement(g,Q+'path',{'id':f'ink-{i:05d}','d':d})
    result=ET.tostring(root,encoding='unicode')
    # Fail explicitly rather than producing geometry too large for our codec.
    if len(result.encode())>vec.MAX_BYTES:fail('SVG excede limite VEC2; reduza --max-side')
    vec2.normalize(result)
    return result


def raster_metrics(svg,mask):
    """Optional external render, compare to thresholded mask (not photo colors)."""
    exe=shutil.which('inkscape')
    if not exe:fail('--evaluate exige Inkscape instalado')
    h,w=mask.shape
    with tempfile.TemporaryDirectory(prefix='svgia-trace-') as tmp:
        src=Path(tmp)/'drawing.svg';png=Path(tmp)/'drawing.png';src.write_text(svg,encoding='utf-8')
        p=subprocess.run([exe,str(src),f'--export-width={w}',f'--export-height={h}',f'--export-filename={png}'],
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
        if p.returncode or not png.exists():fail('Inkscape falhou ao renderizar')
        with Image.open(png) as im:
            im=im.convert('RGBA')
            im=Image.alpha_composite(Image.new('RGBA',im.size,'white'),im).convert('L')
            rendered=np.asarray(im)<=127
    if rendered.shape!=mask.shape:fail('dimensões da avaliação divergentes')
    tp=int(np.count_nonzero(rendered&mask));fp=int(np.count_nonzero(rendered&~mask));fn=int(np.count_nonzero(~rendered&mask))
    union=tp+fp+fn
    return {'ink_iou':tp/union if union else 1.0,'ink_recall':tp/(tp+fn) if tp+fn else 1.0,
            'ink_precision':tp/(tp+fp) if tp+fp else 1.0,'different_pixels':fp+fn,
            'pixel_accuracy':1-(fp+fn)/mask.size}


def convert(path,settings=Settings(),evaluate=False):
    gray,size,threshold=image_gray(path,settings)
    original_mask=np.ascontiguousarray(gray<=threshold)
    mask,sampling=refine_mask(original_mask,settings,gray,threshold)
    motor=settings.engine
    if motor=='auto':motor='potrace' if load_potrace() else 'exact'
    if motor=='exact':
        if settings.despeckle:fail('despeckle só está disponível com Potrace')
        paths=exact_paths(mask,settings.grid_scale);version=None
    else:paths,version=potrace_paths(mask,settings,sampling)
    svg=make_svg(paths,size,mask.shape,settings.background,settings.grid_scale)
    v=vec2.encode(svg)
    report={'source':str(Path(path).name),'engine':motor,'engine_version':version,'threshold':threshold,
            'source_width':size[0],'source_height':size[1],'trace_width':mask.shape[1],'trace_height':mask.shape[0],
            'ink_pixels':int(np.count_nonzero(mask)),'paths':len(paths),'svg_bytes':len(svg.encode()),
            'png_bytes':Path(path).stat().st_size,'vec2_tokens_local':len(vec2.tokenize(v)),
            'precision':settings.precision,'grid_scale':settings.grid_scale,'despeckle':settings.despeckle,
            'thickness':settings.thickness,'rounding':settings.rounding,'sampling':sampling,
            'mask_width':original_mask.shape[1],'mask_height':original_mask.shape[0],
            'original_ink_pixels':int(np.count_nonzero(original_mask)),
            'adjusted_ink_area_px2':int(np.count_nonzero(mask))/sampling**2}
    if evaluate:
        # The usual metrics compare with the actual tracing target. Also
        # report similarity to the original thresholded image when modified.
        report.update(raster_metrics(svg,mask))
        if settings.thickness or settings.rounding:
            source_metrics=raster_metrics(svg,original_mask)
            report.update({f'source_{k}':v for k,v in source_metrics.items()})
    return svg,report


def batch(source,dest,settings,evaluate=False):
    source=Path(source);dest=Path(dest)
    if not source.is_dir():fail('entrada batch deve ser diretório')
    if dest.exists():fail('diretório de saída já existe')
    files=sorted(p for p in source.rglob('*') if p.suffix.lower()=='.png' and p.is_file() and not p.is_symlink())
    if not files or len(files)>MAX_FILES:fail('nenhum PNG ou arquivos demais')
    dest.parent.mkdir(parents=True,exist_ok=True);reports=[]
    # Stage output: never leave partial datasets pretending to be complete.
    with tempfile.TemporaryDirectory(prefix='.svgia-trace-',dir=dest.parent) as tmp:
        stage=Path(tmp);seen=set()
        for file in files:
            relative=file.relative_to(source);out=relative.with_suffix('.svg')
            if out in seen:fail('nomes de saída duplicados')
            seen.add(out);svg,report=convert(file,settings,evaluate)
            path=stage/out;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(svg+'\n',encoding='utf-8')
            reports.append({**report,'source':relative.as_posix(),'output':out.as_posix()})
        (stage/'trace-report.json').write_text(json.dumps({'files':reports},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(dest)
    return reports


def threshold_arg(s):
    if s=='auto':return s
    try:return int(s)
    except ValueError:raise argparse.ArgumentTypeError('use auto ou 0–255')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('gui',help='interface local com prévia e controles de traço')
    for name in ('convert','batch'):
        s=sub.add_parser(name);s.add_argument('source');s.add_argument('destination')
        s.add_argument('--engine',choices=('auto','potrace','exact'),default='auto')
        s.add_argument('--threshold',type=threshold_arg,default='auto')
        s.add_argument('--invert',action='store_true');s.add_argument('--max-side',type=int,default=0)
        s.add_argument('--background',choices=('transparent','white'),default='transparent')
        s.add_argument('--despeckle',type=int,default=0);s.add_argument('--smooth',type=float,default=1)
        s.add_argument('--tolerance',type=float,default=.2);s.add_argument('--precision',type=int,default=2)
        s.add_argument('--grid-scale',type=int,choices=(1,2,4,8),default=1)
        s.add_argument('--compound',action='store_true');s.add_argument('--evaluate',action='store_true')
        s.add_argument('--thickness',type=float,default=0,help='delta da largura total da tinta em pixels (-8 a +8; negativo afina)')
        s.add_argument('--rounding',type=float,default=0,help='suavização de irregularidades do contorno em pixels (0 a 4)')
    a=p.parse_args(argv)
    if a.command=='gui':
        from .gui import main as gui_main
        gui_main();return
    try:
        settings=Settings(**{k:getattr(a,k) for k in Settings.__dataclass_fields__})
        if a.command=='batch':
            rows=batch(a.source,a.destination,settings,a.evaluate)
            print(json.dumps({'converted':len(rows),'destination':a.destination},ensure_ascii=False,indent=2))
        else:
            dest=Path(a.destination)
            if dest.exists():fail('arquivo de saída já existe')
            svg,report=convert(a.source,settings,a.evaluate)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('x',encoding='utf-8') as f:f.write(svg+'\n')
            print(json.dumps(report,indent=2,ensure_ascii=False))
    except (ValueError,OSError,subprocess.TimeoutExpired) as e:p.exit(2,f'Erro: {e}\n')


if __name__=='__main__':main()
