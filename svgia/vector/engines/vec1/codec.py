"""VEC1: reversible, restricted SVG geometry codec and fixed vocabulary tokenizer.

Standard library only. Not a general SVG sanitizer; unsupported input fails closed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import gzip
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)
MAX_BYTES = 2_000_000
MAX_NODES = 10_000
MAX_DEPTH = 64
MAX_TOKENS = 400_000
# Stable mappings: append new entries only in a new format version.
TAGS = dict(zip('V G P C E R L Y N D I A O B K T H'.split(), (
    'svg', 'g', 'path', 'circle', 'ellipse', 'rect', 'line', 'polygon', 'polyline',
    'defs', 'linearGradient', 'radialGradient', 'stop', 'pattern', 'clipPath', 'title', 'desc')))
ATTRS = dict(zip('i v w h x y a b c e f g j k l m n o p q r t u z F S W O A J M D E G P R X Y I B U Q Z H N'.split(), (
    'id', 'viewBox', 'width', 'height', 'x', 'y', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'r', 'rx', 'ry',
    'fx', 'fy', 'offset', 'points', 'transform', 'role', 'aria-label', 'data-component', 'data-part',
    'fill', 'stroke', 'stroke-width', 'opacity', 'stroke-linecap', 'stroke-linejoin', 'stroke-miterlimit',
    'stroke-dasharray', 'stroke-dashoffset', 'gradientUnits', 'gradientTransform', 'patternUnits',
    'patternTransform', 'patternContentUnits', 'clip-path', 'fill-rule', 'clip-rule', 'stop-color',
    'stop-opacity', 'fill-opacity', 'stroke-opacity', 'preserveAspectRatio')))
assert len(ATTRS) == 45
TAG_CODE = {v:k for k,v in TAGS.items()}
ATTR_CODE = {v:k for k,v in ATTRS.items()}
STYLE = frozenset(('fill','stroke','stroke-width','opacity','stroke-linecap','stroke-linejoin',
    'stroke-miterlimit','stroke-dasharray','stroke-dashoffset','fill-rule','clip-rule',
    'stop-color','stop-opacity','fill-opacity','stroke-opacity'))
PAINT = frozenset(('fill','stroke','stop-color'))
NUM = r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?'
NUMBER = re.compile(NUM + r'\Z', re.ASCII)
PATH_PART = re.compile(r'[MmZzLlHhVvCcSsQqTtAa]|'+NUM, re.ASCII)
ARITY = dict(M=2,L=2,H=1,V=1,C=6,S=4,Q=4,T=2,A=7,Z=0)
ID = re.compile(r'[A-Za-z_][A-Za-z0-9_.:-]{0,127}\Z', re.ASCII)
LOCAL = re.compile(r'url\(#([A-Za-z_][A-Za-z0-9_.:-]{0,127})\)\Z', re.ASCII)
LEX = re.compile(r'"(?:[^"\\\x00-\x1f]|\\.)*"|[^\s"]+', re.ASCII)


def fail(message):
    raise ValueError(message)


def decimal(s):
    if len(s)>48 or not NUMBER.fullmatch(s): fail('número inválido: '+s[:50])
    try: d=Decimal(s)
    except InvalidOperation: fail('número inválido')
    if not d.is_finite() or len(d.as_tuple().digits)>24 or abs(d)>Decimal('1000000000') or d and d.adjusted() < -12:
        fail('número fora dos limites VEC1')
    return d


def fmt(d):
    s=format(d, 'f')
    if '.' in s: s=s.rstrip('0').rstrip('.')
    if not d: return '0'
    if s.startswith('0.'): return s[1:]
    if s.startswith('-0.'): return '-'+s[2:]
    return s


def path_tokens(s):
    if re.search(r',\s*,|^\s*,|,\s*$|[A-Za-z]\s*,|,\s*[MmZzLlHhVvCcSsQqTtAa]',s): fail('separador de path inválido')
    result=[]; pos=0
    for m in PATH_PART.finditer(s):
        if s[pos:m.start()].strip(' \t\r\n,'): fail('sintaxe de path não suportada')
        t=m.group(); result.append(t if t.isalpha() else fmt(decimal(t))); pos=m.end()
    if s[pos:].strip(' \t\r\n,') or not result or result[0] not in ('M','m'): fail('path inválido')
    list(segments(result))
    return tuple(result)


def segments(tokens):
    """Yield (command, start index, argument count); validate SVG path arity."""
    i=0; cmd=None
    while i<len(tokens):
        explicit=tokens[i] in 'MmZzLlHhVvCcSsQqTtAa' and len(tokens[i])==1
        if explicit:
            cmd=tokens[i]; i+=1
            if cmd.upper()=='Z':
                yield cmd,i,0; cmd=None; continue
        if cmd is None: fail('path sem comando')
        n=ARITY[cmd.upper()]
        if i+n>len(tokens): fail('path incompleto')
        for t in tokens[i:i+n]: decimal(t)
        if cmd.upper()=='A' and (tokens[i+3] not in ('0','1') or tokens[i+4] not in ('0','1') or decimal(tokens[i])<0 or decimal(tokens[i+1])<0):
            fail('arco inválido (flags devem estar separados)')
        yield cmd,i,n
        i+=n
        if cmd=='M': cmd='L'
        elif cmd=='m': cmd='l'


def xindices(tokens):
    out=[]
    for cmd,i,n in segments(tokens):
        if cmd not in ('M','L','H','V','C','S','Q','T','Z','z'): return None
        if cmd=='H': out.append(i)
        elif cmd not in ('V','Z','z'): out.extend(range(i,i+n,2))
    return out or None


def mirror_signature(tokens, negate=False):
    ix=xindices(tokens)
    if not ix: return None
    first=decimal(tokens[ix[0]]); a=list(tokens)
    for i in ix: a[i]=fmt((decimal(tokens[i])-first)*(-1 if negate else 1))
    return tuple(a),first


def mirror_path(tokens, axis2):
    ix=xindices(tokens)
    if not ix: fail('espelhamento só aceita caminhos absolutos sem arcos')
    a=list(tokens); axis2=decimal(axis2)
    for i in ix: a[i]=fmt(axis2-decimal(a[i])); decimal(a[i])
    return tuple(a)


def quote(s): return json.dumps(s,ensure_ascii=False,separators=(',',':'))
def value_token(s): return s if NUMBER.fullmatch(s) and len(s)<=48 else quote(s)


def validate_attr(name,v):
    if len(v)>MAX_BYTES or any(ord(c)<32 and c not in '\t\n\r' for c in v): fail('atributo inválido')
    if name=='id':
        if not ID.fullmatch(v): fail('id inválido')
    elif name in PAINT:
        if not (LOCAL.fullmatch(v) or re.fullmatch(r'#[0-9a-fA-F]{3,8}|[a-zA-Z]{1,32}|(?:rgb|rgba|hsl|hsla)\([0-9.,%+\-\s]+\)',v)):
            fail('cor não suportada: '+v[:100])
    elif name=='clip-path':
        if v!='none' and not LOCAL.fullmatch(v): fail('clip-path externo ou inválido')
    elif name in ('transform','gradientTransform','patternTransform'):
        pos=0
        for m in re.finditer(r'(matrix|translate|scale|rotate|skewX|skewY)\(([^()]*)\)',v):
            if v[pos:m.start()].strip(' ,\t\r\n'): fail('transform inválido')
            args=re.split(r'[\s,]+',m.group(2).strip()); sizes={'matrix':(6,), 'translate':(1,2),'scale':(1,2),'rotate':(1,3),'skewX':(1,), 'skewY':(1,)}
            if len(args) not in sizes[m.group(1)]: fail('transform inválido')
            for a in args: decimal(a)
            pos=m.end()
        if not pos or v[pos:].strip(): fail('transform inválido')
    elif name in ('viewBox','points','stroke-dasharray'):
        if v=='none' and name=='stroke-dasharray': return
        parts=re.split(r'[\s,]+',v.strip())
        if (name=='viewBox' and len(parts)!=4) or (name=='points' and len(parts)%2): fail('lista inválida')
        for p in parts: decimal(p)
    elif name in ('aria-label','data-component','data-part','role'): pass
    elif name in ('gradientUnits','patternUnits','patternContentUnits'):
        if v not in ('userSpaceOnUse','objectBoundingBox'): fail('unidade inválida')
    elif name in ('stroke-linecap','stroke-linejoin','fill-rule','clip-rule','preserveAspectRatio'):
        if not re.fullmatch(r'[a-zA-Z0-9 ]{1,60}',v): fail('valor inválido')
    else:
        # Length and opacity: unitless, percentages and ordinary SVG length units.
        m=re.fullmatch('('+NUM+r')(?:%|px|pt|pc|cm|mm|in|em|ex)?',v)
        if not m: fail('valor numérico inválido: '+name)
        decimal(m.group(1))


def validate_tree(root):
    ids={}; refs=[]; edges={}; count=0
    def visit(e,depth,owners=()):
        nonlocal count
        count+=1
        if count>MAX_NODES or depth>MAX_DEPTH: fail('limite estrutural excedido')
        if not isinstance(e.tag,str) or not e.tag.startswith('{'+NS+'}'): fail('namespace SVG obrigatório')
        tag=e.tag.split('}',1)[1]
        if tag not in TAG_CODE or (tag=='svg' and depth!=0) or (depth==0 and tag!='svg'): fail('elemento não suportado: '+tag)
        if e.text and e.text.strip() and tag not in ('title','desc'): fail('texto permitido apenas em title/desc')
        if tag in ('title','desc') and len(e): fail('title/desc não podem conter elementos')
        if e.tail and e.tail.strip(): fail('texto misto não suportado')
        if 'id' in e.attrib:
            ident=e.attrib['id']
            if ident in ids: fail('id duplicado')
            ids[ident]=tag
            owners=(*owners,ident)
        for k,v in e.attrib.items():
            if k=='d' and tag=='path': path_tokens(v); continue
            if k not in ATTR_CODE: fail('atributo não suportado: '+k)
            validate_attr(k,v)
            m=LOCAL.fullmatch(v)
            if m and k in PAINT|{'clip-path'}:
                target=m.group(1); refs.append((k,target))
                for owner in owners: edges.setdefault(owner,set()).add(target)
        for ch in e: visit(ch,depth+1,owners)
    visit(root,0)
    for k,target in refs:
        if target not in ids: fail('referência local inexistente')
        permitted=('clipPath',) if k=='clip-path' else ('linearGradient','radialGradient','pattern')
        if ids[target] not in permitted: fail('tipo de referência local inválido')
    visiting=set(); done=set()
    def walk(n,depth):
        if n in visiting: fail('referência SVG cíclica')
        if n in done: return
        if depth>MAX_DEPTH: fail('referências SVG profundas demais')
        visiting.add(n)
        for child in edges.get(n,()): walk(child,depth+1)
        visiting.remove(n); done.add(n)
    for n in edges: walk(n,0)
    return root


def parse_svg(svg):
    if len(svg.encode('utf-8'))>MAX_BYTES: fail('SVG excede limite')
    # No DTD, entity declarations, processing instructions or stylesheet imports.
    src=svg.lstrip('\ufeff \t\r\n')
    src=re.sub(r'^<\?xml\s+[^?]*\?>','',src,count=1)
    if re.search(r'<!\s*(?:DOCTYPE|ENTITY)|<\?',src,re.I): fail('DTD/PI proibido')
    try: root=ET.fromstring(src)
    except ET.ParseError as e: raise ValueError('SVG XML inválido') from e
    return validate_tree(root)


def style_key(e): return tuple(sorted((k,v) for k,v in e.attrib.items() if k in STYLE))


def canonical_svg(svg):
    root=parse_svg(svg)
    for e in root.iter():
        if 'd' in e.attrib: e.set('d',' '.join(path_tokens(e.get('d'))))
        a=sorted(e.attrib.items()); e.attrib.clear(); e.attrib.update(a)
        if e.tag not in ('{'+NS+'}title','{'+NS+'}desc'): e.text=None
        e.tail=None
    return ET.tostring(root,encoding='unicode',short_empty_elements=True)


def encode(svg):
    root=parse_svg(svg)
    colors=Counter(v for e in root.iter() for k,v in e.attrib.items() if k in PAINT)
    palette=sorted(v for v,n in colors.items() if n>=2 and len(v)>=4)
    pi={v:i for i,v in enumerate(palette)}
    styles=Counter(k for e in root.iter() if len(k:=style_key(e))>=2)
    styles=sorted(k for k,n in styles.items() if n>=2)
    si={k:i for i,k in enumerate(styles)}
    paths=[]; exact={}; reflected={}; nodes=[]; seen={}; out=['V1','K',str(len(palette)),*(quote(v) for v in palette),'S',str(len(styles))]
    def attr(k,v):
        return [ATTR_CODE[k], '@', str(pi[v])] if k in PAINT and v in pi else [ATTR_CODE[k],value_token(v)]
    for s in styles:
        for k,v in s: out.extend(attr(k,v))
        out.append(';')
    def node_key(e):
        return (e.tag,tuple(sorted(e.attrib.items())),e.text if e.tag.endswith(('}title','}desc')) else None,tuple(node_key(ch) for ch in e))
    def emit(e):
        key=node_key(e); reusable=not any('id' in n.attrib for n in e.iter()) and e.tag not in ('{'+NS+'}svg','{'+NS+'}defs')
        if reusable and key in seen:
            out.extend(('U',str(seen[key]))); return
        out.append(TAG_CODE[e.tag.split('}',1)[1]])
        s=style_key(e); style=si.get(s)
        if style is not None: out.extend(('s',str(style)))
        for k,v in sorted(e.attrib.items()):
            if style is not None and k in STYLE: continue
            if k!='d': out.extend(attr(k,v)); continue
            p=path_tokens(v); out.append('d'); ix=exact.get(p)
            sig=mirror_signature(p)
            if ix is not None and len(p)>3: out.extend(('=',str(ix)))
            elif sig and sig[0] in reflected and len(p)>5:
                old,first=reflected[sig[0]]; axis=fmt(first+sig[1])
                if abs(first+sig[1])<=Decimal('1000000000') and mirror_path(paths[old],axis)==p: out.extend(('~',str(old),axis))
                else: out.extend((*p,';'))
            else: out.extend((*p,';'))
            ix=len(paths); paths.append(p); exact.setdefault(p,ix)
            ms=mirror_signature(p,True)
            if ms: reflected.setdefault(ms[0],(ix,ms[1]))
        if e.tag.endswith(('}title','}desc')) and e.text is not None: out.extend((':',quote(e.text)))
        if len(e):
            out.append('>')
            for ch in e: emit(ch)
            out.append('!')
        else: out.append('/')
        if reusable: seen.setdefault(key,len(nodes))
        nodes.append(key)
    emit(root); out.append('END')
    return ' '.join(out)


def lex(text):
    if len(text.encode('utf-8'))>MAX_BYTES: fail('VEC excede limite')
    tokens=[]; pos=0
    for m in LEX.finditer(text):
        if text[pos:m.start()].strip(): fail('token VEC inválido')
        tokens.append(m.group()); pos=m.end()
        if len(tokens)>MAX_TOKENS: fail('tokens demais')
    if text[pos:].strip(): fail('token VEC incompleto')
    return tokens


class Reader:
    def __init__(self,text): self.tokens=lex(text); self.i=0
    def pop(self):
        if self.i>=len(self.tokens): fail('VEC truncado')
        t=self.tokens[self.i]; self.i+=1; return t
    def expect(self,t):
        if self.pop()!=t: fail('esperado '+t)
    def integer(self,limit):
        t=self.pop()
        if not re.fullmatch(r'0|[1-9][0-9]{0,6}',t): fail('índice inválido')
        n=int(t)
        if n>=limit: fail('índice fora dos limites')
        return n
    def string(self):
        t=self.pop()
        if not t.startswith('"'): fail('string esperada')
        try: v=json.loads(t)
        except (ValueError,TypeError): fail('string inválida')
        if not isinstance(v,str): fail('string esperada')
        if any(0xD800<=ord(c)<=0xDFFF or ord(c) in (0xfffe,0xffff) or ord(c)<32 and c not in '\t\n\r' for c in v): fail('unicode inválido')
        return v
    def value(self):
        t=self.tokens[self.i] if self.i<len(self.tokens) else ''
        if t.startswith('"'): return self.string()
        t=self.pop(); decimal(t); return t


def decode(text):
    """Decode without evaluating code; validate XML and all references before export."""
    import copy
    r=Reader(text); r.expect('V1'); r.expect('K')
    palette=[r.string() for _ in range(r.integer(MAX_NODES+1))]
    for c in palette: validate_attr('fill',c)
    r.expect('S'); styles=[]; paths=[]; nodes=[]; count=0; expanded=0
    def attribute(code):
        if code not in ATTRS: fail('atributo desconhecido: '+code)
        key=ATTRS[code]
        if r.i<len(r.tokens) and r.tokens[r.i]=='@':
            r.pop()
            if key not in PAINT: fail('paleta fora de cor')
            v=palette[r.integer(len(palette))]
        else: v=r.value()
        validate_attr(key,v); return key,v
    for _ in range(r.integer(MAX_NODES+1)):
        s={}
        while (code:=r.pop())!=';':
            k,v=attribute(code)
            if k not in STYLE or k in s: fail('estilo inválido')
            s[k]=v
        styles.append(s)
    def node(depth):
        nonlocal count,expanded
        if depth>MAX_DEPTH: fail('profundidade excedida')
        code=r.pop()
        if code=='U':
            ref=nodes[r.integer(len(nodes))]
            if ref is None: fail('componente não reutilizável')
            e,n,subdepth,size=ref
            count+=n; expanded+=size
            if count>MAX_NODES or depth+subdepth>MAX_DEPTH or expanded>MAX_BYTES: fail('expansão excede limite')
            return copy.deepcopy(e)
        if code not in TAGS: fail('elemento desconhecido: '+code)
        tag=TAGS[code]; e=ET.Element('{'+NS+'}'+tag); count+=1
        if count>MAX_NODES: fail('elementos demais')
        while (a:=r.pop()) not in ('/','>'):
            if a=='s':
                for k,v in styles[r.integer(len(styles))].items():
                    if k in e.attrib: fail('atributo duplicado')
                    e.set(k,v)
            elif a==':':
                if tag not in ('title','desc') or e.text is not None: fail('texto inválido')
                e.text=r.string()
            elif a=='d':
                if tag!='path' or 'd' in e.attrib: fail('path inválido')
                t=r.pop()
                if t=='=': p=paths[r.integer(len(paths))]
                elif t=='~': p=mirror_path(paths[r.integer(len(paths))],r.pop())
                else:
                    p=[t]
                    while (t:=r.pop())!=';': p.append(t)
                    # Reject malformed VEC tokens instead of silently reparsing.
                    p=path_tokens(' '.join(p))
                paths.append(p); e.set('d',' '.join(p))
            else:
                k,v=attribute(a)
                if k in e.attrib: fail('atributo duplicado')
                e.set(k,v)
        expanded+=len(tag)*2+5+sum(len(k)+len(v.encode('utf-8'))+4 for k,v in e.attrib.items())+len((e.text or '').encode('utf-8'))
        if expanded>MAX_BYTES: fail('expansão excede limite')
        if a=='>':
            while r.i<len(r.tokens) and r.tokens[r.i]!='!': e.append(node(depth+1))
            r.expect('!')
        def height(n): return max((1+height(ch) for ch in n),default=0)
        reusable=tag not in ('svg','defs') and not any('id' in ch.attrib for ch in e.iter())
        # Completed explicit nodes are indexed in post-order; U does not allocate.
        nodes.append((e,sum(1 for _ in e.iter()),height(e),len(ET.tostring(e,encoding='utf-8'))) if reusable else None)
        return e
    root=node(0); r.expect('END')
    if r.i!=len(r.tokens): fail('dados após END')
    validate_tree(root)
    result=ET.tostring(root,encoding='unicode',short_empty_elements=True)
    if len(result.encode('utf-8'))>MAX_BYTES: fail('SVG expandido excede limite')
    return canonical_svg(result)


# Fixed, versioned vocabulary. Common integer coordinates get one token; rare
# numeric spellings and arbitrary Unicode strings use byte fallbacks. No UNK.
_FIXED=sorted(set(TAGS)|set(ATTRS)|set('MmZzLlHhVvCcSsQqTtAa')|set('V1 K S U s d : @ = ~ / > ! ; END'.split()))
# Useful fixed chunks, not fitted to this fixture. Generic SVG values and
# semantic anatomy words also reduce literals in prompts and IDs.
_CHUNKS=tuple(sorted(set(('none','round','square','butt','miter','bevel','evenodd','nonzero',
    'userSpaceOnUse','objectBoundingBox','character-','component','hair','back','front','detail',
    'head','neck','ears','ear','face','eye','white','eyebrow','brow','nose','mouth','body','arm','leg',
    'left','right','iris','Grad','gradient','hatch','pattern','translate(','rotate(','scale(',
    'matrix(','url(#','http://www.w3.org/2000/svg','img','preserveAspectRatio','personagem',
    'cabelo','olhos','rosto','boca','anime','cartoon','chibi','retrato','estilo','azul','frente',
    'fill','stroke','width','opacity','height','linecap','linejoin','data-','xmlns','viewBox'
    )),key=lambda x:(-len(x),x)))
_DECIMAL_TOKENS=tuple(sorted({fmt(Decimal(i)/100) for i in range(1,1000) if i%100}
    | {'0'+fmt(Decimal(i)/100) for i in range(1,100)}))
VOCAB=('<PAD>','<BOS>','<DRAW>','<EOS>','<NUM>','<STR>','<STOP>')+tuple(_FIXED)+tuple(str(i) for i in range(-1024,2049))+_DECIMAL_TOKENS+tuple(f'b{i:02x}' for i in range(256))+tuple('s:'+c for c in _CHUNKS)
STOI={v:i for i,v in enumerate(VOCAB)}


def text_ids(s):
    out=[]; i=0
    while i<len(s):
        chunk=next((c for c in _CHUNKS if s.startswith(c,i)),None)
        if chunk: out.append(STOI['s:'+chunk]); i+=len(chunk)
        else:
            out.extend(STOI[f'b{x:02x}'] for x in s[i].encode('utf-8')); i+=1
    return out


def tokenize(text):
    out=[]
    for t in lex(text):
        if t in STOI and not t.startswith('<') and not t.startswith('s:') and not re.fullmatch(r'b[0-9a-f]{2}',t): out.append(STOI[t]); continue
        if t.startswith('"'):
            try: v=json.loads(t)
            except ValueError: fail('string inválida')
            kind='<STR>'; literal=text_ids(v)
        elif NUMBER.fullmatch(t): kind='<NUM>'; literal=[STOI[f'b{x:02x}'] for x in t.encode('ascii')]
        else: fail('token fora do vocabulário: '+t[:100])
        out.extend((STOI[kind],*literal,STOI['<STOP>']))
    return out


def detokenize(ids):
    if len(ids)>MAX_BYTES: fail('sequência de IDs excede limite')
    out=[]; mode=None; buf=bytearray()
    for i in ids:
        if type(i) is not int or not 0<=i<len(VOCAB): fail('token ID inválido')
        t=VOCAB[i]
        if mode:
            if t=='<STOP>':
                try: s=buf.decode('utf-8')
                except UnicodeDecodeError: fail('UTF-8 inválido')
                if mode=='<NUM>': decimal(s); out.append(s)
                else: out.append(quote(s))
                mode=None; buf.clear()
            elif re.fullmatch(r'b[0-9a-f]{2}',t): buf.append(int(t[1:],16))
            elif mode=='<STR>' and t.startswith('s:'): buf.extend(t[2:].encode('utf-8'))
            else: fail('token inesperado em literal')
        elif t in ('<STR>','<NUM>'): mode=t
        elif t.startswith(('<','s:')) or re.fullmatch(r'b[0-9a-f]{2}',t): fail('token de controle inesperado')
        else: out.append(t)
    if mode: fail('literal truncado')
    if len(out)>MAX_TOKENS: fail('tokens demais')
    return ' '.join(out)


def report(svg,vec):
    canonical=canonical_svg(svg); restored=decode(vec)
    if canonical!=restored: fail('round-trip divergente')
    # XML baseline: same tokenizer's integer + byte strategy, with XML punctuation
    # and known tag/attribute names treated as single pieces. Not a BPE estimate.
    xml_parts=re.findall(NUM+r'|[A-Za-z_][A-Za-z0-9_:-]*|[^\s]',canonical)
    xml_lex=len(xml_parts)
    def sizes(s):
        b=s.encode('utf-8'); return {'bytes':len(b),'gzip_bytes':len(gzip.compress(b,mtime=0))}
    return {'original':sizes(svg),'svg_canonical':sizes(canonical),'vec':sizes(vec),
            'vec_tokens':len(tokenize(vec)), 'svg_lexical_pieces':xml_lex,
            'vocab_size':len(VOCAB),'roundtrip':True}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('encode','decode','tokenize','detokenize','report'):
        s=sub.add_parser(name); s.add_argument('source',type=Path)
        if name!='report': s.add_argument('output',type=Path)
    a=p.parse_args(argv); src=a.source.read_text(encoding='utf-8')
    if a.cmd=='report': print(json.dumps(report(src,encode(src)),ensure_ascii=False,indent=2)); return
    if a.cmd=='encode': out=encode(src)
    elif a.cmd=='decode': out=decode(src)
    elif a.cmd=='tokenize': out=json.dumps(tokenize(src),separators=(',',':'))
    else: out=detokenize(json.loads(src)); decode(out)
    if a.source.resolve()==a.output.resolve(): fail('entrada e saída devem ser diferentes')
    a.output.write_text(out+'\n',encoding='utf-8')


if __name__=='__main__': main()
