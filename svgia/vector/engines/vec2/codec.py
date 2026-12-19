"""VEC2: corpus-wide catalog of exact SVG paths, styles and groups.

The catalog is bound by SHA-256; VEC1 and its vocabulary are not modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import gzip
from functools import cached_property
import json
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from ..vec1 import codec as vec

NS=vec.NS
Q='{'+NS+'}'
WRONG='{http://w3.org}'
XLINK='{http://www.w3.org/1999/xlink}'
TAGS={**vec.TAGS,'TX':'text','US':'use','CS':'style'}
ATTRS={**vec.ATTRS,'cl':'class','dp':'data-parte','dt':'data-tamanho','di':'display',
       'hr':'href','ff':'font-family','fs':'font-size','fw':'font-weight','ta':'text-anchor'}
TAG_CODE={v:k for k,v in TAGS.items()}
ATTR_CODE={v:k for k,v in ATTRS.items()}
STYLE=vec.STYLE|{'display','font-family','font-size','font-weight','text-anchor'}
TEXT_TAGS={'text','title','desc','style'}
MAX_CATALOG=2048  # per category, bounded vocabulary growth
MAX_CORPUS_BYTES=256_000_000
MAX_FILES=20_000
REF=re.compile(r'([psc])@(0|[1-9][0-9]{0,3})\Z')
CLASS=re.compile(r'[A-Za-z_][A-Za-z0-9_-]*\Z')
CSS_BLOCK=re.compile(r'\.([A-Za-z_][A-Za-z0-9_-]*)\s*\{([^{}]*)\}')
LOCAL_HREF=re.compile(r'#([A-Za-z_][A-Za-z0-9_.:-]{0,127})\Z')
EXTRA=tuple(sorted((set(TAGS)|set(ATTRS)|{'V2','p=','c='})-set(vec.VOCAB)))


def fail(message): raise ValueError(message)
def dump(obj): return json.dumps(obj,ensure_ascii=False,separators=(',',':'),sort_keys=True)
def digest(obj): return hashlib.sha256(dump(obj).encode()).hexdigest()


def validate_attr(k,v):
    if k in vec.ATTR_CODE: vec.validate_attr(k,v); return
    if len(v)>4096 or any(ord(c)<32 and c not in '\t\r\n' for c in v): fail('atributo inválido')
    if k=='class':
        if not all(CLASS.fullmatch(c) for c in v.split()): fail('classe inválida')
    elif k in ('data-parte','data-tamanho'): pass
    elif k=='href':
        if not LOCAL_HREF.fullmatch(v): fail('href deve ser local')
    elif k=='display':
        if v not in ('none','inline','block','inherit'): fail('display inválido')
    elif k=='font-family':
        if not re.fullmatch(r'[\w ,\-\'"]{1,200}',v): fail('fonte inválida')
    elif k=='font-size': vec.validate_attr('width',v)
    elif k=='font-weight':
        if v not in ('normal','bold','bolder','lighter','inherit') and not re.fullmatch('[1-9]00',v): fail('peso de fonte inválido')
    elif k=='text-anchor':
        if v not in ('start','middle','end','inherit'): fail('text-anchor inválido')
    else: fail('atributo não suportado: '+k)


def validate_css(s):
    """Only simple .class { allowlisted presentation-property: value; } rules."""
    s=re.sub(r'/\*[^*]*(?:\*(?!/)[^*]*)*\*/','',s)
    pos=0
    for m in CSS_BLOCK.finditer(s):
        if s[pos:m.start()].strip(): fail('CSS: apenas seletores de classe simples')
        for d in m.group(2).split(';'):
            if not d.strip(): continue
            if ':' not in d: fail('declaração CSS inválida')
            k,v=map(str.strip,d.split(':',1))
            if k not in STYLE: fail('propriedade CSS não suportada: '+k)
            if 'url' in v.lower(): fail('CSS: referências URL não suportadas')
            validate_attr(k,v)
        pos=m.end()
    if s[pos:].strip(): fail('CSS não suportado')


def validate_tree(root):
    ids={}; edges=defaultdict(set); refs=[]; n=0
    def walk(e,depth,anc=()):
        nonlocal n
        n+=1
        if n>vec.MAX_NODES or depth>vec.MAX_DEPTH: fail('limite estrutural')
        if not isinstance(e.tag,str) or not e.tag.startswith(Q): fail('namespace SVG inválido')
        tag=e.tag[len(Q):]
        if tag not in TAG_CODE or (tag=='svg')!=(depth==0): fail('elemento não suportado: '+tag)
        if e.text and e.text.strip() and tag not in TEXT_TAGS: fail('texto misto não suportado')
        if tag in TEXT_TAGS|{'use'} and len(e): fail('elemento não aceita filhos nesta versão')
        if e.tail and e.tail.strip(): fail('texto misto não suportado')
        if tag=='style': validate_css(e.text or '')
        if 'id' in e.attrib:
            id=e.get('id')
            if id in ids: fail('ID duplicado: '+id)
            ids[id]=tag;anc=(*anc,id)
        for k,v in e.attrib.items():
            if k=='d':
                if tag!='path': fail('d fora de path')
                vec.path_tokens(v); continue
            if k not in ATTR_CODE: fail('atributo não suportado: '+k)
            validate_attr(k,v)
            if k=='href':
                if tag!='use': fail('href permitido apenas em use')
                target=LOCAL_HREF.fullmatch(v).group(1)
            elif k in vec.PAINT|{'clip-path'} and (m:=vec.LOCAL.fullmatch(v)):
                target=m.group(1)
            else: continue
            refs.append((k,target))
            for owner in anc: edges[owner].add(target)
        if tag=='use' and 'href' not in e.attrib: fail('use sem href')
        for child in e: walk(child,depth+1,anc)
    walk(root,0)
    for k,t in refs:
        if t not in ids: fail('referência inexistente: '+t)
        allowed={'g','path','circle','ellipse','line','rect','polygon','polyline','text','use'} if k=='href' else ({'clipPath'} if k=='clip-path' else {'linearGradient','radialGradient','pattern'})
        if ids[t] not in allowed: fail('tipo de referência inválido')
    visiting=set(); done=set()
    def check(x,depth):
        if x in visiting: fail('referência cíclica')
        if x in done: return
        if depth>vec.MAX_DEPTH: fail('referências profundas demais')
        visiting.add(x)
        for y in edges[x]:check(y,depth+1)
        visiting.remove(x);done.add(x)
    for x in list(edges):check(x,0)
    # Bound actual rendering expansion caused by local <use>, including nested uses.
    elements={e.get('id'):e for e in root.iter() if e.get('id')}
    memo={}
    def cost(e,depth=0):
        if depth>vec.MAX_DEPTH: fail('expansão use profunda')
        if e in memo:return memo[e]
        c=1+sum(cost(ch,depth+1) for ch in e)
        if e.tag==Q+'use':c+=cost(elements[e.get('href')[1:]],depth+1)
        if c>vec.MAX_NODES:fail('expansão use excede limite')
        memo[e]=c
        return c
    cost(root)
    return root


def normalize(svg):
    """Repair only the known erroneous root namespace; never strip other namespaces."""
    if not isinstance(svg,str) or len(svg.encode())>vec.MAX_BYTES: fail('SVG excede limite')
    src=svg.lstrip('\ufeff \t\r\n')
    src=re.sub(r'^<\?xml\s+[^?]*\?>','',src,count=1)
    if re.search(r'<!\s*(?:DOCTYPE|ENTITY)|<\?',src,re.I): fail('DTD/PI proibido')
    try:root=ET.fromstring(src)
    except ET.ParseError as e:raise ValueError('SVG XML inválido') from e
    repaired=root.tag==WRONG+'svg'
    if repaired:
        for e in root.iter():
            if e.tag.startswith(WRONG):e.tag=Q+e.tag[len(WRONG):]
    for e in root.iter():
        if XLINK+'href' in e.attrib:
            if 'href' in e.attrib: fail('href ambíguo')
            e.set('href',e.attrib.pop(XLINK+'href'))
        if 'd'in e.attrib:e.set('d',' '.join(vec.path_tokens(e.get('d'))))
        a=sorted(e.attrib.items());e.attrib.clear();e.attrib.update(a)
        if e.tag[len(Q):] not in TEXT_TAGS and not (e.text or '').strip():e.text=None
        if not (e.tail or '').strip():e.tail=None
    validate_tree(root)
    return root,repaired


def tree_key(e):
    return (e.tag,tuple(sorted(e.attrib.items())),e.text or '',tuple(tree_key(c) for c in e))


def canonical_svg(svg):
    return ET.tostring(normalize(svg)[0],encoding='unicode',short_empty_elements=True)


def style_key(e):return tuple(sorted((k,v) for k,v in e.attrib.items() if k in STYLE))


@dataclass(frozen=True)
class Catalog:
    paths:tuple=()
    styles:tuple=()
    components:tuple=()  # encoded groups, may reference paths/styles but not groups

    def __post_init__(self):
        if any(len(x)>MAX_CATALOG for x in (self.paths,self.styles,self.components)):fail('catálogo grande demais')
        if any(len(x)!=len(set(x)) for x in (self.paths,self.styles,self.components)):fail('catálogo duplicado')
        for p in self.paths:
            if not isinstance(p,str) or ' '.join(vec.path_tokens(p))!=p:fail('path de catálogo inválido')
        for s in self.styles:
            if not s or tuple(sorted(s))!=s or len(dict(s))!=len(s):fail('estilo de catálogo inválido')
            for k,v in s:
                if k not in STYLE:fail('estilo de catálogo inválido')
                validate_attr(k,v)
        if any(not isinstance(c,str) for c in self.components):fail('componente inválido')
        if len(dump(self.object()).encode())>vec.MAX_BYTES*8:fail('catálogo excede limite')

    def object(self):
        return {'format':'VEC2CAT','paths':self.paths,'styles':self.styles,'components':self.components}

    @cached_property
    def sha(self):return digest(self.object())

    @cached_property
    def vocab(self):
        return vec.VOCAB+EXTRA+tuple(f'{p}@{i}' for p,items in [('p',self.paths),('s',self.styles),('c',self.components)] for i in range(len(items)))

    @cached_property
    def vocab_sha(self):return digest(self.vocab)

    @cached_property
    def group_index(self):
        return {tree_key(_decode_tree(c,self,component=True)):i for i,c in enumerate(self.components)}

    def save(self,path):Path(path).write_text(dump(self.object())+'\n',encoding='utf-8')

    @classmethod
    def load(cls,path):
        p=Path(path)
        if p.stat().st_size>vec.MAX_BYTES*8:fail('catálogo excede limite')
        d=json.loads(p.read_text(encoding='utf-8'))
        if not isinstance(d,dict) or set(d)!={'format','paths','styles','components'} or d['format']!='VEC2CAT':fail('catálogo inválido')
        if not all(isinstance(d[k],list) for k in ('paths','styles','components')):fail('catálogo inválido')
        try:
            c=cls(tuple(d['paths']),tuple(tuple(tuple(p) for p in s) for s in d['styles']),tuple(d['components']))
            # Parse every group, forbid recursive component refs, and validate attrs/paths.
            for src in c.components:
                e=_decode_tree(src,c,component=True)
                if e.tag!=Q+'g':fail('componente deve ser grupo')
            return c
        except (TypeError,KeyError,IndexError) as e:raise ValueError('catálogo inválido') from e


EMPTY=Catalog()


def _inline_attr(k,v):return [ATTR_CODE[k],vec.value_token(v)]


def _encode_tree(root,cat,group_index=None,local=True,component=False):
    out=[]; pmap={v:i for i,v in enumerate(cat.paths)}; smap={v:i for i,v in enumerate(cat.styles)}
    group_index=group_index or {}; local_paths={}; local_styles={}; nodes={}; np=ns=nn=0
    def emit(e):
        nonlocal np,ns,nn
        k=tree_key(e)
        if k in group_index:
            out.append(f'c@{group_index[k]}');return
        if local and k in nodes:
            out.extend(('c=',str(nodes[k])));return
        out.append(TAG_CODE[e.tag[len(Q):]])
        s=style_key(e)
        if s and s in smap:out.append(f's@{smap[s]}');omit=True
        elif local and len(s)>=2 and s in local_styles:
            out.extend(('s',str(local_styles[s])));omit=True
        else:
            omit=False
            if len(s)>=2:
                out.append('s');out.append(';')
                for a,v in s:out.extend(_inline_attr(a,v))
                out.append(';');omit=True
                local_styles.setdefault(s,ns);ns+=1
        for a,v in e.attrib.items():
            if omit and a in STYLE:continue
            if a=='d':
                out.append('d')
                if v in pmap:out.append(f'p@{pmap[v]}')
                elif local and v in local_paths:out.extend(('p=',str(local_paths[v])))
                else:out.extend((*v.split(),';'))
                local_paths.setdefault(v,np);np+=1
            else:out.extend(_inline_attr(a,v))
        if e.tag[len(Q):] in TEXT_TAGS and e.text is not None:out.extend((':',vec.quote(e.text)))
        if len(e):
            out.append('>')
            for ch in e:emit(ch)
            out.append('!')
        else:out.append('/')
        # Preserve IDs; nodes with IDs are never local duplicates.
        if not any('id'in x.attrib for x in e.iter()) and e.tag not in (Q+'svg',Q+'defs'):nodes.setdefault(k,nn)
        nn+=1
    emit(root)
    return ' '.join(out)


def _decode_tree(body,cat,component=False):
    import copy
    r=vec.Reader(body);paths=[];styles=[];nodes=[];count=0;size=0
    # Decode group templates lazily. Nested component references are forbidden.
    group_cache={}
    def take_ref(t,kind,items):
        m=REF.fullmatch(t)
        if not m or m.group(1)!=kind or int(m.group(2))>=len(items):fail('referência de catálogo inválida: '+t[:50])
        return items[int(m.group(2))]
    def attr(code):
        if code not in ATTRS:fail('atributo desconhecido: '+code)
        k=ATTRS[code];v=r.value();validate_attr(k,v);return k,v
    def reused(e,depth):
        nonlocal count,size
        n=sum(1 for _ in e.iter()); b=len(ET.tostring(e,encoding='utf-8'))
        def h(x):return max((1+h(ch) for ch in x),default=0)
        count+=n;size+=b
        if count>vec.MAX_NODES or size>vec.MAX_BYTES or depth+h(e)>vec.MAX_DEPTH:fail('expansão excede limite')
        return copy.deepcopy(e)
    def node(depth):
        nonlocal count,size
        if depth>vec.MAX_DEPTH:fail('profundidade excedida')
        t=r.pop()
        if t.startswith('c@'):
            if component:fail('componentes de catálogo não podem recursar')
            src=take_ref(t,'c',cat.components)
            if t not in group_cache:group_cache[t]=_decode_tree(src,cat,component=True)
            if group_cache[t].tag!=Q+'g':fail('componente inválido')
            return reused(group_cache[t],depth)
        if t=='c=':
            e=nodes[r.integer(len(nodes))]
            if e is None:fail('componente local não reutilizável')
            return reused(e,depth)
        if t not in TAGS:fail('tag desconhecida: '+t)
        tag=TAGS[t];e=ET.Element(Q+tag);count+=1
        if count>vec.MAX_NODES:fail('elementos demais')
        def put(k,v):
            if k in e.attrib:fail('atributo duplicado')
            e.set(k,v)
        while (t:=r.pop()) not in ('/','>'):
            if t.startswith('s@'):
                for a,v in take_ref(t,'s',cat.styles):put(a,v)
            elif t=='s':
                if r.tokens[r.i:r.i+1]==[';']:
                    r.pop();s={}
                    while (a:=r.pop())!=';':
                        k,v=attr(a)
                        if k not in STYLE or k in s:fail('estilo local inválido')
                        s[k]=v
                    styles.append(tuple(s.items()))
                else:s=dict(styles[r.integer(len(styles))])
                for a,v in s.items():put(a,v)
            elif t=='d':
                if tag!='path':fail('d fora de path')
                a=r.pop()
                if a.startswith('p@'):p=take_ref(a,'p',cat.paths)
                elif a=='p=':p=paths[r.integer(len(paths))]
                else:
                    ps=[a]
                    while (a:=r.pop())!=';':ps.append(a)
                    p=' '.join(vec.path_tokens(' '.join(ps)))
                paths.append(p);put('d',p)
            elif t==':':
                if tag not in TEXT_TAGS or e.text is not None:fail('texto inválido')
                e.text=r.string()
                if tag=='style':validate_css(e.text)
            else:
                k,v=attr(t);put(k,v)
        size+=len(tag)*2+5+sum(len(k)+len(v.encode())+4 for k,v in e.attrib.items())+len((e.text or '').encode())
        if size>vec.MAX_BYTES:fail('expansão excede limite')
        if t=='>':
            while r.tokens[r.i:r.i+1]!=['!']:e.append(node(depth+1))
            r.expect('!')
        nodes.append(e if tag not in ('svg','defs') and not any('id'in ch.attrib for ch in e.iter()) else None)
        return e
    e=node(0)
    if r.i!=len(r.tokens):fail('tokens após raiz')
    return e


def _group_index(cat):
    return cat.group_index


def encode(svg,cat=EMPTY):
    root,_=normalize(svg)
    return 'V2 '+vec.quote(cat.sha)+' '+_encode_tree(root,cat,_group_index(cat))+' END'


def decode(text,cat=EMPTY):
    r=vec.Reader(text);r.expect('V2')
    if r.string()!=cat.sha:fail('SHA-256 do catálogo incompatível')
    if r.tokens[-1:]!=['END']:fail('END ausente')
    root=_decode_tree(' '.join(r.tokens[r.i:-1]),cat)
    validate_tree(root)
    return canonical_svg(ET.tostring(root,encoding='unicode'))


def tokenize(text,cat=EMPTY):
    """Catalog refs take one ID each; the catalog SHA is binding metadata, not a target."""
    r=vec.Reader(text);r.expect('V2')
    if r.string()!=cat.sha:fail('SHA-256 do catálogo incompatível')
    vocab=cat.vocab; stoi={v:i for i,v in enumerate(vocab)};out=[stoi['V2']]
    for t in r.tokens[r.i:]:
        if t in stoi and (t in EXTRA or REF.fullmatch(t)):out.append(stoi[t])
        else:out.extend(vec.tokenize(t))
    return out


def detokenize(ids,cat=EMPTY):
    vocab=cat.vocab
    if not ids or any(type(i)is not int or not 0<=i<len(vocab) for i in ids) or vocab[ids[0]]!='V2':fail('sequência VEC2 inválida')
    out=['V2',vec.quote(cat.sha)];buf=[]
    for i in ids[1:]:
        if i<len(vec.VOCAB):buf.append(i)
        else:
            if buf:out.append(vec.detokenize(buf));buf=[]
            t=vocab[i]
            if t=='V2':fail('versão repetida')
            out.append(t)
    if buf:out.append(vec.detokenize(buf))
    return ' '.join(out)


def _token_cost(s):
    # Empty-catalog lexical cost: same vocabulary, except no global refs.
    n=0
    for t in vec.lex(s):
        n+=1 if t in EXTRA else len(vec.tokenize(t))
    return n


def build_catalog(svgs,min_files=2,max_entries=MAX_CATALOG):
    """Build deterministically from training documents only; input is validated SVG text."""
    if min_files<2 or not 0<=max_entries<=MAX_CATALOG:fail('limites de catálogo inválidos')
    roots=[normalize(s)[0] for s in svgs]
    group_examples={}; positions=defaultdict(list);keys={}
    def key(e):
        if e not in keys:
            keys[e]=(e.tag,tuple(sorted(e.attrib.items())),e.text or '',tuple(key(c) for c in e))
        return keys[e]
    def gather(e,i,anc=()):
        if e.tag==Q+'g':
            k=key(e);group_examples.setdefault(k,e);positions[k].append((i,anc));anc=(*anc,k)
        for ch in e:gather(ch,i,anc)
    for i,root in enumerate(roots):gather(root,i)
    candidates=[]
    for k,pos in positions.items():
        n=len({i for i,_ in pos})
        if n<min_files:continue
        e=group_examples[k]
        if not len(e):continue
        code=_encode_tree(e,EMPTY)
        score=(n-1)*_token_cost(code)-n
        if score>0:candidates.append((score,code,k))
    selected={}; templates=[]
    # Visit occurrence indexes only; do not scan every document per candidate.
    for _,code,k in sorted(candidates,key=lambda x:(-x[0],x[1])):
        if len(selected)>=max_entries:break
        n=len({i for i,anc in positions[k] if not any(a in selected for a in anc)})
        if n<min_files:continue
        e=group_examples[k]
        if n*len(code)<=len(code)+n*8:continue
        selected[k]=len(templates);templates.append(e)
    # Remove groups shadowed by subsequently selected parents.
    active=set()
    def visible(e):
        k=key(e)
        if k in selected:active.add(k);return
        for ch in e:visible(ch)
    for r in roots:visible(r)
    templates=[e for e in templates if key(e) in active]
    selected={key(e):i for i,e in enumerate(templates)}
    paths=defaultdict(set);styles=defaultdict(set)
    def collect(e,i,skip):
        if skip and key(e) in selected:return
        if 'd'in e.attrib:paths[e.get('d')].add(i)
        s=style_key(e)
        if s:styles[s].add(i)
        for ch in e:collect(ch,i,skip)
    for i,r in enumerate(roots):collect(r,i,True)
    for i,e in enumerate(templates,len(roots)):collect(e,i,False)
    def rank(mapping,string):
        good=[]
        for k,files in mapping.items():
            if len(files)<min_files:continue
            s=string(k);n=len(files);cost=_token_cost(s)
            if n*len(s)>len(s)+n*8 and n*cost>cost+n:good.append(((n-1)*cost-n,s,k))
        return tuple(k for _,_,k in sorted(good,key=lambda v:(-v[0],v[1]))[:max_entries])
    p=rank(paths,lambda x:x);s=rank(styles,lambda x:' '.join(t for k,v in x for t in _inline_attr(k,v)))
    mid=Catalog(p,s)
    return Catalog(p,s,tuple(_encode_tree(e,mid) for e in templates))


def read_sources(source):
    """Read a ZIP or directory, without extracting archives or following symlinks."""
    source=Path(source);total=0
    if source.is_dir():
        files=sorted(p for p in source.rglob('*.svg') if p.is_file() and not p.is_symlink())
        if len(files)>MAX_FILES:fail('arquivos demais')
        for p in files:
            n=p.stat().st_size;total+=n
            if n>vec.MAX_BYTES or total>MAX_CORPUS_BYTES:fail('corpus excede limite')
            yield p.relative_to(source).as_posix(),p.read_text(encoding='utf-8-sig')
    else:
        with zipfile.ZipFile(source) as z:
            files=sorted((i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith('.svg')),key=lambda i:i.filename)
            if len(files)>MAX_FILES or len({i.filename for i in files})!=len(files):fail('ZIP inválido')
            for i in files:
                total+=i.file_size
                if i.file_size>vec.MAX_BYTES or total>MAX_CORPUS_BYTES:fail('corpus excede limite')
                yield i.filename,z.read(i).decode('utf-8-sig')


def corpus(source,dest,min_files=2,max_entries=MAX_CATALOG):
    """Pack an SVG ZIP/folder; report true UTF-8 and model-ID sizes, including catalog bytes."""
    dest=Path(dest)
    if dest.exists():fail('destino já existe')
    dest.parent.mkdir(parents=True,exist_ok=True)
    entries=list(read_sources(source))
    if not entries:fail('nenhum SVG')
    cat=build_catalog([s for _,s in entries],min_files,max_entries)
    report=Counter();rows=[]
    with tempfile.TemporaryDirectory(prefix='.vec2-',dir=dest.parent) as tmp:
        stage=Path(tmp);(stage/'drawings').mkdir();cat.save(stage/'catalog.json')
        for i,(name,svg) in enumerate(entries):
            root,repaired=normalize(svg);canonical=ET.tostring(root,encoding='unicode')
            baseline=encode(svg,EMPTY);drawing=encode(svg,cat);ids=tokenize(drawing,cat)
            if decode(drawing,cat)!=canonical_svg(svg) or detokenize(ids,cat)!=drawing:fail('round-trip divergente: '+name)
            path=f'drawings/{i:05d}.vec';(stage/path).write_text(drawing+'\n',encoding='utf-8')
            item={'source':name,'drawing':path,'original_bytes':len(svg.encode()),'canonical_bytes':len(canonical.encode()),
                  'local_bytes':len((baseline+'\n').encode()),'local_tokens':len(tokenize(baseline,EMPTY)),
                  'vec2_bytes':len((drawing+'\n').encode()),'vec2_tokens':len(ids),'namespace_repaired':repaired,
                  'original_gzip_bytes':len(gzip.compress(svg.encode(),mtime=0)),
                  'local_gzip_bytes':len(gzip.compress((baseline+'\n').encode(),mtime=0)),
                  'vec2_gzip_bytes':len(gzip.compress((drawing+'\n').encode(),mtime=0))}
            rows.append(item)
            for k,v in item.items():
                if type(v)is int:report[k]+=v
            report['namespace_repaired']+=int(repaired)
        catalog_bytes=(stage/'catalog.json').stat().st_size
        catalog_gzip_bytes=len(gzip.compress((stage/'catalog.json').read_bytes(),mtime=0))
        result=dict(report,format='VEC2',files=len(rows),catalog_bytes=catalog_bytes,catalog_gzip_bytes=catalog_gzip_bytes,
                    packed_gzip_bytes=report['vec2_gzip_bytes']+catalog_gzip_bytes,
                    packed_bytes=report['vec2_bytes']+catalog_bytes,catalog_sha256=cat.sha,vocab_sha256=cat.vocab_sha,
                    vocab_size=len(cat.vocab),paths=len(cat.paths),styles=len(cat.styles),components=len(cat.components),roundtrip=True)
        (stage/'manifest.json').write_text(dump({'report':result,'drawings':rows})+'\n',encoding='utf-8')
        # Catalog is fitted on the entire archive for compression only; do not use
        # this catalog for unseen-drawing evaluation without a train-only split.
        (stage/'report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        stage.rename(dest)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('corpus');s.add_argument('source');s.add_argument('destination');s.add_argument('--min-files',type=int,default=2);s.add_argument('--max-entries',type=int,default=MAX_CATALOG)
    for n in ('encode','decode','tokenize','detokenize'):
        s=sub.add_parser(n);s.add_argument('catalog');s.add_argument('source');s.add_argument('destination')
    a=p.parse_args(argv)
    if a.command=='corpus':print(json.dumps(corpus(a.source,a.destination,a.min_files,a.max_entries),indent=2));return
    cat=Catalog.load(a.catalog);src=Path(a.source);dest=Path(a.destination)
    if src.resolve()==dest.resolve():fail('entrada e saída iguais')
    data=src.read_text(encoding='utf-8')
    if a.command=='encode':out=encode(data,cat)
    elif a.command=='decode':out=decode(data,cat)
    elif a.command=='tokenize':out=json.dumps(tokenize(data,cat),separators=(',',':'))
    else:out=detokenize(json.loads(data),cat);decode(out,cat)
    dest.write_text(out+'\n',encoding='utf-8')


if __name__=='__main__':main()
