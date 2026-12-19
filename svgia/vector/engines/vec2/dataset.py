"""Leakage-aware VEC2 dataset exporter (prompt + vector target).

The catalog is fitted exclusively to training drawings; val-only geometry is
encoded inline. No new prompts are invented for unlabeled files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import tempfile

from ..vec1 import codec as vec
from . import codec as vec2


def training_example(prompt,svg,catalog,context=4096):
    if not isinstance(prompt,str) or not prompt.strip():raise ValueError('prompt não vazio obrigatório')
    drawing=vec2.encode(svg,catalog);target=vec2.tokenize(drawing,catalog)
    if vec2.detokenize(target,catalog)!=drawing or vec2.decode(drawing,catalog)!=vec2.canonical_svg(svg):
        raise ValueError('round-trip VEC2 divergente')
    prefix=[vec.STOI['<BOS>'],*vec.text_ids(prompt),vec.STOI['<DRAW>']]
    ids=prefix+target+[vec.STOI['<EOS>']]
    if len(ids)-1>context:raise ValueError(f'contexto excedido: {len(ids)-1} > {context}; sem truncamento')
    return {'format':'VEC2','catalog_sha256':catalog.sha,'vocab_sha256':catalog.vocab_sha,
            'prompt':prompt,'drawing':drawing,'input_ids':ids,'prefix_length':len(prefix),
            'drawing_sha256':hashlib.sha256(vec2.canonical_svg(svg).encode()).hexdigest()}


def causal_pair(row,catalog):
    if row['format']!='VEC2' or row['catalog_sha256']!=catalog.sha or row['vocab_sha256']!=catalog.vocab_sha:
        raise ValueError('catálogo/vocabulário incompatível')
    ids=row['input_ids'];n=row['prefix_length']
    if not isinstance(n,int) or not 2<=n<len(ids) or ids[0]!=vec.STOI['<BOS>'] or ids[n-1]!=vec.STOI['<DRAW>'] or ids[-1]!=vec.STOI['<EOS>']:
        raise ValueError('sequência inválida')
    if any(type(i)is not int or not 0<=i<len(catalog.vocab) for i in ids):raise ValueError('ID inválido')
    return ids[:-1],[-100]*(n-1)+ids[n:]


def generated_svg(ids,catalog):
    if ids and ids[-1]==vec.STOI['<EOS>']:ids=ids[:-1]
    return vec2.decode(vec2.detokenize(ids,catalog),catalog)


def prepare(source,destination,context=4096,val_fraction=.1,seed=42,min_files=2,
            max_entries=vec2.MAX_CATALOG,svg_source=None):
    if context<1 or not 0<=val_fraction<1:raise ValueError('parâmetros inválidos')
    destination=Path(destination)
    if destination.exists():raise ValueError('destino já existe')
    destination.parent.mkdir(parents=True,exist_ok=True)
    archive=dict(vec2.read_sources(svg_source)) if svg_source is not None else None
    rows=[];seen=set();groups={};counts=Counter()
    with Path(source).open(encoding='utf-8') as src:
        for line_no,line in enumerate(src,1):
            if not line.strip():continue
            try:
                r=json.loads(line)
                if not isinstance(r,dict):raise ValueError('objeto JSON esperado')
                prompt=r.get('prompt')
                if not isinstance(prompt,str) or not prompt.strip():raise ValueError('prompt não vazio obrigatório')
                if archive is not None:
                    if r.get('source') not in archive:raise ValueError('source não encontrado no arquivo de SVGs')
                    svg=archive[r['source']]
                else:svg=r.get('svg')
                canonical=vec2.canonical_svg(svg)
                d=hashlib.sha256(canonical.encode()).hexdigest()
                group=r.get('group')
                if group is not None and (not isinstance(group,str) or not group.strip()):raise ValueError('group inválido')
                group='group:'+group if group else 'hash:'+d
                if d in groups and group!=groups[d]:raise ValueError('mesmo desenho associado a grupos diferentes')
                groups[d]=group
                pair=(d,prompt)
                if pair in seen:counts['duplicates']+=1;continue
                seen.add(pair);rows.append((group,prompt,canonical,d))
            except (ValueError,TypeError,KeyError) as ex:raise ValueError(f'{source}:{line_no}: {ex}') from ex
    if not rows:raise ValueError('dataset vazio')
    unique=sorted(set(r[0] for r in rows),key=lambda g:(hashlib.sha256(f'{seed}:{g}'.encode()).digest(),g))
    if val_fraction and len(unique)<2:raise ValueError('validação requer pelo menos 2 grupos')
    nv=min(len(unique)-1,max(1,round(len(unique)*val_fraction))) if val_fraction else 0
    val_groups=set(unique[:nv]);train_drawings={d:s for g,_,s,d in rows if g not in val_groups}
    # Count unique drawings (not their different captions) as catalog documents.
    catalog=vec2.build_catalog([train_drawings[d] for d in sorted(train_drawings)],min_files,max_entries)
    lengths=[]
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.vec2-data-') as tmp:
        stage=Path(tmp);catalog.save(stage/'catalog.json')
        with (stage/'train.jsonl').open('w',encoding='utf-8') as train,(stage/'val.jsonl').open('w',encoding='utf-8') as val:
            for group,prompt,svg,d in rows:
                example=training_example(prompt,svg,catalog,context)
                example['split_group']=group
                is_val=group in val_groups;split='val' if is_val else 'train'
                (val if is_val else train).write(vec2.dump(example)+'\n')
                counts[split]+=1;lengths.append(len(example['input_ids'])-1)
        manifest={'format':'VEC2','catalog_sha256':catalog.sha,'vocab_sha256':catalog.vocab_sha,
                  'vocab_size':len(catalog.vocab),'context':context,'train':counts['train'],'val':counts['val'],
                  'duplicates':counts['duplicates'],'train_unique_drawings':len(train_drawings),'val_groups':len(val_groups),
                  'catalog_fit':'train_only','min_files':min_files,'seed':seed,'val_fraction':val_fraction,
                  'min_context':min(lengths),'max_context':max(lengths),'mean_context':statistics.mean(lengths)}
        (stage/'vocab.json').write_text(vec2.dump(catalog.vocab)+'\n',encoding='utf-8')
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        stage.rename(destination)
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('destination');p.add_argument('--svg-source')
    p.add_argument('--context',type=int,default=4096);p.add_argument('--val-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--min-files',type=int,default=2)
    p.add_argument('--max-entries',type=int,default=vec2.MAX_CATALOG)
    a=p.parse_args(argv);print(json.dumps(prepare(a.source,a.destination,a.context,a.val_fraction,a.seed,a.min_files,a.max_entries,a.svg_source),indent=2))


if __name__=='__main__':main()
