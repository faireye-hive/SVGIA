"""Prepare VEC1 training sequences from JSONL with prompt + inline SVG.

An independent dataset contract: never pass this file to the legacy Image trainer.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import tempfile

from .codec import VOCAB, STOI, encode, decode, tokenize, detokenize, canonical_svg, text_ids

VOCAB_SHA256 = hashlib.sha256(json.dumps(VOCAB,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def training_example(prompt, svg, context=4096):
    if not isinstance(prompt,str) or not prompt.strip() or not isinstance(svg,str):
        raise ValueError('prompt não vazio e svg texto são obrigatórios')
    drawing=encode(svg)
    target=tokenize(drawing)
    if detokenize(target)!=drawing or decode(drawing)!=canonical_svg(svg):
        raise ValueError('round-trip VEC divergente')
    prefix=[STOI['<BOS>'],*text_ids(prompt),STOI['<DRAW>']]
    ids=prefix+target+[STOI['<EOS>']]
    if len(ids)-1>context:
        raise ValueError(f'contexto excedido: {len(ids)-1} > {context}; sem truncamento')
    return {'format':'VEC1','vocab_sha256':VOCAB_SHA256,'prompt':prompt,
            'drawing':drawing,'input_ids':ids,'prefix_length':len(prefix),
            'drawing_sha256':hashlib.sha256(canonical_svg(svg).encode()).hexdigest()}


def causal_pair(row):
    """Teacher-forcing: mask prompt and learn only drawing plus EOS."""
    ids=row['input_ids']; n=row['prefix_length']
    if row['format']!='VEC1' or row['vocab_sha256']!=VOCAB_SHA256:
        raise ValueError('formato/vocabulário incompatível')
    if not (isinstance(n,int) and 2<=n<len(ids) and ids[0]==STOI['<BOS>']
            and ids[n-1]==STOI['<DRAW>'] and ids[-1]==STOI['<EOS>']):
        raise ValueError('sequência inválida')
    if any(type(i) is not int or not 0<=i<len(VOCAB) for i in ids):
        raise ValueError('ID de token inválido')
    return ids[:-1],[-100]*(n-1)+ids[n:]


def generated_svg(ids):
    """Validate the generated drawing IDs (without prompt, with optional EOS)."""
    if ids and ids[-1]==STOI['<EOS>']: ids=ids[:-1]
    return decode(detokenize(ids))


def prepare(source, destination, context=4096, val_fraction=.1, seed=42, skip_invalid=False):
    source=Path(source); destination=Path(destination)
    if context<1 or not 0<=val_fraction<1: raise ValueError('contexto/fração inválidos')
    if destination.exists(): raise ValueError('diretório de saída já existe; use outro')
    destination.parent.mkdir(parents=True,exist_ok=True)
    lengths=[]; counts=Counter(); seen=set()
    # Stage every output so an invalid input never leaves partial training files.
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.vec-') as tmp:
        stage=Path(tmp)
        with source.open(encoding='utf-8') as src, (stage/'train.jsonl').open('w',encoding='utf-8') as train, (stage/'val.jsonl').open('w',encoding='utf-8') as val, (stage/'rejected.jsonl').open('w',encoding='utf-8') as reject:
            for line_no,line in enumerate(src,1):
                if not line.strip(): continue
                try:
                    row=json.loads(line)
                    if not isinstance(row,dict): raise ValueError('objeto JSON esperado')
                    example=training_example(row.get('prompt'),row.get('svg'),context)
                except (ValueError,TypeError,UnicodeError) as e:
                    if not skip_invalid: raise ValueError(f'{source}:{line_no}: {e}') from e
                    counts['rejected']+=1
                    reject.write(json.dumps({'line':line_no,'reason':str(e)},ensure_ascii=False)+'\n')
                    continue
                digest=example['drawing_sha256']
                pair=(digest,example['prompt'])
                if pair in seen: counts['duplicates']+=1; continue
                seen.add(pair)
                # All exact same canonical drawings stay in the same split,
                # even if their descriptions differ.
                h=hashlib.sha256(f'{seed}:{digest}'.encode()).digest()
                split='val' if int.from_bytes(h[:8],'big')/2**64<val_fraction else 'train'
                (val if split=='val' else train).write(json.dumps(example,ensure_ascii=False,separators=(',',':'))+'\n')
                counts[split]+=1; lengths.append(len(example['input_ids'])-1)
        if not counts['train']: raise ValueError('nenhum exemplo de treino; reduza a fração de validação ou acrescente dados')
        manifest={'format':'VEC1','vocab_sha256':VOCAB_SHA256,'vocab_size':len(VOCAB),
                  'context':context,'val_fraction':val_fraction,'seed':seed,
                  'train':counts['train'],'val':counts['val'],'duplicates':counts['duplicates'],
                  'rejected':counts['rejected'],'min_context':min(lengths),
                  'max_context':max(lengths),'mean_context':statistics.mean(lengths)}
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        (stage/'vocab.json').write_text(json.dumps(VOCAB,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
        stage.rename(destination)
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path); p.add_argument('destination',type=Path)
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--val-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--skip-invalid',action='store_true')
    a=p.parse_args(argv)
    print(json.dumps(prepare(a.source,a.destination,a.context,a.val_fraction,a.seed,a.skip_invalid),indent=2))


if __name__=='__main__': main()
