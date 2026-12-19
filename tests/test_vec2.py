import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from svgia.vector import vec, vec2, vec2_dataset

NS=vec.NS

def svg(inner,ns=NS):
    return f'<svg xmlns="{ns}" width="100" height="100" viewBox="0 0 100 100">{inner}</svg>'

PATH='M 0 10 C 10 20 20 30 40 50 Q 60 70 80 90 Z'
GROUP=f'<g id="face"><path d="{PATH}" fill="#123456" stroke="#123456" stroke-width="1"/><circle cx="10" cy="10" r="2"/></g>'


class VEC2Test(unittest.TestCase):
    def assert_roundtrip(self,s,catalog=vec2.EMPTY):
        encoded=vec2.encode(s,catalog)
        self.assertEqual(vec2.decode(encoded,catalog),vec2.canonical_svg(s))
        self.assertEqual(vec2.detokenize(vec2.tokenize(encoded,catalog),catalog),encoded)
        return encoded

    def test_shared_group_and_determinism(self):
        a=svg(GROUP+'<circle cx="2" cy="3" r="4"/>')
        b=svg(GROUP+'<circle cx="4" cy="5" r="6"/>')
        c=vec2.build_catalog([a,b])
        self.assertEqual(c.sha,vec2.build_catalog([b,a]).sha)
        self.assertEqual(len(c.components),1)
        enc=self.assert_roundtrip(a,c)
        self.assertIn('c@0',enc)
        self.assertLess(len(vec2.tokenize(enc,c)),len(vec2.tokenize(vec2.encode(a))))
        self.assertIn('c@0',c.vocab)

    def test_shared_path_and_style(self):
        a=svg(f'<path d="{PATH}" fill="#123456" stroke="#123456" stroke-width="1"/>')
        b=svg(f'<path d="{PATH}" transform="translate(2 3)" fill="#123456" stroke="#123456" stroke-width="1"/>')
        c=vec2.build_catalog([a,b])
        enc=self.assert_roundtrip(b,c)
        self.assertIn('p@0',enc)
        self.assertIn('s@0',enc)
        self.assertEqual(len(c.paths),1)
        # One learned ID for the path reference, not a byte sequence.
        self.assertIn(c.vocab.index('p@0'),vec2.tokenize(enc,c))

    def test_unseen_path_inline(self):
        base=svg(f'<path d="{PATH}"/>')
        c=vec2.build_catalog([base,svg(f'<path d="{PATH}" fill="red"/>')])
        unseen=svg('<path d="M1 2Q3 4 5 6Z"/>')
        self.assertNotIn('p@',self.assert_roundtrip(unseen,c))

    def test_local_references(self):
        p=f'<path d="{PATH}" fill="red" stroke="blue"/>'
        s=svg(p+f'<path d="{PATH}" fill="green" stroke="blue"/>'+p)
        enc=self.assert_roundtrip(s)
        self.assertIn('p=',enc);self.assertIn('c=',enc)

    def test_css_text_use_and_repair(self):
        s=svg('<style>.skin { fill: #ffe3d3; stroke: #000; }</style><defs><path id="shape" d="M0 0L4 4"/></defs><use href="#shape" class="skin" x="2" y="3"/><text font-size="12" font-family="Arial, sans-serif" font-weight="bold" text-anchor="middle" x="3" y="4">João</text><g data-parte="rosto" data-tamanho="x" display="none"/>','http://w3.org')
        v=self.assert_roundtrip(s)
        self.assertIn(NS,vec2.decode(v))
        self.assertIn('João',vec2.decode(v))
        self.assertTrue(vec2.normalize(s)[1])

    def test_wrong_catalog_rejected(self):
        a=svg(f'<path d="{PATH}"/>')
        c=vec2.build_catalog([a,a])
        enc=vec2.encode(a,c)
        with self.assertRaises(ValueError):vec2.decode(enc,vec2.EMPTY)
        with self.assertRaises(ValueError):vec2.tokenize(enc,vec2.EMPTY)
        with self.assertRaises(ValueError):vec2.decode(enc.replace('p@0','p@999'),c)

    def test_catalog_loading(self):
        a=svg(GROUP);c=vec2.build_catalog([a,a])
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'catalog.json';c.save(f)
            d=vec2.Catalog.load(f);self.assertEqual(c,d)
            self.assert_roundtrip(a,d)
            bad=c.object();bad['components']=['c@0'];f.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):vec2.Catalog.load(f)

    def test_reject_unsafe_svg(self):
        samples=['<script>alert(1)</script>','<g onclick="alert(1)"/>',
                 '<style>@import url(https://example.org/a.css);</style>',
                 '<style>.skin { fill: url(https://example.org/a); }</style>',
                 '<style>path { fill: red; }</style>',
                 '<use href="https://example.org/a.svg#x"/>',
                 '<g id="x"><use href="#x"/></g>',
                 '<image href="https://example.org/x"/>',
                 '<path d="M 1 2" fill="url(#missing)"/>',
                 '<g id="x"/><g id="x"/>',
                 '<svg/>']
        for code in samples:
            with self.subTest(code=code),self.assertRaises(ValueError):vec2.encode(svg(code))
        with self.assertRaises(ValueError):vec2.encode('<!DOCTYPE svg [<!ENTITY x "X">]>'+svg('<title>&x;</title>'))

    def test_expansion_limit(self):
        # local repeated subtrees double at each level; no global references
        seq='V > G / '
        for i in range(15):seq+=f'G > c= {i} c= {i} ! '
        with self.assertRaises(ValueError):vec2.decode('V2 '+vec.quote(vec2.EMPTY.sha)+' '+seq+'! END')

    def test_corpus_zip_safe_and_report(self):
        a=svg(GROUP);b=svg(GROUP+'<rect x="0" y="0" width="2" height="2"/>','http://w3.org')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'src.zip';dst=root/'out'
            with zipfile.ZipFile(src,'w') as z:
                z.writestr('../a.svg',a);z.writestr('b.svg',b)
            report=vec2.corpus(src,dst)
            self.assertEqual(report['files'],2);self.assertEqual(report['namespace_repaired'],1)
            self.assertTrue(report['roundtrip'])
            self.assertEqual(report['packed_bytes'],report['vec2_bytes']+report['catalog_bytes'])
            self.assertFalse((root/'a.svg').exists())
            cat=vec2.Catalog.load(dst/'catalog.json')
            self.assertEqual(vec2.decode((dst/'drawings/00000.vec').read_text(),cat),vec2.canonical_svg(a))

    def test_dataset_train_only(self):
        # Choose distinct groups deterministically; the val-only curve must never enter the catalog.
        groups=['family-a','family-b','family-c']
        val=min(groups,key=lambda g:hashlib.sha256(f'42:group:{g}'.encode()).digest())
        unique='M 11 22 C 33 44 55 66 77 88 Z'
        records=[]
        for i,g in enumerate(groups):
            d=unique if g==val else PATH
            records.append(dict(prompt=f'personagem {i}',svg=svg(f'<path d="{d}" fill="red"/><circle cx="{i}" cy="2" r="3"/>'),group=g))
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'source.jsonl';dest=root/'dataset'
            src.write_text('\n'.join(json.dumps(r) for r in records))
            m=vec2_dataset.prepare(src,dest,context=4096,val_fraction=.33)
            self.assertEqual((m['train'],m['val']),(2,1))
            c=vec2.Catalog.load(dest/'catalog.json')
            self.assertNotIn(unique,c.paths);self.assertIn(PATH,c.paths)
            row=json.loads((dest/'val.jsonl').read_text())
            self.assertEqual(row['split_group'],'group:'+val)
            x,y=vec2_dataset.causal_pair(row,c)
            self.assertEqual(len(x),len(y))
            self.assertTrue(all(i==-100 for i in y[:row['prefix_length']-1]))
            self.assertEqual(vec2_dataset.generated_svg(row['input_ids'][row['prefix_length']:],c),vec2.canonical_svg(next(r['svg'] for r in records if r['group']==val)))
            with self.assertRaises(ValueError):vec2_dataset.causal_pair(row,vec2.EMPTY)
            with self.assertRaises(ValueError):vec2_dataset.prepare(src,root/'small',context=2,val_fraction=.33)
            self.assertFalse((root/'small').exists())

    def test_legacy_vocab_unchanged(self):
        self.assertEqual(len(vec.VOCAB),4554)
        self.assertEqual(vec2.EMPTY.vocab[:len(vec.VOCAB)],vec.VOCAB)
        self.assertEqual(len(vec2.EMPTY.vocab),len(set(vec2.EMPTY.vocab)))


if __name__=='__main__':unittest.main()
