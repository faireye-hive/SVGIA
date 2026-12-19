import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from svgia.vector import vec
from svgia.vector.vec_dataset import training_example, causal_pair, generated_svg, prepare

FIXTURE=Path(__file__).parent/'fixtures'/'vec_character.svg'

def svg(content):
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 500">'+content+'</svg>'


class VECTests(unittest.TestCase):
    def assert_roundtrip(self,s):
        v=vec.encode(s)
        self.assertEqual(vec.decode(v),vec.canonical_svg(s))
        self.assertEqual(vec.detokenize(vec.tokenize(v)),v)
        return v

    def test_character(self):
        src=FIXTURE.read_text()
        v=self.assert_roundtrip(src)
        self.assertLess(len(v.encode()),len(src.encode()))
        self.assertIn(' ~ ',v)
        self.assertIn(' U ',v)
        self.assertEqual(len(vec.VOCAB),len(set(vec.VOCAB)))
        restored=ET.fromstring(vec.decode(v))
        self.assertEqual(len(list(restored.iter())),len(list(ET.fromstring(src).iter())))
        self.assertIn('character-hair-front',vec.decode(v))

    def test_mirror_exact_and_asymmetry(self):
        v=self.assert_roundtrip(svg('<path d="M1 2 Q3 4 5 6Z"/><path d="M9 2Q7 4 5 6Z"/><path d="M9 3Q7 4 5 6Z"/>'))
        self.assertIn('d ~ 0 10',v)
        self.assertEqual(v.count('d ~'),1)

    def test_style_palette_and_reuse(self):
        g='<g fill="#fff" stroke="#111"><circle cx="1" cy="2" r="3"/></g>'
        v=self.assert_roundtrip(svg(g+g))
        self.assertIn('K 2',v); self.assertIn('S 1',v); self.assertIn('U ',v)

    def test_relative_implicit_and_arcs(self):
        self.assert_roundtrip(svg('<path d="M1.25-2.5 3 4 l2 3 h4 v-2 C1 2 3 4 5 6 A2 3 0 0 1 9 9z"/>'))

    def test_text_and_metadata(self):
        self.assert_roundtrip(svg('<title>João &amp; Lúcia</title><desc>Texto ✨</desc><g aria-label="a &quot;b&quot;" data-component="rosto"><path d="M0 0L1 1"/></g>'))

    def test_reject_svg(self):
        for s in (svg('<script>alert(1)</script>'),svg('<g onclick="alert(1)"/>'),
                  svg('<image href="https://example.com/foo"/>'),svg('<path style="fill:red" d="M0 0"/>'),
                  svg('<path fill="url(https://example.com)" d="M0 0"/>'),
                  svg('<g id="a"/><g id="a"/>'),svg('<path fill="url(#missing)" d="M0 0"/>'),
                  '<!DOCTYPE svg [<!ENTITY x "bad">]>'+svg('<title>&x;</title>'),
                  svg('<path d="M0 0L1"/>'),svg('<foreignObject/>')):
            with self.subTest(s=s),self.assertRaises(ValueError): vec.encode(s)

    def test_reject_vec(self):
        for v in ('V1 K 0 S 0 V > P F "url(javascript:alert(1))" / ! END',
                  'V1 K 0 S 0 V > U 0 ! END','V1 K 0 S 0 V > P d ~ 0 10 / ! END',
                  'V1 K 0 S 0 V / END EXTRA','V1 K 0 S 0 V > P d M 1 ; / ! END',
                  'V1 K 0 S 0 V > G i "x" / U 0 ! END','V1 K 0 S 0 V > T : "\\u0000" / ! END'):
            with self.subTest(v=v),self.assertRaises(ValueError): vec.decode(v)

    def test_expansion_limit(self):
        v='V1 K 0 S 0 V > G / '
        # Doubling expansion with only a few explicit tokens.
        for i in range(14): v+=f'G > U {i} U {i} ! '
        with self.assertRaises(ValueError): vec.decode(v+'! END')

    def test_tokenizer_invalid(self):
        for ids in ([vec.STOI['<STR>']],[-1],[True],[vec.STOI['<PAD>']]):
            with self.assertRaises(ValueError): vec.detokenize(ids)

    def test_dataset(self):
        row=training_example('retrato anime',FIXTURE.read_text(),4096)
        x,y=causal_pair(row)
        self.assertEqual(len(x),len(y))
        self.assertTrue(all(t==-100 for t in y[:row['prefix_length']-1]))
        self.assertEqual(generated_svg(row['input_ids'][row['prefix_length']:]),vec.canonical_svg(FIXTURE.read_text()))
        with self.assertRaises(ValueError): training_example('retrato',FIXTURE.read_text(),100)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); source=root/'in.jsonl'; dest=root/'out'
            record=json.dumps({'prompt':'retrato','svg':FIXTURE.read_text()})
            source.write_text(record+'\n'+record+'\n'+json.dumps({'prompt':'x','svg':'bad'})+'\n')
            with self.assertRaises(ValueError): prepare(source,dest,val_fraction=0)
            self.assertFalse(dest.exists())
            m=prepare(source,dest,val_fraction=0,skip_invalid=True)
            self.assertEqual((m['train'],m['duplicates'],m['rejected']),(1,1,1))
            self.assertTrue((dest/'vocab.json').exists())


if __name__=='__main__': unittest.main()
