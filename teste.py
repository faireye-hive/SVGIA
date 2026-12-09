import unittest, random
from xml.etree.ElementTree import fromstring
from vetor import example, render, parse, encode, STOI, COLORS, PART_NAMES, parse_scene
from anatomia import character_example

class Test(unittest.TestCase):
    def test_dataset(self):
        r=random.Random(42)
        for _ in range(3000):
            e=example(r); p,objects=parse(e['drawing']); self.assertLessEqual(len(p),16); self.assertNotIn(STOI['<UNK>'],encode(e['prompt'])); fromstring(render(e['drawing']))
    def test_curves_and_composition(self):
        for op, segments in [('CURVE',1),('PATH2',2),('PATH3',3)]:
            drawing='PAL 1 10 20 30 '+op+' '+' '.join(['50']*(2+6*segments))+' 0 <END>'
            node=list(fromstring(render(drawing)))[0]
            self.assertEqual(node.attrib['d'].count('C '),segments)
            self.assertTrue(node.attrib['d'].endswith(' Z'))
            with self.assertRaises(ValueError): parse(drawing.replace(' 0 <END>',' <END>'))
        r=random.Random(8); found=set()
        for _ in range(1000):
            e=example(r); p,objects=parse(e['drawing'])
            self.assertLessEqual(len(encode(e['prompt']))+len(e['drawing'].split())+2,256)
            for rel, axis, direction in [('à esquerda d',0,-1),('à direita d',0,1),('acima d',1,-1),('abaixo d',1,1)]:
                if rel not in e['prompt']: continue
                found.add(rel)
                def center(layer):
                    coords=[a[axis] for l,_,_,a in objects if l==layer]
                    return sum(coords)/len(coords)
                self.assertGreater((center(1)-center(2))*direction,0)
        self.assertEqual(len(found),4)
    def test_anatomy(self):
        r=random.Random(81)
        ns={'s':'http://www.w3.org/2000/svg'}
        for _ in range(500):
            e=character_example(r,COLORS)
            self.assertNotIn(STOI['<UNK>'],encode(e['prompt']))
            self.assertLessEqual(len(encode(e['prompt']))+len(e['drawing'].split())+2,256)
            root=fromstring(render(e['drawing']))
            person=root.find("s:g[@id='g-personagem']",ns)
            self.assertIsNotNone(person)
            head=person.find("s:g[@id='g-cabeca']",ns)
            self.assertIsNotNone(head)
            self.assertIsNotNone(head.find("s:g[@id='g-olho-esquerdo']",ns))
            ids=[n.attrib['id'] for n in root.iter() if 'id' in n.attrib]
            self.assertEqual(len(ids),len(set(ids)))
            self.assertTrue(all('g-'+name in ids for name in PART_NAMES))
            palette,objects,paths=parse_scene(e['drawing'])
            self.assertEqual(len(paths),len(objects))
    def test_invalid_groups(self):
        for suffix in ['PART 1 <END>', 'PART 0 <END>', 'ENDPART <END>',
                       'PART 0 LAYER 1 ENDPART <END>',
                       'PART 0 PART 1 PART 7 ENDPART ENDPART ENDPART <END>',
                       'PART 0 ENDPART PART 0 ENDPART <END>']:
            with self.assertRaises(ValueError): parse('PAL 1 0 0 0 '+suffix)
    def test_invalid(self):
        for text in ['PAL 17','PAL 1 0 0 0 RECT 0 0 10 10 1 <END>','PAL 1 0 0 0 <script> <END>','PAL 1 0 0 0 <END> extra']:
            with self.assertRaises(ValueError): parse(text)
    def test_ids(self):
        self.assertIn('id="o000"',render(example(random.Random(1))['drawing']))
if __name__=='__main__': unittest.main()
