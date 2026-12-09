import unittest, random
from xml.etree.ElementTree import fromstring
from vetor import example, render, parse, encode, STOI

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
    def test_invalid(self):
        for text in ['PAL 17','PAL 1 0 0 0 RECT 0 0 10 10 1 <END>','PAL 1 0 0 0 <script> <END>','PAL 1 0 0 0 <END> extra']:
            with self.assertRaises(ValueError): parse(text)
    def test_ids(self):
        self.assertIn('id="o000"',render(example(random.Random(1))['drawing']))
if __name__=='__main__': unittest.main()
