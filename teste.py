import unittest, random
from xml.etree.ElementTree import fromstring
from vetor import example, render, parse, encode, STOI

class Test(unittest.TestCase):
    def test_dataset(self):
        r=random.Random(42)
        for _ in range(3000):
            e=example(r); p,objects=parse(e['drawing']); self.assertLessEqual(len(p),16); self.assertNotIn(STOI['<UNK>'],encode(e['prompt'])); fromstring(render(e['drawing']))
    def test_invalid(self):
        for text in ['PAL 17','PAL 1 0 0 0 RECT 0 0 10 10 1 <END>','PAL 1 0 0 0 <script> <END>','PAL 1 0 0 0 <END> extra']:
            with self.assertRaises(ValueError): parse(text)
    def test_ids(self):
        self.assertIn('id="o000"',render(example(random.Random(1))['drawing']))
if __name__=='__main__': unittest.main()
