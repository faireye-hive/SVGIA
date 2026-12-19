import json
from pathlib import Path
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

try:
    import numpy as np
    from PIL import Image, ImageDraw
    from svgia.vector import png_to_svg as trace
    from svgia.vector import vec2
    AVAILABLE=True
except ImportError:
    AVAILABLE=False


@unittest.skipUnless(AVAILABLE,'optional Pillow and NumPy required')
class PNGTraceTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def save(self,mask,name='mask.png'):
        p=self.root/name
        Image.fromarray(np.where(mask,0,255).astype(np.uint8)).save(p)
        return p

    def test_threshold_and_empty(self):
        gray=np.array([[0,0,255,255]],dtype=np.uint8)
        self.assertEqual(trace.otsu(gray),127)
        p=self.save(np.zeros((8,9),dtype=bool))
        svg,report=trace.convert(p,trace.Settings(engine='exact'))
        self.assertEqual(report['paths'],0)
        self.assertEqual(report['ink_pixels'],0)
        self.assertEqual(vec2.decode(vec2.encode(svg)),vec2.canonical_svg(svg))

    def test_alpha_and_invert(self):
        p=self.root/'alpha.png'
        im=Image.new('RGBA',(3,1),(0,0,0,0));im.putpixel((1,0),(0,0,0,255));im.putpixel((2,0),(255,255,255,255));im.save(p)
        normal,_,_=trace.image_mask(p,trace.Settings(threshold=127))
        inverse,_,_=trace.image_mask(p,trace.Settings(threshold=127,invert=True))
        self.assertEqual(normal.tolist(),[[False,True,False]])
        self.assertEqual(inverse.tolist(),[[False,False,True]])

    def test_exact_svg_is_real_vector(self):
        m=np.zeros((12,14),dtype=bool);m[1:10,2:12]=True;m[4:7,5:9]=False
        p=self.save(m);svg,r=trace.convert(p,trace.Settings(engine='exact',grid_scale=2))
        root=ET.fromstring(svg)
        self.assertEqual(root.get('viewBox'),'0 0 28 24')
        self.assertEqual(root.get('width'),'14')
        self.assertFalse(root.findall('.//{'+trace.vec.NS+'}image'))
        self.assertEqual(r['paths'],1)
        self.assertEqual(vec2.decode(vec2.encode(svg)),vec2.canonical_svg(svg))

    @unittest.skipUnless(shutil.which('inkscape'),'optional Inkscape raster evaluation')
    def test_exact_random_diagonal_holes(self):
        m=np.random.default_rng(0).random((32,32))>.6
        m[0:12,0:12]=True;m[2:10,2:10]=False;m[4:8,4:8]=True;m[5:7,5:7]=False
        p=self.save(m);_,r=trace.convert(p,trace.Settings(engine='exact'),evaluate=True)
        self.assertEqual(r['different_pixels'],0)
        self.assertEqual(r['ink_iou'],1.0)

    def test_potrace_available(self):
        if not trace.load_potrace():self.skipTest('system libpotrace not installed')
        p=self.root/'rings.png';im=Image.new('L',(160,160),255);d=ImageDraw.Draw(im)
        d.ellipse((8,8,152,152),fill=0);d.ellipse((22,22,138,138),fill=255)
        d.ellipse((42,42,118,118),fill=0);d.ellipse((58,58,102,102),fill=255)
        d.ellipse((72,72,88,88),fill=0);im.save(p)
        svg,r=trace.convert(p,trace.Settings(engine='potrace'),evaluate=bool(shutil.which('inkscape')))
        self.assertIn(' C ',svg);self.assertEqual(r['paths'],3)
        self.assertEqual(vec2.decode(vec2.encode(svg)),vec2.canonical_svg(svg))
        if 'ink_iou'in r:self.assertGreater(r['ink_iou'],.95)

    def test_integer_grid_token_saving(self):
        if not trace.load_potrace():self.skipTest('system libpotrace not installed')
        p=self.root/'ellipse.png';im=Image.new('L',(320,320),255);ImageDraw.Draw(im).ellipse((19,21,301,297),outline=0,width=7);im.save(p)
        _,a=trace.convert(p,trace.Settings(engine='potrace',precision=2))
        _,b=trace.convert(p,trace.Settings(engine='potrace',precision=0,grid_scale=2))
        self.assertLess(b['vec2_tokens_local'],a['vec2_tokens_local'])
        self.assertEqual(b['source_width'],a['source_width'])

    def test_batch_and_no_overwrite(self):
        d=self.root/'source';d.mkdir();(d/'nested').mkdir()
        Image.new('L',(12,12),0).save(d/'a.png')
        Image.new('L',(12,12),255).save(d/'nested'/'b.PNG')
        out=self.root/'out'
        result=trace.batch(d,out,trace.Settings(engine='exact'))
        self.assertEqual(len(result),2);self.assertTrue((out/'nested'/'b.svg').exists())
        self.assertEqual(len(json.loads((out/'trace-report.json').read_text())['files']),2)
        with self.assertRaises(ValueError):trace.batch(d,out,trace.Settings(engine='exact'))

    def test_batch_failure_is_atomic(self):
        d=self.root/'src';d.mkdir();Image.new('L',(10,10),0).save(d/'a.png')
        (d/'b.png').write_text('invalid png')
        out=self.root/'out'
        with self.assertRaises(OSError):trace.batch(d,out,trace.Settings(engine='exact'))
        self.assertFalse(out.exists())

    def test_resize_dimensions_and_settings(self):
        p=self.save(np.ones((100,200),dtype=bool))
        svg,r=trace.convert(p,trace.Settings(engine='exact',max_side=50))
        self.assertEqual((r['trace_width'],r['trace_height']),(50,25))
        self.assertEqual(ET.fromstring(svg).get('width'),'200')
        with self.assertRaises(ValueError):trace.Settings(threshold=256)
        with self.assertRaises(ValueError):trace.Settings(grid_scale=3)
        with self.assertRaises(ValueError):trace.convert(p,trace.Settings(engine='exact',despeckle=1))

    def test_reject_wrong_image_type(self):
        p=self.root/'not.png';Image.new('L',(5,5),0).save(p,format='JPEG')
        with self.assertRaises(ValueError):trace.convert(p,trace.Settings(engine='exact'))


if __name__=='__main__':unittest.main()
