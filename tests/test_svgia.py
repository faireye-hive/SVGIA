import unittest, random
from xml.etree.ElementTree import fromstring
from svgia.vector.vetor import example, render, parse, encode, STOI, COLORS, PART_NAMES, parse_scene, VOCAB
from svgia.vector.anatomia import character_example
from svgia.vector.componentes import COMP_COUNT, translated
from svgia.evaluation.comparar import compare
from svgia.vector.estilos import STYLES, styled_example
from svgia.vector.componentes import TEMPLATES, NAMES

class Test(unittest.TestCase):
    def test_cached_transformer_logits_and_generation(self):
        import torch
        from svgia.image.modelo import Model
        from svgia.image.gerar import generate
        torch.set_num_threads(1); torch.manual_seed(2026)
        model=Model(dim=48,layers=2,heads=4,context=64).eval()
        x=torch.randint(0,len(VOCAB),(1,13))
        with torch.inference_mode():
            expected=model(x)
            cached=None; pieces=[]
            for i in range(x.shape[1]):
                logits,cached=model.forward_with_cache(x[:,i:i+1],cached)
                pieces.append(logits)
            actual=torch.cat(pieces,dim=1)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-5)
        prompt='um personagem estilo anime com cabelo azul curto e olhos marrons camisa verde braços abaixados sorrindo'
        self.assertEqual(generate(model,prompt,use_cache=True),generate(model,prompt,use_cache=False))

    def test_int8_checkpoint_roundtrip_and_fidelity(self):
        import torch
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from svgia.image.modelo import Model
        from svgia.image.modelo_io import load_image_model,save_int8_checkpoint
        from svgia.image.quantizar import fidelity
        torch.set_num_threads(1); torch.manual_seed(91)
        model=Model(dim=48,layers=2,heads=4,context=96).eval()
        ck={'config':model.config,'vocab':VOCAB,'model':model.state_dict(),'step':3}
        prompt='um personagem estilo anime cabelo azul olhos verdes camisa roxa'
        with TemporaryDirectory() as folder:
            source=Path(folder)/'float.pt'; target=Path(folder)/'int8.pt'
            torch.save(ck,source)
            save_int8_checkpoint(source,target)
            loaded,meta=load_image_model(target,threads=1)
            metrics=fidelity(model,loaded,prompt)
            self.assertEqual(meta['quantization'],'dynamic-int8')
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
            self.assertGreaterEqual(metrics['top1_agreement'],0.75)
            self.assertLess(target.stat().st_size,source.stat().st_size)
            from svgia.image.gerar import generate
            drawing=generate(loaded,prompt)
            fromstring(render(drawing))

    def test_onnx_export_dynamic_sequence(self):
        import torch
        try:
            import onnx, onnxruntime
        except ImportError:
            self.skipTest('ONNX e ONNX Runtime são opcionais')
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from svgia.image.modelo import Model
        from svgia.image.exportar_onnx import export_model
        torch.manual_seed(204)
        model=Model(dim=24,layers=1,heads=4,context=32).eval()
        with TemporaryDirectory() as folder:
            source=Path(folder)/'float.pt'; output=Path(folder)/'image.onnx'
            torch.save({'config':model.config,'vocab':VOCAB,'model':model.state_dict()},source)
            result=export_model(source,output,opset=17)
            self.assertTrue(result['runtime_equivalence_checked'])
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix('.manifest.json').is_file())

    def test_version_regressions_01_to_08(self):
        # Cumulative compatibility checks for published grammar and modules.
        fixtures=[
            'PAL 1 1 2 3 RECT 10 10 30 20 0 <END>',
            'PAL 1 1 2 3 PATH2 10 10 20 20 30 30 40 40 50 50 60 60 70 70 0 <END>',
            'PAL 1 1 2 3 PART 0 PART 1 COMP 0 128 128 16 16 0 0 0 ENDPART ENDPART <END>',
        ]
        for drawing in fixtures:
            fromstring(render(drawing))
        from svgia.motion.motion import sample, animate_svg
        from svgia.motion.rig import Rig
        drawing=styled_example(random.Random(7),COLORS,'anime',neutral_arms=True)['drawing']
        self.assertIsNotNone(Rig(drawing).svg())
        clip=sample(random.Random(8),'acenar')['clip']
        fromstring(animate_svg(drawing,clip))
        from svgia.motion.animar import run
        pipeline=run('anime acenando',demo=True,seed=8)
        fromstring(animate_svg(pipeline[0],pipeline[1]))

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
    def test_components(self):
        for seed in range(100):
            a=character_example(random.Random(seed),COLORS,compact=False)
            b=character_example(random.Random(seed),COLORS,compact=True)
            self.assertEqual(a['prompt'],b['prompt'])
            pa,oa,ga=parse_scene(a['drawing'])
            pb,ob,gb=parse_scene(b['drawing'])
            self.assertEqual(pa,pb)
            def expanded(objects,groups):
                items=[]
                for layer,idx,op,args in objects:
                    if op=='COMP':
                        kind,x,y,sx,sy,rot,c1,c2=args
                        self.assertEqual((sx,sy,rot),(16,16,0))
                        for kind2,vals in translated(kind,x,y,c1,c2):
                            items.append((layer,groups[idx],kind2,vals))
                    else: items.append((layer,groups[idx],op,args))
                return items
            self.assertEqual(expanded(oa,ga),expanded(ob,gb))
            self.assertLess(len(b['drawing'].split()),len(a['drawing'].split()))
            fromstring(render(b['drawing']))
        raw,compact=compare(100)
        self.assertLess(compact,raw)
    def test_component_bounds(self):
        prefix='PAL 2 255 255 255 0 0 0 COMP '
        for args in [f'{COMP_COUNT} 128 128 16 16 0 0 1','0 128 128 0 16 0 0 1',
                     '0 128 128 16 65 0 0 1','0 128 128 16 16 0 2 1',
                     '0 128 128 16 16 0 0 2']:
            with self.assertRaises(ValueError): parse(prefix+args+' <END>')
        root=fromstring(render(prefix+'0 128 128 32 8 64 0 1 <END>'))
        node=list(root)[0]
        self.assertEqual(node.attrib['transform'],'translate(128 128) rotate(90) scale(2 0.5)')
        self.assertEqual(len(node),2)
    def test_styles(self):
        self.assertEqual(len(TEMPLATES),len(NAMES))
        self.assertEqual(len(TEMPLATES),COMP_COUNT)
        ns={'s':'http://www.w3.org/2000/svg'}
        for seed in range(100):
            ids_by_style=[]
            for style in STYLES:
                e=styled_example(random.Random(seed),COLORS,style)
                self.assertIn('estilo '+style,e['prompt'])
                self.assertNotIn(STOI['<UNK>'],encode(e['prompt']))
                self.assertLessEqual(len(encode(e['prompt']))+len(e['drawing'].split())+2,256)
                pal,objs,paths=parse_scene(e['drawing'])
                self.assertLessEqual(len(pal),16)
                root=fromstring(render(e['drawing']))
                ids=[n.attrib['id'] for n in root.iter() if 'id' in n.attrib]
                self.assertEqual(len(ids),len(set(ids)))
                self.assertTrue(all('g-'+name in ids for name in PART_NAMES))
                face_ids=[a[0] for layer,idx,op,a in objs if op=='COMP' and paths[idx]==(0,1)]
                self.assertEqual(face_ids,[16 if style=='anime' else 17,18])
                eye_ids=[a[0] for layer,idx,op,a in objs if op=='COMP' and paths[idx][-1:] in [(3,),(4,)]]
                self.assertEqual(len(eye_ids),2)
                self.assertEqual(eye_ids[0],eye_ids[1])
                ids_by_style.append(eye_ids[0])
            self.assertEqual(len(set(ids_by_style)),3)
    def test_rig(self):
        from svgia.motion.rig import Rig, POSES, LIMITS
        ns={'s':'http://www.w3.org/2000/svg'}
        for style in STYLES:
            for seed in range(12):
                drawing=styled_example(random.Random(seed),COLORS,style)['drawing']
                rig=Rig(drawing)
                self.assertEqual(set(rig.joints),set(LIMITS))
                rest=rig.svg()
                root=fromstring(rest)
                upper=root.find(".//s:g[@id='j-ombro-direito']",ns)
                self.assertIsNotNone(upper.find("s:g[@id='j-cotovelo-direito']",ns))
                leg=root.find(".//s:g[@id='j-quadril-esquerdo']",ns)
                self.assertIsNotNone(leg.find("s:g[@id='j-joelho-esquerdo']",ns))
                ids=[node.get('id') for node in root.iter() if node.get('id')]
                self.assertEqual(len(ids),len(set(ids)))
                for pose in POSES.values():
                    rig.set_pose(pose)
                    fromstring(rig.svg())
                self.assertNotEqual(rest,rig.svg())
                self.assertEqual(rest,rig.set_pose({}).svg())
                rig.set_pose({'cotovelo-direito':40},(12,-8))
                moved=fromstring(rig.svg())
                self.assertIn('rotate(40 ',moved.find(".//s:g[@id='j-cotovelo-direito']",ns).get('transform'))
                self.assertTrue(moved.find(".//s:g[@id='g-personagem']",ns).get('transform').startswith('translate(12 -8)'))
                before=rig.svg()
                for invalid in [{'inexistente':5},{'cabeca':46},{'cabeca':float('nan')}]:
                    with self.assertRaises(ValueError): rig.set_pose(invalid)
                    self.assertEqual(before,rig.svg())
        with self.assertRaises(ValueError): Rig('PAL 1 0 0 0 CIRCLE 50 50 20 0 <END>')
        with self.assertRaises(ValueError): Rig(character_example(random.Random(1),COLORS,compact=False)['drawing'])
    def test_motion(self):
        from svgia.motion.motion import ACTIONS, JOINTS, FRAMES, DIM, sample, validate, interpolate, animate_svg, write_frames
        from tempfile import TemporaryDirectory
        from pathlib import Path
        ns={'s':'http://www.w3.org/2000/svg'}
        drawing=styled_example(random.Random(1),COLORS,'anime',neutral_arms=True)['drawing']
        for action in ACTIONS:
            for seed in range(20):
                clip=sample(random.Random(seed),action)['clip']
                self.assertEqual(len(clip['frames']),FRAMES)
                self.assertEqual(len(clip['frames'][0]),DIM)
                for i in range(FRAMES):
                    angles,xy=interpolate(clip,clip['duration']*i/(FRAMES-1))
                    for a,b in zip(list(angles.values())+list(xy),clip['frames'][i]):
                        self.assertAlmostEqual(a,b)
                root=fromstring(animate_svg(drawing,clip))
                anim=root.findall('.//s:animateTransform',ns)
                self.assertEqual(len(anim),len(JOINTS)+1)
                self.assertTrue(all(len(n.get('values').split(';'))==FRAMES for n in anim))
        clip=sample(random.Random(42),'acenar')['clip']
        with TemporaryDirectory() as folder:
            count=write_frames(drawing,clip,folder,4)
            self.assertEqual(len(list(Path(folder).glob('*.svg'))),count)
        for bad in [{'duration':float('nan'),'frames':clip['frames']},
                    {'duration':1,'frames':[[0]*DIM]*2},
                    {'duration':1,'frames':[[999]*DIM]*FRAMES}]:
            with self.assertRaises(ValueError): validate(bad)
    def test_pipeline(self):
        from svgia.motion.animar import parse_prompt,run
        from svgia.motion.motion import animate_svg,validate
        prompt='Um personagem anime de cabelo azul longo, olhos verdes, camisa roxa, caminhando lentamente para a direita'
        plan=parse_prompt(prompt)
        self.assertEqual((plan['style'],plan['action'],plan['speed'],plan['side']),('anime','caminhar','devagar','direita'))
        self.assertEqual(plan['attributes'],dict(hair='azul',shirt='roxo',eyes='verde',cut='longo',smile=True))
        self.assertNotIn(STOI['<UNK>'],encode(plan['image_prompt']))
        drawing,clip,meta=run(prompt,demo=True,seed=42)
        self.assertEqual(meta['sources'],dict(image='procedural',motion='procedural'))
        pal,_,_=parse_scene(drawing)
        self.assertEqual((pal[2],pal[3],pal[11]),(COLORS['azul'],COLORS['roxo'],COLORS['verde']))
        self.assertEqual((drawing,clip),run(prompt,demo=True,seed=42)[:2])
        validate(clip)
        fromstring(animate_svg(drawing,clip))
        for text in ['um personagem', 'caminhar e correr', 'acenar devagar rápido',
                     'anime chibi pulando','camisa preta caminhando']:
            with self.assertRaises(ValueError): parse_prompt(text)
        for text,action in [('dançando','dancar'),('correndo','correr'),('pulando','pular'),
                            ('acenando','acenar'),('inclinando a cabeça','inclinar')]:
            self.assertEqual(parse_prompt(text)['action'],action)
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
