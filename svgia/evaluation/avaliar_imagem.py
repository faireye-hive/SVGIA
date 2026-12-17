"""Visual diagnostics for generated samples, separate from teacher-forced loss."""
from collections import defaultdict
from pathlib import Path
from random import Random
import json
from xml.etree.ElementTree import ParseError, fromstring

from svgia.motion.rig import Rig
from svgia.vector.vetor import COLORS, encode, parse_scene, render


def _closest_color(rgb):
    # Compare to the curriculum's eight named colors, not raw palette indices.
    return min(COLORS, key=lambda name: sum((x - y) ** 2 for x, y in zip(COLORS[name], rgb)))


def styled_traits(scene):
    """Extract only measurements supported by the procedural v0.5 curriculum."""
    palette, shapes, paths = scene
    parts = defaultdict(list)
    for _, index, op, args in shapes:
        if op == 'COMP' and paths[index]:
            parts[paths[index][-1]].append(args)

    def pick(role, allowed):
        selected = [args for args in parts[role] if args[0] in allowed]
        return selected[0] if len(selected) == 1 else None

    result = {}
    eyes = [pick(role, (11, 12, 20)) for role in (3, 4)]
    if all(eyes) and eyes[0][0] == eyes[1][0]:
        result['eye_style'] = {11: 'anime', 12: 'chibi', 20: 'cartoon'}[eyes[0][0]]
        eye_colors = [_closest_color(palette[args[7]]) for args in eyes]
        if eye_colors[0] == eye_colors[1]:
            result['eye_color'] = eye_colors[0]
    hair = pick(2, (13, 14, 15))
    if hair:
        result['hair_shape'] = {13: 'curto', 14: 'longo', 15: 'espetado'}[hair[0]]
        result['hair_color'] = _closest_color(palette[hair[6]])
    shirt = pick(6, (9,))
    if shirt:
        result['shirt_color'] = _closest_color(palette[shirt[6]])
    mouth = pick(5, (2, 3))
    if mouth:
        result['mouth'] = {2: 'sorrindo', 3: 'sério'}[mouth[0]]
    arms = [pick(7, (4, 6)), pick(8, (5, 7))]
    if all(arms):
        pose = {(4, 5): 'abaixados', (6, 7): 'levantados'}.get(tuple(args[0] for args in arms))
        if pose is not None:
            result['arm_pose'] = pose
    return result


def _riggable(drawing):
    try:
        Rig(drawing)
    except ValueError:
        return False
    return True


def inspect_generated(reference, make_drawing):
    ref_scene = parse_scene(reference)
    reference_svg = render(reference)
    # Only score style traits if the reference carries the styled-eye marker.
    expected = styled_traits(ref_scene)
    if 'eye_style' not in expected:
        expected = {}
    row = dict(svg_valid=False, rig_expected=_riggable(reference), rig_valid=False, traits={},
               reference_tokens=len(reference.split()))
    drawing = svg = None
    try:
        drawing = make_drawing()
        scene = parse_scene(drawing)
        if not scene[1]:
            raise ValueError('desenho sem formas')
        svg = render(drawing)
        fromstring(svg)
    except (ValueError, ParseError) as exc:
        row['error'] = str(exc)
        svg = None
        row['traits'] = {name: False for name in expected}
    else:
        row['svg_valid'] = True
        row['generated_tokens'] = len(drawing.split())
        if row['rig_expected']:
            row['rig_valid'] = _riggable(drawing)
        generated = styled_traits(scene)
        row['traits'] = {name: generated.get(name) == expected_value for name, expected_value in expected.items()}
    return row, drawing, svg, reference_svg


def generated_score(path, predict, count, seed=42, samples_dir=None):
    """Predict from prompts only. Labels stay on the evaluation side."""
    # Score each encoded prompt once, even when several target variants share it.
    unique = {}
    with open(path, encoding='utf8') as data:
        for line_no, line in enumerate(data, 1):
            if not line.strip():
                continue
            example = json.loads(line)
            key = tuple(encode(example['prompt']))
            unique.setdefault(key, (line_no, example))
    if not 1 <= count <= len(unique):
        raise ValueError(f'--generate deve estar entre 1 e {len(unique)} prompts distintos')
    selected = sorted(Random(seed).sample(list(unique.values()), count), key=lambda item: item[0])
    folder = Path(samples_dir) if samples_dir is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=False)
    scores = []
    traits = defaultdict(lambda: {'matched': 0, 'tested': 0})
    for line_no, example in selected:
        row, drawing, svg, reference_svg = inspect_generated(
            example['drawing'], lambda: predict(example['prompt'])
        )
        row.update(line=line_no, prompt=example['prompt'])
        scores.append(row)
        for name, match in row['traits'].items():
            traits[name]['matched'] += int(match)
            traits[name]['tested'] += 1
        if folder is not None:
            stem = f'{line_no:06d}'
            (folder / (stem + '-reference.svg')).write_text(reference_svg, encoding='utf8')
            if svg is not None:
                (folder / (stem + '-generated.svg')).write_text(svg, encoding='utf8')
            if drawing is not None:
                (folder / (stem + '-generated.txt')).write_text(drawing, encoding='utf8')
    result = {
        'examples': len(scores),
        'available_distinct_prompts': len(unique),
        'seed': seed,
        'valid_svg': sum(row['svg_valid'] for row in scores),
        'rig_compatible': sum(row['rig_valid'] for row in scores),
        'rig_expected': sum(row['rig_expected'] for row in scores),
        'synthetic_trait_matches': dict(traits),
        'samples': scores,
    }
    if folder is not None:
        (folder / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    return result
