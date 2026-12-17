"""Validate curated SVGIA JSONL and split related designs without leakage."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .dataset_io import separate_paths, staged_file, write_jsonl_row
from svgia.vector.vetor import STOI, validate_image_row


def reject_json_constant(value):
    raise ValueError(f'valor JSON inválido: {value}')


def load_curated(path, context, *, allow_unk=False):
    rows, parents = [], []
    first_record = {}
    unknown_tokens = 0

    def find(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    with path.open(encoding='utf8') as file:
        for line_number, line in enumerate(file, 1):
            try:
                row = json.loads(line, parse_constant=reject_json_constant)
                prompt, drawing, unknown = validate_image_row(row, context, allow_unk=allow_unk)
                group = row.get('group')
                if 'group' in row and (not isinstance(group, str) or not group.strip()):
                    raise ValueError('group deve ser texto não vazio')
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: {exc}') from exc

            index = len(rows)
            parents.append(index)
            rows.append(row)
            unknown_tokens += unknown
            # A row connects design groups, textual duplicates, and drawings
            # transitively. Hash the normalized drawing so repeated scenes do
            # not store an extra copy of every token in the grouping index.
            prompt_ids = tuple(STOI.get(word, STOI['<UNK>']) for word in prompt)
            labels = [('prompt', prompt_ids), ('drawing', hashlib.sha256(' '.join(drawing).encode('ascii')).digest())]
            if group is not None:
                labels.append(('group', group.strip()))
            for label in labels:
                previous = first_record.setdefault(label, index)
                if previous != index:
                    parents[find(index)] = find(previous)
    if not rows:
        raise ValueError(f'{path}: dataset vazio')

    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    return rows, list(groups.values()), unknown_tokens


def validation_indices(groups, row_count, fraction, seed):
    if len(groups) < 2:
        raise ValueError('não é possível separar: todo o dataset pertence ao mesmo grupo')
    target = max(1, min(row_count - 1, round(row_count * fraction)))
    choices = list(groups)
    random.Random(seed).shuffle(choices)
    choices.sort(key=len, reverse=True)

    validation = set()
    for group in choices:
        size = len(validation) + len(group)
        if size < row_count and abs(target - size) < abs(target - len(validation)):
            validation.update(group)
    if not validation:
        validation.update(min(choices, key=lambda group: abs(target - len(group))))
    return validation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--train', required=True, type=Path)
    p.add_argument('--validation', required=True, type=Path)
    p.add_argument('--validation-fraction', type=float, default=0.15)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--context', type=int, default=256)
    p.add_argument('--allow-unk', action='store_true', help='aceita palavras fora do vocabulário e informa quantas')
    a = p.parse_args()
    if not 0 < a.validation_fraction < 1 or a.context < 1:
        p.error('--validation-fraction precisa estar entre 0 e 1 e --context deve ser positivo')
    try:
        source, train, validation = separate_paths(a.input, a.train, a.validation)
        rows, groups, unknown_tokens = load_curated(source, a.context, allow_unk=a.allow_unk)
        selected = validation_indices(groups, len(rows), a.validation_fraction, a.seed)
        with staged_file(train) as train_stage, staged_file(validation) as validation_stage:
            with train_stage.open('w', encoding='utf8', newline='\n') as train_file, validation_stage.open('w', encoding='utf8', newline='\n') as validation_file:
                for index, row in enumerate(rows):
                    write_jsonl_row(validation_file if index in selected else train_file, row)
            validation_stage.replace(validation)
            train_stage.replace(train)
    except (OSError, RuntimeError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps({
        'rows': len(rows), 'groups': len(groups), 'train_rows': len(rows) - len(selected),
        'validation_rows': len(selected), 'validation_fraction': len(selected) / len(rows),
        'unknown_prompt_tokens': unknown_tokens,
        'train': str(train), 'validation': str(validation)
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
