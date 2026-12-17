"""Local JSONL helpers. Build outputs off to the side before replacing them."""
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def separate_paths(*paths):
    resolved = tuple(Path(path).expanduser().resolve() for path in paths)
    for i, current in enumerate(resolved):
        if current.exists() and not current.is_file():
            raise ValueError(f'caminho não é um arquivo: {current}')
        for previous in resolved[:i]:
            aliases = current.exists() and previous.exists() and current.samefile(previous)
            if current == previous or aliases or current in previous.parents or previous in current.parents:
                raise ValueError('entrada e saídas devem usar caminhos diferentes')
    return resolved


@contextmanager
def staged_file(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix='.' + destination.name + '.', suffix='.tmp', delete=False) as temp:
        path = Path(temp.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def write_jsonl_row(file, row):
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
