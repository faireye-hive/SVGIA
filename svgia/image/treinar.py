"""Treine o modelo Image com checkpoints e ordem de batches reproduzível."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import Dataset

from .modelo import Model
from svgia.data.dataset_io import separate_paths
from svgia.data.preparar_dataset import reject_json_constant
from svgia.vector.vetor import STOI, VOCAB, validate_image_row


BATCH_STREAM_VERSION = 1


class Data(Dataset):
    def __init__(self, path, context):
        self.rows = []
        digest = hashlib.sha256()
        with open(path, 'rb') as source:
            for line_number, line in enumerate(source, 1):
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    row = json.loads(line.decode('utf-8'), parse_constant=reject_json_constant)
                    words, drawing, _ = validate_image_row(row, context, allow_unk=True)
                    prefix = [STOI['<BOS>'], *(STOI.get(word, STOI['<UNK>']) for word in words), STOI['<DRAW>']]
                    seq = prefix + [STOI[token] for token in drawing]
                except (ValueError, KeyError) as exc:
                    raise ValueError(f'{path}:{line_number}: {exc}') from exc
                self.rows.append((seq, len(prefix)))
        if not self.rows:
            raise ValueError(f'{path}: dataset vazio')
        self.sha256 = digest.hexdigest()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(rows):
    n = max(len(seq) for seq, _ in rows) - 1
    xs, ys = [], []
    for seq, prefix_length in rows:
        pad = n - len(seq) + 1
        xs.append(seq[:-1] + [STOI['<PAD>']] * pad)
        ys.append([-100] * (prefix_length - 1) + seq[prefix_length:] + [-100] * pad)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def image_batches(dataset, batch_size, seed, completed_steps=0):
    """Seek directly to a step in a deterministic sequence of shuffled epochs."""
    batches_per_epoch = (len(dataset) + batch_size - 1) // batch_size
    epoch, batch = divmod(completed_steps, batches_per_epoch)
    while True:
        rng = torch.Generator().manual_seed((seed + epoch) % (1 << 63))
        order = torch.randperm(len(dataset), generator=rng).tolist()
        for offset in range(batch * batch_size, len(order), batch_size):
            yield collate([dataset[i] for i in order[offset:offset + batch_size]])
        epoch += 1
        batch = 0


def _save_checkpoint(path, model, optimizer, step, training):
    state = dict(config=model.config, vocab=VOCAB, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), step=step, training=training)
    tmp = None
    try:
        with NamedTemporaryFile(mode='wb', dir=path.parent, prefix=f'.{path.name}.',
                                suffix='.tmp', delete=False) as output:
            tmp = Path(output.name)
            torch.save(state, output)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    _, path = separate_paths(a.data, a.out)
    if not a.resume and path.exists():
        raise ValueError('o checkpoint já existe; use --resume ou outro --out')
    ck = torch.load(path, map_location='cpu', weights_only=True) if a.resume else None
    if ck is not None:
        if ck.get('vocab') != VOCAB or 'optimizer' not in ck or ck.get('quantization'):
            raise ValueError('checkpoint Image não treinável; use o checkpoint float salvo por treinar.py')
        start = ck['step']
        config = ck['config']
    else:
        start = 0
        config = dict(dim=a.dim, layers=a.layers, heads=a.heads, context=a.context)

    ds = Data(a.data, config['context'])
    training = dict(batch_stream_version=BATCH_STREAM_VERSION, batch_size=a.batch,
                    seed=a.seed, dataset_sha256=ds.sha256)
    if ck is not None:
        previous = ck.get('training')
        if previous is None:
            print('Aviso: checkpoint antigo; não é possível verificar a ordem dos batches anteriores.',
                  file=sys.stderr)
        else:
            for key, option in [('batch_stream_version', 'algoritmo de batches'), ('batch_size', '--batch'),
                                ('seed', '--seed'), ('dataset_sha256', '--data (SHA-256)')]:
                if previous.get(key) != training[key]:
                    raise ValueError(f'checkpoint incompatível com {option}; retome com os mesmos dados e opções')
        if a.steps <= start:
            print(f'Checkpoint já está no passo {start}; aumente --steps para continuar.', flush=True)
            return

    model = Model(**config).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    if ck is not None:
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        if opt.param_groups[0]['lr'] != a.lr:
            print(f'Aviso: usando lr={opt.param_groups[0]["lr"]:g} do otimizador salvo.', file=sys.stderr)
        del ck

    path.parent.mkdir(parents=True, exist_ok=True)
    batches = image_batches(ds, a.batch, a.seed, start)
    print(f'{sum(v.numel() for v in model.parameters()):,} parâmetros; {len(ds)} exemplos; '
          f'início={start}; seed={a.seed}; batch={a.batch}', flush=True)
    for step in range(start + 1, a.steps + 1):
        x, y = next(batches)
        x, y = x.to(a.device), y.to(a.device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == start + 1 or step % 10 == 0 or step == a.steps:
            print(f'step {step} loss {loss.item():.4f}', flush=True)
        if step % a.save_every == 0 or step == a.steps:
            _save_checkpoint(path, model, opt, step, training)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/train.jsonl')
    p.add_argument('--steps', type=int, default=1000, help='passo absoluto em que o treino termina')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--dim', type=int, default=384)
    p.add_argument('--layers', type=int, default=5)
    p.add_argument('--heads', type=int, default=6)
    p.add_argument('--context', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.0003)
    p.add_argument('--out', default='checkpoints/modelo.pt')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    if min(a.steps, a.batch, a.save_every, a.threads) < 1 or a.threads > 64:
        p.error('steps, batch e save-every devem ser positivos; threads deve estar entre 1 e 64')
    if not 0 <= a.seed < (1 << 63):
        p.error('seed deve estar entre 0 e 2^63 - 1')
    if not a.resume and (min(a.dim, a.layers, a.heads, a.context) < 1 or a.dim % a.heads):
        p.error('dim, layers, heads e context devem ser positivos; dim deve ser divisível por heads')
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error('lr deve ser finito e positivo')
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA não está disponível; para CPU, use --device cpu')
    try:
        train(a)
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
