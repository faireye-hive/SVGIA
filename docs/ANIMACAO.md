# Animação e Motion

Execute da raiz do SVGIA. Primeiro teste a demonstração sem PyTorch:

```bash
python -m svgia.motion.animar "um personagem anime de cabelo azul longo, olhos verdes, camisa roxa, caminhando lentamente para a direita" --plan-only
python -m svgia.motion.animar "um personagem anime de cabelo azul longo, olhos verdes, camisa roxa, caminhando lentamente para a direita" --demo --out data/previews/animacao.svg
xdg-open data/previews/animacao.svg
```

`--plan-only` mostra a interpretação do texto. `--demo` usa personagem e
movimento procedurais, não pesos treinados. O SVG usa SMIL; alguns visualizadores
só exibem a versão estática. Para quadros individuais, adicione `--frames
data/previews/quadros --fps 24`. A opção `--loop` repete a animação.

## Treinar Motion na CPU

Crie a [venv do guia](TREINO.md#1-preparar-o-ambiente) antes desta etapa.
Motion e Image têm checkpoints separados. Um teste curto:

```bash
RUN=data/runs/motion-smoke
mkdir -p "$RUN"
python -m svgia.motion.motion --count 128 --out "$RUN/train.jsonl" --seed 42
python -m svgia.motion.motion --count 32 --out "$RUN/val.jsonl" --seed 43
python -m svgia.motion.motion_model train --data "$RUN/train.jsonl" --validation "$RUN/val.jsonl" --model "$RUN/motion.pt" --steps 20 --batch 8 --threads 2
python -m svgia.motion.motion_model infer "acenar devagar para a direita" --model "$RUN/motion.pt" --out "$RUN/aceno.json"
python -m svgia.motion.motion --clip "$RUN/aceno.json" --style anime --svg "$RUN/aceno.svg"
python -m svgia.evaluation.avaliar motion --model "$RUN/motion.pt" --data "$RUN/val.jsonl"
```

A validação usa novas amostras sintéticas do mesmo gerador. Isso não testa
ações inéditas, equilíbrio nem contato com o chão. Para retomar, use o mesmo
checkpoint de treino com `--resume` e passe o número total em `--steps`.

## Juntar Image e Motion

Com os dois checkpoints:

```bash
python -m svgia.motion.animar "um personagem chibi com cabelo rosa, camisa verde, acenando devagar para a esquerda" \
  --image-model data/runs/anime-v1/modelo.pt \
  --motion-model data/runs/motion-smoke/motion.pt \
  --out data/previews/animacao-ia.svg
```

O modo neural exige um desenho compatível com o rig. Não troca uma falha por
uma demo silenciosamente. `--fallback-demo` permite a substituição e declara
a origem no `.meta.json`. `--drawing resultado.txt` reaproveita um desenho
compatível em vez de gerar outra geometria. São suportados um personagem
frontal e uma ação conhecida por vez.
