# VEC Engine v0.1 — protocolo experimental VEC1

A biblioteca independente de dependências externas foi implementada em Python
porque o SVGIA já gera, valida e treina em Python. O VEC1 complementa o protocolo
legado de formas; **não substitui o vocabulário dos checkpoints existentes**.

## Teste com o retrato

```bash
python -m svgia.vector.vec encode tests/fixtures/vec_character.svg /tmp/personagem.vec
python -m svgia.vector.vec decode /tmp/personagem.vec /tmp/personagem.svg
python -m svgia.vector.vec report tests/fixtures/vec_character.svg
python -m svgia.vector.vec tokenize /tmp/personagem.vec /tmp/personagem.ids.json
python -m svgia.vector.vec detokenize /tmp/personagem.ids.json /tmp/personagem2.vec
python -m unittest discover -s tests -p test_vec.py
```

Resultado medido na cópia do desenho fornecido (pequenas diferenças de
formatação XML do texto colado não afetam o desenho):

| Representação | Bytes UTF-8 | Bytes gzip |
| --- | ---: | ---: |
| SVG original | 13.573 | 3.664 |
| SVG canônico (não é SVGO) | 12.698 | 3.431 |
| VEC1 | 8.257 | 3.152 |

Redução de 39,2% de bytes brutos e 14,0% de bytes gzip versus a fixture
original. O comparativo no Inkscape, a 400 × 500, produziu PNGs literalmente
idênticos (0 pixels diferentes). O tokenizer VEC produz **3.083 IDs**, com
vocabulário fixo de **4.554 tokens**; a contagem lexical do SVG canônico é 4.558
fragmentos, mas não é uma comparação equivalente com BPE nem com o modelo
Image anterior. Meça o tokenizer real do modelo concorrente antes de concluir
que o treino ficou 32% menor. Um exemplo não prova compressão universal.

Para repetir a verificação visual (Inkscape instalado):
```bash
inkscape tests/fixtures/vec_character.svg --export-filename=/tmp/original.png
inkscape /tmp/personagem.svg --export-filename=/tmp/restaurado.png
cmp /tmp/original.png /tmp/restaurado.png
```

## Sintaxe VEC1

Arquivo textual UTF-8, tokens separados por espaço, literais de string JSON.
A árvore conserva a ordem de pintura, atributos suportados, títulos, IDs e
grupos do SVG. Sem quantização, rasterização nem aproximação geométrica.
Exemplo compacto:
```text
V1 K 0 S 0 V v "0 0 100 100" > P d M 10 20 Q 20 30 30 40 Z ; F "#414b85" / !
END
```

- `V1`: versão; `K n`: paleta de n strings; `S n`: n estilos, cada um
  terminado por `;`. Atributos de cor podem usar `@ índice`. Estilo `s índice`.
- Tags e atributos são códigos fixos (mapas `TAGS` e `ATTRS` em `vec.py`).
  Exemplos: V = SVG, G = g, P = path, C = circle, E = ellipse, R = rect;
  F = fill, S = stroke, W = stroke-width. O contexto distingue códigos.
- Uma tag é seguida de atributos e `/` (sem filhos) ou `>` (com filhos),
  e `!` fecha um nó com filhos. `:` precede o texto de title/desc.
- `d` contém tokens SVG do caminho terminados por `;`, ou `= índice`
  (caminho já registrado), ou `~ índice somaX` (reflexão exata de x,
  x novo = somaX - x antigo). A reflexão só é aplicada quando todas as
  coordenadas resultantes coincidem exatamente, em caminhos absolutos
  sem arcos. As assimetrias são preservadas.
- `U índice`: repete subárvore já decodificada e sem IDs. Índices de nós
  explícitos são em pós-ordem; o próprio U não cria entrada no dicionário.
  Caminhos explícitos e via referência recebem índice em ordem de leitura.
- `END` encerra a cena. Referências são apenas retrospectivas.

## Dataset de treinamento

Entrada JSONL: um objeto por linha, com `prompt` em português e `svg`
contendo o XML integral. Exemplo reproduzível (não é um dataset útil sozinho):

```bash
mkdir -p data
python - <<'PY'
import json
from pathlib import Path
svg = Path("tests/fixtures/vec_character.svg").read_text()
Path("data/vec_input.jsonl").write_text(json.dumps({"prompt":"retrato anime frontal de cabelo azul", "svg":svg},ensure_ascii=False)+"\n")
PY
python -m svgia.vector.vec_dataset data/vec_input.jsonl data/vec_v1 \
  --context 4096 --val-fraction 0
```

Para um dataset real use `--val-fraction .1` (a divisão é determinística
por SHA-256 do SVG canônico, impedindo que cópias exatas fiquem nos dois
splits; não detecta personagens quase idênticos). `--skip-invalid` é opcional:
grava motivos em `rejected.jsonl`; por padrão falha e não cria um dataset
parcial. Não trunca uma imagem que excede o contexto. Use novo diretório a
cada execução.

Saídas: train.jsonl, val.jsonl, rejected.jsonl, vocab.json e manifest.json.
Cada exemplo inclui `format`, `vocab_sha256`, `prompt`, `drawing`,
`input_ids`, `prefix_length` e `drawing_sha256`.
A sequência é `BOS + prompt + DRAW + VEC1 + EOS`; `causal_pair(row)` devolve
entrada deslocada e labels com -100 no prefixo para não aprender a repetir o
prompt. `generated_svg(ids)` valida IDs gerados e retorna SVG.
Strings desconhecidas usam UTF-8; inteiros comuns, comandos, decimais e
pedaços frequentes são IDs estáveis. Não há UNK para desenhos.

**Importante:** o treinador Image atual só conhece o protocolo legado; essa
é a etapa de preparação de dados. Treinar VEC requer um modelo com o novo
vocabulário e contexto adequado, e uma geração que valide a gramática.
O SHA do vocabulário precisa acompanhar cada checkpoint. Não tente retomar
um checkpoint antigo com os IDs VEC1. A próxima versão deverá implementar
o treino e a geração dedicados; ainda não treinamos um modelo aqui.

## Limites e segurança

- Subconjunto SVG estático: paths, grupos, círculos, elipses, retângulos,
  linhas, polylines, polygons, gradientes, padrões, clipPath, title/desc.
- Sem scripts, CSS, eventos, imagens externas, fontes/text SVG, href/use,
  foreignObject, filtros, animações, DTD ou referências externas.
  Referências locais são verificadas; expansão, profundidade e tamanho
  têm limites. Não é um sanitizador de SVG geral nem auditoria de segurança.
- O XML não é preservado byte por byte (indentação, comentários, ordem
  de atributos, formato numérico de paths). Geometria e desenho são
  preservados no subconjunto aceito de SVG válido; outras construções
  precisam de suporte explícito antes de importar.
- A biblioteca é autocontida por desenho: a reconstrução não precisa de
  rede ou biblioteca externa de componentes. Uma futura biblioteca de
  componentes compartilhada pode reduzir ainda mais as sequências, mas
  requer versionamento e distribuição do catálogo.
- Runtime JavaScript e uma interface gráfica comparativa são próximos
  passos; a versão inicial tem API Python, CLI, exportador e testes.
