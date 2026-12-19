# VEC Engine v0.2 — catálogo global

O VEC2 é um protocolo experimental separado do VEC1 e do Image legado.
Compartilha geometrias exatas, estilos completos e grupos SVG entre muitos
desenhos. Tudo funciona em Python 3.10+ sem dependências externas no codec.
Nenhuma coordenada é quantizada; desenhos não vistos podem emitir paths
inline, não ficam limitados ao catálogo.

## Compactar seu ZIP

```bash
python -m svgia.vector.vec2 corpus svg.zip data/vec2
```

Aceita também diretórios de SVGs. O destino deve ser novo. O ZIP é lido sem
extrair caminhos fornecidos pelo arquivo. Limites de tamanho, quantidade de
arquivos, expansão e profundidade evitam entradas sem controle. A API
`build_catalog(svgs, min_files=2, max_entries=2048)` seleciona grupos,
identifica paths e estilos nas partes restantes e usa uma heurística de
economia textual e de tokens. `--min-files` aumenta o limiar de reutilização;
`--max-entries` limita cada categoria a no máximo 2048 entradas.

Saídas:

- `catalog.json`: catálogo compartilhado, versionado por SHA-256.
- `drawings/00000.vec`, etc.: referências + geometrias novas inline.
- `manifest.json`: nomes de origem, correspondência e métricas por desenho.
- `report.json`: resumo agregado, incluindo bytes do próprio catálogo.

```bash
python -m svgia.vector.vec2 decode data/vec2/catalog.json data/vec2/drawings/00000.vec /tmp/personagem.svg
python -m svgia.vector.vec2 encode data/vec2/catalog.json novo.svg /tmp/novo.vec
python -m svgia.vector.vec2 tokenize data/vec2/catalog.json /tmp/novo.vec /tmp/novo.ids.json
python -m svgia.vector.vec2 detokenize data/vec2/catalog.json /tmp/novo.ids.json /tmp/novo2.vec
```

## Resultado real na amostra de 39 SVGs do usuário

| Métrica | Sem catálogo global (VEC2 local) | VEC2 global |
| --- | ---: | ---: |
| Tokens dos desenhos | 92.118 | 47.739 |
| Tokens médios por desenho | 2.362 | 1.224 |
| Bytes dos desenhos | 220.694 | 117.996 |
| Catálogo (bytes únicos) | 0 | 31.331 |
| Total de dados (bytes) | 220.694 | 149.327 |
| Gzip por arquivo + catálogo | 77.644 | 53.442 |

Os SVGs originais contavam 436.063 bytes UTF-8 (114.667 bytes gzip por
arquivo). O pacote global tem 65,8% menos bytes brutos, incluindo catálogo;
comparado ao mesmo codec sem catálogo, há 48,2% menos tokens por desenho e
32,3% menos bytes totais. Gzip usa o mesmo nível nos dois lados; os números
não incluem metadados do ZIP/manifesto. O catálogo usa 209 paths, 116 estilos,
33 grupos; vocabulário total de 4.927 IDs. Comparação de tokens omite o SHA do
catálogo de ambos os lados porque ele é metadado do checkpoint, não alvo da
IA. O custo de armazenar o catálogo foi incluído nos bytes do pacote.
Não se trata de uma medição de velocidade de treinamento.

Os 39 SVGs foram validados por round-trip canônico e renderizados no Inkscape,
com zero pixels diferentes em todos, na resolução própria de cada desenho.
Para 26 arquivos com namespace original incorreto `http://w3.org`, o
comparativo foi feito com o namespace corrigido para
`http://www.w3.org/2000/svg`. Preservamos CSS de classe simples, texto e use
local. Não significa compatibilidade com qualquer SVG ou renderizador.

A amostra inteira foi usada **somente para medir compressão**. Não faça
avaliação de IA com um catálogo ajustado sobre o conjunto de validação.

## Preparar o dataset para SVGIA

O ZIP não contém prompts semânticos. Crie um JSONL de descrições reais, por
exemplo (nomes de arquivo conforme seu manifesto):

```json
{"source":"1.svg","prompt":"descrição fiel do personagem 1","group":"familia-a"}
{"source":"2.svg","prompt":"descrição fiel do personagem 2","group":"familia-b"}
```

```bash
python -m svgia.vector.vec2_dataset legendas.jsonl data/vec2_train \
  --svg-source svg.zip --context 4096 --val-fraction .1
```

Alternativamente JSONL com `{"prompt":"...", "svg":"<svg ...>...</svg>"}`
sem `--svg-source`. O exportador agrupa por `group` (família do personagem)
ou, se ausente, pelo SHA-256 canônico do desenho; desenhos idênticos não
podem pertencer a grupos diferentes. Catalogar apenas desenhos únicos do
treino evita vazamento explícito e inflar frequências por múltiplas legendas.
Atribua o mesmo `group` a variantes quase idênticas para uma validação mais
honesta, pois a detecção de famílias visuais não é automática.

A divisão acontece antes de construir o catálogo. O catálogo vê **somente
o treino**; a validação pode usar referências aprendidas ou geometria inline.
O contexto inclui prompt e desenho; exemplos maiores são rejeitados com
erro, sem cortar a imagem ou publicar um dataset parcial. Use um contexto
maior se necessário.

Saídas `catalog.json`, `vocab.json`, `train.jsonl`, `val.jsonl`,
`manifest.json`. O modelo aprende `BOS prompt DRAW VEC2 EOS`.
`causal_pair(row,catalog)` gera labels com -100 no prefixo; `generated_svg`
valida IDs e reconstrói SVG. Guarde **catálogo + SHA + vocabulário + SHA do
vocabulário** junto do checkpoint. Ao mudar o catálogo, os IDs podem apontar
para outras geometrias; não retome checkpoints sem migração explícita.

O treinador Image ainda conhece o protocolo legado. O próximo passo é
integrar a arquitetura Transformer ao novo dataset e à geração validada;
não houve treinamento real nesta versão.

## Wire format

Cada cena começa com `V2 "sha256-do-catalogo"` e termina em `END`. O
SHA está no arquivo, mas não nos IDs de treino: tokenizar valida o SHA;
detokenizar repõe o SHA do catálogo carregado. O conteúdo segue a gramática
de elementos/atributos compactos do VEC1 com extensões VEC2:

- `d p@0`: referenciar path global nº 0; `d p= 0`: path local nº 0;
  `d M ... ;`: path novo, preserva coordenadas e comandos SVG.
- `s@0`: estilo global nº 0; `s ; F ... W ... ;`: definição local;
  `s 0`: referência a estilo local.
- `c@0`: grupo global nº 0; `c= 0`: subárvore local anterior sem IDs.
  Grupos globais conservam os IDs e atributos originais. O documento
  final rejeita IDs duplicados. Grupos não fazem referência a outros
  grupos globais, evitando recursão de catálogo.
- `TX`, `US`, `CS` representam text, use e style. Classes, atributos
  de anatomia e CSS permitido são mantidos. As referências `p@N`,
  `s@N` e `c@N` são cada uma um token específico do catálogo, não texto
  byte por byte. A lista de códigos VEC2 estende a do VEC1 sem alterá-la.

Segurança: rejeita DTD, scripts, eventos, elementos estrangeiros, imagens
remotas, href externo e referência local inexistente/cíclica. CSS restrito
a seletores .classe com propriedades de apresentação suportadas; não
aceita @import, URLs CSS ou style inline. O codec não é sanitizador geral
nem auditoria formal. Use SVG isolado, por exemplo via elemento img, para
pré-visualizar conteúdo não confiável.

```bash
python -m unittest discover -s tests -p 'test_vec*.py' -v
```
