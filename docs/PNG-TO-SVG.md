# PNG → SVG: importação de desenhos em preto e branco

Converte PNG estático em geometria editável. O SVG contém `path` reais
com curvas Bézier ou segmentos de reta, não um PNG embutido. A saída é
validada pelo VEC2 e pode entrar no catálogo compartilhado.

## Instalação no Kubuntu

Dentro do ambiente Python usado no projeto (Python 3.10+):

```bash
python -m pip install Pillow numpy scipy
sudo apt install libpotrace0
```

Instalar o Inkscape é opcional para calcular métricas e conferir a saída:

```bash
sudo apt install inkscape
```

O motor suave usa a biblioteca nativa Potrace por meio de seu ABI público,
testado com libpotrace 1.16; a biblioteca não é distribuída pelo projeto.
Referência técnica: https://sources.debian.org/src/potrace/1.16-2/src/potracelib.h/

O modo exato não depende da libpotrace. SciPy é necessário somente para o ajuste
de espessura; Pillow e NumPy bastam para a conversão sem esse ajuste. O VEC1 e VEC2
continuam sem dependências externas; este importador é opcional.

## Interface local com prévia

Instale também a interface Tk e o Inkscape no Kubuntu:

```bash
sudo apt install python3-tk inkscape libpotrace0
python -m svgia.vector.png_to_svg gui
```

Abra o PNG, escolha a espessura, a suavização, o limiar e o modo
compacto; clique em **Atualizar prévia** e depois **Salvar SVG**.
O SVG salvo é exatamente o da última prévia válida. Alterar parâmetros
desativa o botão de salvar até atualizar novamente. Nenhum PNG é sobrescrito.
A interface é opcional; a linha de comando não depende de Tk.

## Ajustar grossura e suavizar linhas

```bash
# Mais fina, com suavização leve
python -m svgia.vector.png_to_svg convert desenho.png fino.svg \
  --engine potrace --thickness -0.5 --rounding 0.2 --background white

# Mais grossa, com cantos e irregularidades suavizados
python -m svgia.vector.png_to_svg convert desenho.png grosso.svg \
  --engine potrace --thickness 0.5 --rounding 0.45 --background white

# Lote ajustado para treino (coordenadas inteiras)
python -m svgia.vector.png_to_svg batch imagens_png data/svg_suave \
  --engine potrace --thickness 0.5 --rounding 0.45 \
  --precision 0 --tolerance 0.5 --despeckle 1 --compound --background white
```

- `--thickness` é a variação aproximada da largura total da tinta, não
  uma largura absoluta de stroke (o traço é uma região preenchida).
  Negativo afina, positivo engrossa, zero não aplica ajuste de largura.
- `--rounding` suaviza pequenas oscilações dos contornos antes de gerar
  as curvas Bézier. Experimente 0.25 a 0.6 em imagens pequenas.
- Ambos usam pixels da imagem **após** `--max-side`. Internamente a
  luminância é reamostrada até 4x, limitada a 16 megapixels. O ajuste de
  largura usa distância euclidiana em grade, com arredondamento de raio;
  alterações muito pequenas podem não modificar um pixel dessa grade.
  O tamanho de exibição original é preservado.
- Com ambos em zero, os algoritmos antigos são mantidos. Quando algum
  controle está ativo, reamostragem e limiar podem alterar detalhes mesmo
  sem ajuste explícito de largura. Em imagens grandes a amostragem
  automática pode ser 1x e os ajustes mais grosseiros.
- Valores agressivos podem apagar detalhes finos ou unir traços próximos.
  A suavização não reconhece anatomia nem corrige erros semânticos.
  Em modo exato continua havendo segmentos de reta; use Potrace para curvas.
- `--evaluate` mede fidelidade à máscara ajustada e acrescenta métricas
  `source_*` contra a máscara original. A área da tinta em pixels da imagem
  base aparece em `adjusted_ink_area_px2`. A grade ampliada pode aumentar
  tokens: compare o relatório antes de escolher parâmetros do dataset.

## Converter um arquivo

```bash
python -m svgia.vector.png_to_svg convert desenho.png desenho.svg \
  --engine potrace --background white
```

Se quiser otimizar especificamente os tokens para aprendizado da geometria:

```bash
python -m svgia.vector.png_to_svg convert desenho.png desenho-treino.svg \
  --engine potrace --precision 0 --grid-scale 2 --background white --evaluate
```

A grade 2x representa meios pixels com coordenadas inteiras, sem mudar o
tamanho de exibição. Isso aproveita a faixa de inteiros do tokenizer VEC2.
Ela reduz quantização versus arredondar todas as coordenadas para pixels
inteiros; não é perda zero nem serve igualmente para todos os desenhos.

Para linha pixelada exata (sobre a máscara binária processada):

```bash
python -m svgia.vector.png_to_svg convert desenho.png desenho-exato.svg \
  --engine exact --background white --evaluate
```

## Converter uma pasta inteira, inclusive subpastas

```bash
python -m svgia.vector.png_to_svg batch imagens_png data/svg_importado \
  --engine potrace --precision 0 --grid-scale 2 --background white
```

A pasta de saída deve ser nova; a ferramenta não sobrescreve arquivos.
Nomes e subpastas são preservados. Se um arquivo falhar, o lote não é
publicado parcialmente. O arquivo `trace-report.json` inclui dados por
desenho: dimensões, limiar, motor, quantidade de paths, bytes, quantidade
de pixels de tinta e tokens do VEC2 local. `--evaluate` adiciona métricas
após rasterização real pelo Inkscape. Pode ser lento em grandes lotes.

## Usar o VEC2 depois

```bash
python -m svgia.vector.vec2 corpus data/svg_importado data/vec2_importado
```

Esse comando ajusta catálogo sobre a pasta inteira **apenas para compressão**.
Para treino e validação sem vazamento, use `vec2_dataset` com os prompts
e famílias devidamente anotados. A conversão não gera legendas ou anatomia
automática; revise as partes do desenho antes de criar templates VEC3.

## Opções úteis

| Opção | Função |
| --- | --- |
| `--engine auto\|potrace\|exact` | Auto usa Potrace quando disponível; senão, exato. Para exigir curvas, use potrace. |
| `--threshold auto\|0..255` | Otsu automático ou limiar fixo; pixels abaixo ou iguais ao limiar são tinta. |
| `--invert` | Desenho claro em fundo escuro; transparência é composta sobre fundo escuro antes da inversão. |
| `--despeckle N` | Potrace remove pequenas regiões de até N pixels; 0 conserva detalhes. |
| `--thickness -8..8` | Variação aproximada de largura total em pixels; negativo afina. |
| `--rounding 0..4` | Regularização de pequenas irregularidades do contorno, em pixels. |
| `--smooth 0..1.334` | Limiar de suavização de cantos Potrace. |
| `--tolerance 0..10` | Tolerância de otimização de curvas Potrace; valores maiores podem perder detalhes. |
| `--precision 0..6` | Casas decimais nas coordenadas. |
| `--grid-scale 1\|2\|4\|8` | Grade interna ampliada; mantém o tamanho original de exibição. |
| `--max-side N` | Redimensiona a máscara de entrada para no máximo N pixels de lado; 0 mantém resolução. |
| `--background transparent\|white` | Fundo transparente ou retângulo branco. |
| `--compound` | Potrace coloca todos os contornos em um path; caso contrário cada componente de tinta inclui seus buracos. |
| `--evaluate` | Calcula IoU, precisão, recall da tinta e pixels diferentes após render Inkscape. |

## Benchmark sintético inicial

Desenho original de rosto com linhas pretas, 480 × 580, criado para o teste.
Reproduza o benchmark com:

```bash
python -m svgia.examples.png_trace_demo data/trace_demo --evaluate
```

O comparativo usa a mesma máscara binária de referência e a rasterização
binarizada do SVG. Os bytes são do XML produzido antes da quebra de linha
final; os tokens são do VEC2 local sem catálogo.

| Motor/configuração | SVG (bytes) | Tokens VEC2 | IoU de tinta | Pixels diferentes |
| --- | ---: | ---: | ---: | ---: |
| Potrace, precisão 2, grade 1 | 8.938 | 9.161 | 95,10% | 966 |
| Potrace, precisão 0, grade 2 | 5.910 | 1.715 | 94,88% | 1.008 |
| Exato, grade 1 | 46.568 | 14.438 | 100% | 0 |

No exemplo, grade 2 inteira usa cerca de 81,3% menos tokens que a curva
com duas casas decimais, com diferença de aproximadamente 0,22 ponto
percentual de IoU. Não generalizar o resultado sem medir nos próprios
arquivos. PNG original tinha 5.594 bytes: nem todo SVG é menor que PNG.
A vantagem aqui é a geometria editável e utilizável pelo modelo.

## Limites

- Testes incluem anéis, buracos, contatos diagonais, transparência, inversão,
  ajuste de espessura, suavização, integridade VEC2 e lote atômico.
  O mecanismo de prévia também é testado sem abrir a janela gráfica.
- Foto, sombreamento e cinza são binarizados; a cor e detalhes de cinza
  não são reconstruídos. O Potrace suaviza curvas de regiões preenchidas.
- Modo exato conserva a máscara binária na resolução processada, não
  pixels semitransparentes originais ou a resolução antes de max-side.
- Uma linha vira os contornos externos/internos da tinta, não uma
  reconstrução automática do eixo do traço com stroke. Partes conectadas
  podem compartilhar um único componente; não separa olhos/cabelos/etc.
- Limites: 16 megapixels de entrada, complexidade dos contornos e limites
  do VEC2. Arquivos muito densos falham explicitamente; reduza max-side
  ou revise limiar/ruídos. Não trunca geometria.
- O importador não altera os arquivos PNG de origem.
- Não houve treinamento de IA; ainda é necessário conectar o novo
  dataset ao treinador VEC2.

```bash
python -m unittest discover -s tests -p 'test_png_to_svg.py' -v
python -m unittest discover -s tests -p 'test_vec*.py' -v
```
