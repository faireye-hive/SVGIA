# SVGIA

Texto em português → comandos de desenho → **SVG editável**. O SVGIA é um
protótipo de geração vetorial: o modelo Image aprende a desenhar com formas e
camadas, e o modelo Motion aprende movimentos simples separadamente. O
renderizador também funciona sem IA, só com Python.

O currículo atual é sintético: formas, cenas simples e personagens frontais
cartoon, chibi ou anime estilizado. **Não é um gerador geral de anime** e o
repositório não inclui pesos treinados.

## Começar

Com Python 3.10 ou superior, na raiz do repositório:

```bash
python3 -m svgia.vector.estilos --seed 42 --out data/previews
xdg-open data/previews/anime.svg
```

Essa imagem é **procedural**, não uma saída de treino. Para ver a diferença,
abra a [referência e os SVGs gerados no piloto](docs/RESULTADOS-PILOTO.md).

| Quero… | Onde começar |
| --- | --- |
| Instalar, treinar, retomar ou usar meu dataset | [Treino no Kubuntu](docs/TREINO.md) |
| Fazer um personagem acenar ou treinar o Motion | [Animação](docs/ANIMACAO.md) |
| Testar INT8 ou exportar ONNX | [Exportação e desempenho](docs/EXPORTACAO.md) |
| Compactar SVG detalhado e preparar tokens para IA (experimental) | [VEC 1](docs/VEC.md) / [VEC 2: catálogo global](docs/VEC2.md) |
| Converter PNGs preto e branco em SVG | [Importador PNG → SVG](docs/PNG-TO-SVG.md) |
| Entender os tokens, grupos e componentes | [Protocolo vetorial](docs/PROTOCOLO.md) |
| Acompanhar os próximos passos | [Plano](PLANO.md), [planejamento VEC 3](docs/VEC3-PLANO.md) e [histórico de versões](docs/HISTORICO.md) |

## Estrutura

- **[`svgia/`](svgia/):** código Python, organizado por função:
  - [`vector/`](svgia/vector/): gramática, estilos e renderização SVG.
    - [`engines/vec1/`](svgia/vector/engines/vec1/): codec VEC1 e dataset.
    - [`engines/vec2/`](svgia/vector/engines/vec2/): codec VEC2 e catálogo global.
    - [`engines/png_to_svg/`](svgia/vector/engines/png_to_svg/): conversor, ajustes de linhas e interface local.
    - [`engines/vec3/`](svgia/vector/engines/vec3/): planejamento, ainda sem implementação.
  - [`data/`](svgia/data/): validação e divisão de JSONL.
  - [`image/`](svgia/image/): treino, geração, INT8, benchmark e ONNX.
  - [`motion/`](svgia/motion/): rig, animação e modelo de movimento.
  - [`evaluation/`](svgia/evaluation/): avaliação e comparação.
  - [`examples/`](svgia/examples/): demos executáveis em Python.
- **[`docs/`](docs/):** guias, resultados e histórico.
- **[`examples/`](examples/):** SVGs reproduzíveis, separados das saídas locais.
- **[`tests/`](tests/):** testes de renderização, dados, treino e exportação.
- **[`android/`](android/):** exemplo Kotlin de carregamento ONNX. Não é um APK
  nem uma integração móvel validada.
- `data/` e `checkpoints/` ficam na sua máquina e não entram no Git.

A raiz não tem scripts Python. Execute os módulos a partir dela, sem precisar
instalar o próprio SVGIA. Se você usava os scripts antigos, troque o comando
e mantenha os mesmos argumentos:

| Tarefa | Comando |
| --- | --- |
| Criar dados sintéticos | `python -m svgia.vector.vetor` |
| Treinar Image | `python -m svgia.image.treinar` |
| Gerar SVG | `python -m svgia.image.gerar` |
| Animar | `python -m svgia.motion.animar` |
| Converter PNG com interface de prévia | `python -m svgia.vector.png_to_svg gui` |
| Compactar SVG como VEC1 | `python -m svgia.vector.vec` |
| Compactar SVG como VEC2 | `python -m svgia.vector.vec2` |

Dados e checkpoints existentes não precisam de conversão.

Para rodar os testes após [instalar o PyTorch](docs/TREINO.md#1-preparar-o-ambiente):

```bash
python -m unittest discover -s tests
```

Sem PyTorch, rode `python3 -m unittest tests.test_cli_layout tests.test_dataset tests.test_image_evaluation`
para verificar dados, renderização e avaliação estrutural.

Os testes de exportação que precisam de ONNX/ONNX Runtime são opcionais
quando esses pacotes não estão instalados. Veja o [guia de exportação](docs/EXPORTACAO.md).
