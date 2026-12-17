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
python3 estilos.py --seed 42 --out data/previews
xdg-open data/previews/anime.svg
```

Essa imagem é **procedural**, não uma saída de treino. Para ver a diferença,
abra a [referência e os SVGs gerados no piloto](docs/RESULTADOS-PILOTO.md).

| Quero… | Onde começar |
| --- | --- |
| Instalar, treinar, retomar ou usar meu dataset | [Treino no Kubuntu](docs/TREINO.md) |
| Fazer um personagem acenar ou treinar o Motion | [Animação](docs/ANIMACAO.md) |
| Testar INT8 ou exportar ONNX | [Exportação e desempenho](docs/EXPORTACAO.md) |
| Entender os tokens, grupos e componentes | [Protocolo vetorial](docs/PROTOCOLO.md) |
| Acompanhar os próximos passos | [Plano](PLANO.md) e [histórico de versões](docs/HISTORICO.md) |

## Estrutura

- **Raiz:** comandos Python públicos, sem mudança de caminho. `vetor.py` e
  `preparar_dataset.py` preparam dados; `treinar.py`, `gerar.py` e
  `avaliar.py` são o fluxo Image; `animar.py` integra Image e Motion.
- **[`docs/`](docs/):** guias, resultados e histórico.
- **[`examples/`](examples/):** SVGs reproduzíveis, separados das saídas locais.
- **[`tests/`](tests/):** testes de renderização, dados, treino e exportação.
- **[`android/`](android/):** exemplo Kotlin de carregamento ONNX. Não é um APK
  nem uma integração móvel validada.
- `data/` e `checkpoints/` ficam na sua máquina e não entram no Git.

Para rodar os testes após [instalar o PyTorch](docs/TREINO.md#1-preparar-o-ambiente):

```bash
python teste.py
# Forma padrão, equivalente:
python -m unittest discover -s tests
```

Sem PyTorch, rode `python3 -m unittest tests.test_dataset tests.test_image_evaluation`
para verificar dados, renderização e avaliação estrutural.

Os testes de exportação que precisam de ONNX/ONNX Runtime são opcionais
quando esses pacotes não estão instalados. Veja o [guia de exportação](docs/EXPORTACAO.md).
