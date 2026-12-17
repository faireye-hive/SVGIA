# Exemplos SVG

| Arquivo | Origem |
| --- | --- |
| [exemplo.svg](exemplo.svg) | Amostra estática do protocolo, sem IA. |
| [animacao.svg](animacao.svg) | Demonstração manual de animação em SVG. Abra no navegador para ver o movimento. |
| [piloto/referencia.svg](piloto/referencia.svg) | Referência do gerador procedural. |
| [piloto/passo-200.svg](piloto/passo-200.svg), [piloto/passo-600.svg](piloto/passo-600.svg) | Saídas do modelo Image para o mesmo prompt, em dois checkpoints. |

Nenhum checkpoint fica nesta pasta. Os comandos para reproduzir as saídas
estão no [guia de treino](../docs/TREINO.md) e no [relatório do piloto](../docs/RESULTADOS-PILOTO.md).
`python animacao_demo.py` continua gerando `animacao.svg` na raiz; essa saída é ignorada pelo Git.
