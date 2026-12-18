# Estudos de cabeças anime em SVG

Três personagens originais desenhados como vetores, com fundo transparente.
Os arquivos são referências de arte e não são saídas do modelo Image.

| Estudo | Arquivo |
| --- | --- |
| Íris | [iris.svg](iris.svg) |
| Ren | [ren.svg](ren.svg) |
| Mika | [mika.svg](mika.svg) |

Abra o arquivo SVG no navegador para ver a arte ou no Inkscape para editar.
Cada desenho usa um quadro de 512 × 512 e grupos de SVG com IDs. A sequência
principal de pintura é `back-hair` → `face` → `eyes` → `front-hair`;
há outros grupos para elementos como pescoço, sombras e detalhes. Assim,
por exemplo, a franja pode cobrir a testa sem puxar junto o cabelo de trás.
Se o Inkscape não mostrar os grupos de início, abra **Objeto → Camadas e
Objetos**.

São exemplos vetoriais independentes, não peças intercambiáveis entre
personagens. Ainda não são dados JSONL da gramática SVGIA, não são importados
diretamente pelo treino e não têm rig do Motion. Servem para comparar a arte
antes de testar um modelo que escolha atributos e peças.
