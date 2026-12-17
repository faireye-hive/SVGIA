# Piloto CPU do SVGIA: o que aprendeu e o que não aprendeu

Fluxo [do guia](TREINO.md), com Python 3.12, PyTorch 2.6.0+cpu e 4 threads
no treino. Modelo Image de **1.447.872 parâmetros**: largura 192, 3 camadas,
4 cabeças, contexto 256 e lote 4. Depois de gerar 5.300 cenas do currículo
`--style anime`, o preparador separou **4.770 treino / 530 validação**, com
117 prompts distintos na validação. Não houve texto ou sequência de desenho
idêntica compartilhada entre treino e validação. São combinações retidas
do **mesmo gerador frontal**, não personagens ou estilos externos.

O passo 600 veio do checkpoint 200 com `--resume`. O avaliador usou os
**mesmos 12 prompts distintos** nos dois checkpoints, seleção seed 42,
sem escolher amostras pela aparência. A entropia cruzada usa os 530 exemplos;
as outras linhas usam **SVGs gerados do zero a partir do prompt**, sem dar
os tokens de referência ao modelo.

| Medida | Passo 200 | Passo 600 |
| --- | ---: | ---: |
| Entropia cruzada por token, 103.880 tokens-alvo | 0,2056 | 0,0273 |
| SVG renderizável com pelo menos uma forma | 12/12 | 12/12 |
| Compatível com o rig, nos exemplos elegíveis | 12/12 | 12/12 |
| Cor dos olhos, classe mais próxima na paleta | 4/12 | 12/12 |
| Cor da camisa, classe mais próxima na paleta | 10/12 | 12/12 |
| Cor e formato do cabelo, avaliados separadamente | 12/12 cada | 12/12 cada |
| Expressão e pose dos braços, avaliadas separadamente | 12/12 cada | 12/12 cada |

O identificador dos olhos bateu nas 12 amostras dos dois checkpoints. Isso
não testa reconhecimento de estilos: todo o piloto é anime procedural.
As cores são classes aproximadas entre oito opções, não igualdade de RGB.
O treino gastou cerca de 21 s nos primeiros 200 passos e 40 s nos 400
seguintes nesta máquina de nuvem. **Não é uma previsão para o Ryzen 5 4600G.**

## Exemplo para abrir no navegador ou no Inkscape

Prompt: “um personagem estilo anime com cabelo azul longo e olhos marrons
camisa laranja braços levantados sorrindo”.

| Referência procedural | Image, passo 200 | Image, passo 600 |
| --- | --- | --- |
| [Abrir SVG](../examples/piloto/referencia.svg) | [Abrir SVG](../examples/piloto/passo-200.svg) | [Abrir SVG](../examples/piloto/passo-600.svg) |
| Olhos marrons | Olhos alaranjados | Olhos marrons |

A mudança na cor da pele no passo 600 não é um erro de aderência: o prompt
não especifica pele. O exemplo mostra a melhora de um atributo pedido,
mas também o teto do currículo: silhueta frontal, olhos e cabelo de
biblioteca, sem novas poses, cenário ou acabamento de ilustração.

**Próxima decisão:** antes de aumentar parâmetros ou contexto, comparar
o desenho atual com um busto desenhado em camadas (frontal e, em seguida,
¾). Se o molde novo for visualmente melhor, o objetivo do modelo pequeno
passa a ser escolher as partes e os atributos corretos.
