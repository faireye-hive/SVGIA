# Protocolo vetorial do SVGIA

Os registros JSONL têm `prompt` (texto) e `drawing` (comandos separados por
espaços, não XML). Durante o treino há um `<BOS>` antes do texto e um
`<DRAW>` antes do desenho. Cada `drawing` começa com `PAL` e termina em
`<END>`. A grade lógica é 0–255; `--size` muda as dimensões de saída, não a
geometria aprendida.

| Comando | Argumentos |
| --- | --- |
| `PAL` | Quantidade de cores (1–16), depois uma tripla RGB (0–255) por cor. |
| `LAYER` | Camada de 0 a 15; não pode ser alterada dentro de um grupo. |
| `RECT` | `x y largura altura c`. |
| `CIRCLE` | `cx cy raio c`. |
| `ELLIPSE` | `cx cy rx ry c`. |
| `TRI` | `x1 y1 x2 y2 x3 y3 c`. |
| `CURVE` | Ponto inicial, seis coordenadas da cúbica, cor. |
| `PATH2`, `PATH3` | Ponto inicial, seis coordenadas por cúbica (duas ou três), cor. |
| `COMP` | `id x y sx sy rot c1 c2`; reusa uma peça, com escala `s/16` e giro `rot×360/256`. |
| `PART`, `ENDPART` | Abre um papel anatômico pelo ID; fecha o grupo atual. |

A cor `c` aponta para a paleta a partir de zero. O renderizador limita a cena a
64 formas. Cada forma tem um ID determinístico dentro da cena (`o000`, etc.).
Caminhos são fechados. `PART 0` é o personagem, `PART 1` é a cabeça
(cabelo 2, olhos 3/4 e boca 5). Tronco 6, braços 7/8 e pernas 9/10 são filhos
do personagem. Cada papel aparece no máximo uma vez; são grupos de um único
personagem, não IDs entre quadros.

Exemplo de desenho, em uma linha:

```text
PAL 1 65 120 220 CIRCLE 128 128 38 0 <END>
```

Para validar o próprio JSONL e evitar vazamento na divisão, use o
[preparador descrito no guia](TREINO.md#4-treinar-com-seus-próprios-desenhos).
Os limites executáveis estão em [`svgia.vector.vetor`](../svgia/vector/vetor.py)
e os IDs de componentes em [`svgia.vector.componentes`](../svgia/vector/componentes.py).
