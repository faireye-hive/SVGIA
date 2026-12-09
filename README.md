# SVGIA 0.2 — experimento de texto para desenho vetorial

Protótipo Python: um Transformer causal aprende uma linguagem de desenho em vez de gerar pixels. O renderizador é independente e não usa PyTorch. O modelo padrão tem aproximadamente 9,1 milhões de parâmetros. Não há pesos treinados distribuídos. O dataset é sintético, com onze categorias simples, posições, cores e composição de dois objetos; não é um gerador de arte/anime geral.

## Teste no Kubuntu

Python 3.10+; PyTorch 2.5+ para o treino. A etapa de SVG/dataset usa somente a biblioteca padrão. Para não guardar o cache de pip na pasta pessoal, use `--no-cache-dir`; confira o espaço disponível no disco e em /tmp. O ambiente virtual fica no projeto.

```bash
git clone https://github.com/faireye-hive/SVGIA.git
cd SVGIA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python teste.py
python vetor.py --count 10000 --out data/train.jsonl
xdg-open exemplo.svg
```

## Primeiro treino (CPU)

Comece pequeno para verificar velocidade. O primeiro modelo tem aproximadamente 1,44 M de parâmetros; não confundir este checkpoint com o modelo padrão.

```bash
python treinar.py --dim 192 --layers 3 --heads 4 --steps 1000 --batch 4 --threads 4
python gerar.py 'uma casa azul no centro' --out resultado.svg
xdg-open resultado.svg
```

Retome o mesmo checkpoint, indicando o passo TOTAL desejado:

```bash
python treinar.py --resume --steps 2000 --batch 4 --threads 4
```

O otimizador é restaurado; a ordem dos lotes não é retomada exatamente. O checkpoint é salvo a cada 100 passos e ao concluir; não é salvo se o processo for interrompido entre checkpoints.

Para experimentar o modelo padrão (~9,1 M), use outro checkpoint:

```bash
python treinar.py --steps 2000 --batch 4 --threads 4 --out checkpoints/modelo9m.pt
python gerar.py 'um gato roxo à direita' --model checkpoints/modelo9m.pt --out gato.svg --size 1024
```

Não há garantia de qualidade ou velocidade; o treino completo precisa ser avaliado. Inferência CPU, sem cache KV, com máscara gramatical; a validade do SVG não garante que o desenho corresponda ao texto. O vocabulário é fixo e palavras desconhecidas viram UNK. A arquitetura ainda não tem avaliação de generalização, quantização nem exportação Android.

## Protocolo

`PAL n` + n triplas RGB (0–255); `LAYER n` (0–15); `RECT x y w h c`; `CIRCLE cx cy r c`; `ELLIPSE cx cy rx ry c`; `TRI x1 y1 x2 y2 x3 y3 c`; `CURVE x0 y0 x1 y1 x2 y2 x3 y3 c` (curva Bézier fechada); `<END>`. `c` é um índice da paleta; o desenho é limitado a 64 formas, em uma área lógica 255×255, escalável via SVG. Cada forma recebe um ID determinístico baseado na ordem de criação (`o000` etc.). A paleta permite até 16 cores, o dataset inicial utiliza oito entradas. Não há execução de código ou SVG arbitrário produzido pela IA.

## Animação

```bash
python animacao_demo.py
xdg-open animacao.svg
```

Demonstração manual de keyframes SVG, independente do modelo. Em uma próxima versão, treinar sequências de movimento com IDs persistentes, transformações e interpolação. IDs atuais são estáveis apenas dentro da mesma cena; ainda não há rastreamento entre cenas ou rig de personagens.

## Próximos passos

Avaliação com prompts de teste e combinações retidas, anatomia, mais variedade geométrica, grupos hierárquicos e animação. Só depois, medir quantização, RAM e latência no Android.

## Novidades da versão 0.2.0

- PATH2 e PATH3 representam duas ou três curvas Bézier cúbicas consecutivas em um único caminho fechado. A primeira posição é seguida por seis coordenadas para cada curva e pelo índice da cor. CURVE permanece compatível.
- O dataset mistura cerca de 50% dos exemplos anteriores e 50% de novos exemplos; os novos incluem coração, folha, nuvem e cenas com dois objetos em camadas diferentes.
- Relações espaciais: à esquerda de, à direita de, acima de, abaixo de. As coordenadas têm pequenas variações de posição e escala.
- A gramática de inferência usa ARITY e passa a aceitar os novos comandos automaticamente. O renderizador continua independente e só aceita comandos numéricos conhecidos.
- Os IDs determinísticos continuam por forma, não por personagem; ainda não há grupos articulados.

**Migração:** desenhos 0.1 continuam renderizáveis. Checkpoints 0.1 não são compatíveis com o vocabulário expandido. Não sobrescreva seus checkpoints antigos. Gere um dataset novo e treine com um arquivo separado:

```bash
git pull
python teste.py
python vetor.py --count 20000 --out data/train-v02.jsonl --preview exemplo-v02.svg
python treinar.py --data data/train-v02.jsonl --dim 192 --layers 3 --heads 4 --steps 3000 --batch 4 --threads 4 --out checkpoints/modelo-v02.pt
python gerar.py 'uma folha verde acima da casa azul' --model checkpoints/modelo-v02.pt --out folha-casa.svg
xdg-open folha-casa.svg
```

Retomada: use o mesmo --data e --out com --resume e um valor total maior de --steps. Não há pesos publicados. As formas sintéticas não são arte pronta; as relações espaciais no dataset e a validade da gramática não garantem aderência do modelo treinado ao prompt.
