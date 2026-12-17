# SVGIA — desenho vetorial, treino e inferência CPU

Protótipo Python: um Transformer causal aprende uma linguagem de desenho em vez de gerar pixels. O renderizador é independente e não usa PyTorch. O modelo padrão tem aproximadamente 9,1 milhões de parâmetros. Não há pesos treinados distribuídos. O dataset é sintético, com onze categorias simples, composição de dois objetos e personagens cartoon articuláveis; não é um gerador de arte/anime geral.

**Guia atual:** [treinar e avaliar o SVGIA no Kubuntu](docs/TREINO.md), incluindo dados próprios, piloto CPU, retomada e roteiro para anime. As seções de versões abaixo registram a evolução do projeto.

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

O otimizador é restaurado. Em checkpoints novos, use o mesmo arquivo de treino, lote e seed para retomar a sequência de lotes. O checkpoint é salvo a cada 100 passos por padrão e ao concluir; uma interrupção entre salvamentos perde os passos desde o último checkpoint.

Para experimentar o modelo padrão (~9,1 M), use outro checkpoint:

```bash
python treinar.py --steps 2000 --batch 4 --threads 4 --out checkpoints/modelo9m.pt
python gerar.py 'um gato roxo à direita' --model checkpoints/modelo9m.pt --out gato.svg --size 1024
```

A inferência CPU usa cache KV e restringe a saída à gramática vetorial, mas um SVG válido pode ignorar a frase. O vocabulário é fixo e palavras desconhecidas viram `<UNK>`. Confira no [guia](docs/TREINO.md#5-saber-se-melhorou) como comparar checkpoints com dados separados e amostras geradas de verdade. A exportação ONNX é um passo de preparação; não equivale a um aplicativo Android validado.

## Protocolo

`PAL n` + n triplas RGB (0–255); `LAYER n` (0–15); `RECT x y w h c`; `CIRCLE cx cy r c`; `ELLIPSE cx cy rx ry c`; `TRI x1 y1 x2 y2 x3 y3 c`; `CURVE x0 y0 x1 y1 x2 y2 x3 y3 c` (curva Bézier fechada); `<END>`. `c` é um índice da paleta; o desenho é limitado a 64 formas, em uma área lógica 255×255, escalável via SVG. Cada forma recebe um ID determinístico baseado na ordem de criação (`o000` etc.). A paleta permite até 16 cores, o dataset inicial utiliza oito entradas. Não há execução de código ou SVG arbitrário produzido pela IA.

## Animação

```bash
python animacao_demo.py
xdg-open animacao.svg
```

Demonstração manual de keyframes SVG, independente do modelo. Em uma próxima versão, treinar sequências de movimento com IDs persistentes, transformações e interpolação. IDs atuais são estáveis apenas dentro da mesma cena; ainda não há rastreamento entre cenas ou rig de personagens.

## Próximos passos

Avaliação com prompts de teste e combinações retidas, componentes reutilizáveis, variações anatômicas, rig e animação. Só depois, medir quantização, RAM e latência no Android.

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

## SVGIA 0.3.0 — personagens e hierarquia

O dataset mistura aproximadamente 35% de personagens sintéticos e 65% do currículo 0.2. São figuras cartoon frontais simples, não anime realista. Varia cabelo, camisa, tom de pele, posição, braços levantados/abaixados e expressão sorrindo/sério. Não há rig animado nem inferência de movimento nesta versão.

Novos comandos: `PART id` abre um grupo, `ENDPART` fecha. O personagem (0) é raiz; cabeça (1) contém cabelo (2), olhos (3/4), boca (5). Tronco (6), braços (7/8), pernas (9/10) são filhos do personagem. IDs de papel não podem se repetir, e LAYER não é permitido dentro de um grupo. O SVG usa IDs como `g-cabeca` e `g-braco-esquerdo`, preservando IDs oNNN das formas. Grupos sem formas não aparecem no SVG. São papéis anatômicos para um único personagem por cena, não IDs universais entre imagens. Coordenadas ainda são absolutas; pivôs, transformações animadas e keyframes virão depois.

O parser antigo continua aceitando desenhos 0.1/0.2. O vocabulário cresce por adição; checkpoints antigos precisam de migração explícita dos embeddings ou novo treinamento. Não sobrescreva os anteriores. O contexto padrão permanece 256.

```bash
git pull
python teste.py
python vetor.py --count 20000 --out data/train-v03.jsonl --preview exemplo-v03.svg
python vetor.py --count 20 --characters-only --out data/personagens-demo.jsonl --preview personagem.svg
xdg-open personagem.svg
python treinar.py --data data/train-v03.jsonl --dim 192 --layers 3 --heads 4 --steps 4000 --batch 4 --threads 4 --out checkpoints/modelo-v03.pt
python gerar.py 'um personagem com cabelo azul e camisa verde com braços levantados sorrindo' --model checkpoints/modelo-v03.pt --out personagem-ia.svg
```

A amostra personagem.svg é sintética, não saída de IA treinada. A máscara de inferência restringe hierarquia e fechamento dos grupos; não garante anatomia ou cumprimento do prompt. Os testes cobrem a estrutura, os IDs, rejeição de grupos inválidos e o orçamento de contexto. Próximo passo: componentes reutilizáveis e transformações locais.

## SVGIA 0.4.0 — componentes reutilizáveis

`COMP id x y sx sy rot c1 c2` usa 9 tokens (comando + oito argumentos). Biblioteca local de 11 componentes: olhos, cabelo, sorriso, boca neutra, braços em duas poses, pernas, tronco e cabeça. x/y são âncora (0–255); sx/sy são escalas independentes de 1–64 (16 = tamanho original); rot é 0–255, mapeado para 0–360 graus (64 = 90°); c1/c2 são índices da paleta. Os IDs são fixos na ordem definida em componentes.py. As formas continuam vetoriais e ficam em grupos SVG transformáveis. Nenhuma instrução arbitrária, URL externa ou código SVG livre é executado.

O dataset mantém cerca de 65% do currículo 0.2 e 35% de personagens; entre personagens, 80% usam componentes e 20% coordenadas livres. Os exemplos compactos atuais usam escala 16 e rotação 0 para garantir equivalência com o desenho livre; treinar variações contínuas dessas transformações ainda é trabalho futuro. A gramática valida todos os limites também na inferência. O protocolo antigo continua renderizável. Checkpoints antigos não são diretamente compatíveis com o token COMP adicionado; use outro arquivo.

```bash
git pull
python teste.py
python comparar.py --count 1000
python vetor.py --count 20 --characters-only --out data/demo-v04.jsonl --preview personagem-v04.svg
xdg-open personagem-v04.svg
python vetor.py --count 20000 --out data/train-v04.jsonl --preview exemplo-v04.svg
python treinar.py --data data/train-v04.jsonl --dim 192 --layers 3 --heads 4 --steps 4000 --batch 4 --threads 4 --out checkpoints/modelo-v04.pt
python gerar.py 'um personagem com cabelo azul e camisa verde com braços levantados sorrindo' --model checkpoints/modelo-v04.pt --out personagem-ia.svg
```

Para comparar dados sem componentes, use --characters-only --raw-characters com a mesma seed e outro --out/--preview. comparar.py mede tokens de desenhos equivalentes, não latência nem RAM. Os testes verificam equivalência de coordenadas para componentes sem transformação, limites de argumentos, IDs e SVG. A qualidade neural permanece não medida; ainda não há pesos treinados. Próxima etapa: mais variações visuais de personagens (anime/cartoon) e avaliação de generalização.

## SVGIA 0.5.0 — estilos e cel shading

Três estilos procedurais de personagem frontal: cartoon, chibi (cabeça maior e corpo curto) e anime estilizado (rosto com queixo, olhos alongados e proporções mais altas). Cabelo curto, longo ou espetado; cores de cabelo, olhos e roupa; três tons de pele; expressões e braços em duas poses. As formas recebem sombras chapadas e brilhos, sem aumentar a aridade do comando COMP. A biblioteca passa de 11 para 22 componentes (IDs 0–10 preservados); cada componente continua usando apenas 9 tokens. As cores da sombra são computadas pelo gerador do dataset, não pelo renderizador.

Mistura de treinamento: 40% personagens com estilos, 20% personagens do currículo anterior, 40% formas/objetos do currículo 0.2. São exemplos sintéticos, não ilustrações de anime complexas. O contexto continua 256; o vocabulário inclui estilos, cortes de cabelo e cores de olhos. Checkpoints anteriores exigem migração ou novo treino; use nomes separados. O SVG anterior permanece válido. Ainda não há pesos treinados ou medição de qualidade neural.

```bash
git pull
python teste.py
python estilos.py --out previews
xdg-open previews/anime.svg
python vetor.py --count 100 --style anime --out data/anime-demo.jsonl --preview anime.svg
python vetor.py --count 20000 --out data/train-v05.jsonl --preview exemplo-v05.svg
python treinar.py --data data/train-v05.jsonl --dim 192 --layers 3 --heads 4 --steps 5000 --batch 4 --threads 4 --out checkpoints/modelo-v05.pt
python gerar.py 'um personagem estilo anime com cabelo azul longo e olhos verdes camisa roxa braços abaixados sorrindo' --model checkpoints/modelo-v05.pt --out anime-ia.svg
```

O script estilos.py renderiza os três estilos com a mesma seed, sem PyTorch. --style seleciona um único estilo no dataset. Os testes verificam vocabulário, orçamento de contexto, IDs anatômicos, paleta e distinção das geometrias dos olhos. A próxima etapa é rig com pivôs locais e articulações, ainda não implementado.

## SVGIA 0.6.0 — rigging 2D

O módulo rig.py transforma desenhos compactos de um personagem compatível em um esqueleto rígido de dez articulações: raiz, cabeça, dois ombros, cotovelos, quadris e joelhos. Os grupos filhos herdam a transformação do pai; a rotação do cotovelo não altera o ombro. A posição e escala originais dos componentes são mantidas. As silhuetas dos braços e pernas são substituídas por segmentos vetoriais articulados no SVG rigado; o desenho fonte fica intacto. Não é deformação de malha nem cinemática inversa. Os pivôs são locais ao grupo SVG correspondente, não todos em coordenadas globais.

```bash
git pull
python teste.py
python rig.py --style anime --out rig-demo
xdg-open rig-demo/aceno.svg
python rig.py --style chibi --out rig-chibi --angle ombro-direito=-60 --angle cotovelo-direito=-45
xdg-open rig-chibi/personalizado.svg
```

O diretório contém original.svg, repouso.svg, aceno.svg, passo.svg, drawing.txt e rig.json (pivôs, limites e IDs). Opcionalmente, use --drawing resultado.txt de gerar.py. O rig exige cabeça compacta conhecida e um componente compacto de braço/perna por membro, rejeitando desenhos incompletos ou incompatíveis. Nem todo resultado da IA será rigável. O comando set_pose recebe ângulos absolutos relativos à pose original em graus e translação opcional da raiz; não acumula transformações. Não usa PyTorch, não modifica o vocabulário nem o dataset, e mantém os checkpoints 0.5 compatíveis. A IA ainda não prevê movimento. As poses são manuais; interpolação, sequências temporais e treino de movimento serão etapas futuras.

## SVGIA 0.7.0 — Motion

Modelo de movimento separado do modelo Image: MLP pequeno (bag-of-words PT-BR, duas camadas ocultas de 128), regressão de duração e 9 quadros-chave uniformes; cada quadro contém 10 ângulos e 2 coordenadas de translação. Não prevê pixels, não é um LLM e não compreende ações arbitrárias. O currículo sintético inclui acenar, caminhar, correr, pular, dançar e inclinar a cabeça, com lado, velocidade e pequenas variações. As poses são procedurais, não captura de movimento. O modelo aprende aproximações médias; não há garantia de naturalidade, contato com o solo, equilíbrio ou generalização. Use um personagem com braços neutros para melhor correspondência às poses. O rig mantém as limitações 0.6.

Demonstração sem rede neural, usando apenas biblioteca padrão:

```bash
git pull
python teste.py
python motion.py --demo acenar --style anime --svg aceno.svg --loop
xdg-open aceno.svg
python motion.py --demo caminhar --svg caminhada.svg --frames quadros --fps 24
```

SVG animado usa SMIL, compatível com navegadores modernos; alguns visualizadores estáticos não reproduzem a animação. O exportador de quadros escreve SVGs individuais incluindo os extremos. A interpolação linear é determinística; loop pode ter salto quando início/fim diferem. Não usa cinemática inversa.

Treino CPU e inferência neural:

```bash
python motion.py --count 10000 --out data/motion.jsonl --seed 42
python motion.py --count 1000 --out data/motion-val.jsonl --seed 43
python motion_model.py train --steps 2000 --batch 64 --threads 4 --validation data/motion-val.jsonl
python motion_model.py infer "acenar devagar para a direita" --out motion.json
python motion.py --clip motion.json --style anime --svg animacao-ia.svg
xdg-open animacao-ia.svg
```

A validação usa novas amostras do mesmo gerador, não uma divisão de ações inéditas. A saída é validada e limitada aos intervalos do rig. Para usar um personagem gerado anteriormente, adicione --drawing resultado.txt à última chamada; desenhos incompatíveis são rejeitados. Checkpoints Image 0.5/0.6 continuam compatíveis, sem mudança no vocabulário. O checkpoint Motion é independente, salvo a cada 100 passos; --resume usa --steps como total. Não há pesos publicados. A próxima versão integra geração de personagem e movimento em um pipeline único a partir do texto.

## SVGIA 0.8.0 — pipeline integrado

animar.py separa um prompt PT-BR em descrição visual canônica (compatível com o currículo 0.5) e descrição de movimento (compatível com 0.7). Suporta um personagem frontal, um estilo, uma ação conhecida, velocidade e lado. É um parser de vocabulário limitado, não um LLM: palavras fora dos campos conhecidos podem ser ignoradas. As cores são as oito do currículo de imagem; preto/branco/cinza ainda não estão disponíveis. Valores omitidos usam anime, cabelo azul curto, camisa verde, olhos marrons, sorriso, velocidade normal e lado direito. Não suporta múltiplas ações, cenários complexos ou animação de câmera.

Sem instalar PyTorch ou baixar pesos:
```bash
git pull
python teste.py
python animar.py "um personagem anime de cabelo azul longo, olhos verdes, camisa roxa, caminhando lentamente para a direita" --plan-only
python animar.py "um personagem anime de cabelo azul longo, olhos verdes, camisa roxa, caminhando lentamente para a direita" --demo --out animacao.svg
firefox animacao.svg
```

Com os dois checkpoints treinados:
```bash
python animar.py "um personagem chibi com cabelo rosa, camisa verde, acenando devagar para a esquerda" --image-model checkpoints/modelo-v05.pt --motion-model checkpoints/motion.pt --out animacao-ia.svg
```

O modo padrão exige os dois modelos, tenta até três gerações Image para obter um personagem compatível com rig e braços neutros e não substitui resultados silenciosamente. --fallback-demo permite substituição procedural explícita por etapa e registra aviso e origem em .meta.json. --demo usa apenas procedimentos, não IA. --drawing resultado.txt permite reaproveitar geometria compatível, ignorando os atributos visuais do novo prompt (aviso registrado). --frames quadros --fps 24 exporta quadros SVG; --loop repete o SVG. Os arquivos auxiliares .txt, .motion.json e .meta.json armazenam desenho, movimento e origem/parâmetros. A resolução altera só a renderização, não o tamanho da saída neural.

## SVGIA 0.9.0 — quantização e otimização CPU

Esta versão mantém o vocabulário e os parâmetros dos checkpoints Image 0.5–0.8. O carregador ainda aceita checkpoints float antigos. A geração Image pode usar cache KV causal: o prefixo é calculado uma vez e cada token seguinte acrescenta suas chaves e valores por camada. O teste compara logits token a token com a execução causal sem cache e verifica que a geração greedy produz o mesmo desenho.

Para converter um checkpoint Image treinado para um artefato de inferência INT8 persistente:

```bash
python quantizar.py --model checkpoints/modelo-v05.pt --out checkpoints/modelo-v05-int8.pt --threads 4
python gerar.py "um personagem estilo anime com cabelo azul curto e olhos marrons camisa verde braços abaixados sorrindo" --model checkpoints/modelo-v05-int8.pt --out personagem-int8.svg --threads 4
```

A conversão quantiza por linha os embeddings e quantiza dinamicamente as camadas lineares da rede feed-forward e a projeção de saída. As projeções de atenção permanecem float32. O comando informa a redução do arquivo de inferência (comparação sem estados do otimizador), erro médio/máximo de logits e concordância top-1 no prompt de fidelidade. Para avaliar outro prompt, use `fidelity` em `quantizar.py` ou os testes. O checkpoint original não é sobrescrito. O backend dinâmico é o do PyTorch CPU nesta máquina; não há promessa de que o formato INT8 seja portável para outro backend.

O benchmark reproduzível registra número de parâmetros, bytes estimados de pesos e do `state_dict`, tamanho do checkpoint, RSS antes do carregamento e pico durante carregamento/inferência, latência total e milissegundos por token. Usa seed fixa, um prefixo e tokens de continuação determinísticos, warm-up e repetições:

```bash
python benchmark.py --model checkpoints/modelo-v05.pt --seed 42 --threads 4 --warmup 2 --runs 5 --tokens 32
python benchmark.py --model checkpoints/modelo-v05-int8.pt --seed 42 --threads 4 --warmup 2 --runs 5 --tokens 32
python avaliar.py image --model checkpoints/modelo-v05-int8.pt --data data/heldout-image.jsonl
python avaliar.py motion --model checkpoints/motion.pt --data data/heldout-motion.jsonl
```

`avaliar.py` calcula entropia cruzada de tokens Image ou erro quadrático normalizado Motion em dados sintéticos retidos. Use uma seed separada para gerar o conjunto retido. Isso mede ajuste ao currículo sintético, não validade artística nem aderência subjetiva ao prompt. Motion permanece independente e não foi quantizado.

### Medição realizada para 0.9.0

Medição nesta sessão em AMD Ryzen 5 4600G, Kubuntu/Linux, 11 GiB de RAM visíveis, PyTorch CPU e uma thread. O modelo padrão de 9.098.880 parâmetros foi inicializado aleatoriamente, sem treino. Prefixo de 12 tokens, continuação cacheada de 32 tokens, 2 warm-ups e 5 medições; valores são uma referência local, não garantia para qualquer checkpoint ou tamanho de lote.

| Métrica | Float32 | INT8 |
| --- | ---: | ---: |
| Checkpoint de inferência | 36.422.550 bytes | 18.485.142 bytes |
| Pesos estimados | 36.395.520 bytes | 18.447.152 bytes |
| Latência média por token | 5,006 ms | 3,836 ms |
| Pico de RSS acima do início do processo | 89.931.776 bytes | 114.081.792 bytes |

Neste ensaio, INT8 reduziu o arquivo em 49,2% e a latência média por token em 23,4%, mas o pico de RSS foi aproximadamente 24,2 MB maior. O caminho de carregamento ainda instancia estruturas float antes de ler o checkpoint quantizado; portanto, a redução de arquivo/pesos não se traduziu em menor pico de RAM nesta medição. Em um modelo smoke treinado por apenas 3 passos (84.864 parâmetros), o checkpoint INT8 ficou 38,3% menor, mas foi mais lento; esse modelo pequeno não representa uma execução otimizada. Os números de fidelidade com pesos aleatórios e as métricas de holdout são verificações de funcionamento, não validação de qualidade artística.

INT4 não foi implementado: a arquitetura tem embeddings amarrados à projeção de saída e atenção com pesos próprios, sem backend INT4 testado para esse conjunto de operadores. ONNX também não foi exportado: o pacote `onnx` não estava disponível para validar o grafo; ONNX Runtime instalado por si só não confirma exportabilidade. Android continua sendo trabalho de preparação: é necessário escolher e testar um backend/format de runtime para Android e confirmar operadores, memória e latência no dispositivo. O INT8 atual deve ser tratado como artefato CPU PyTorch, não como pacote Android.

Próximas etapas: reduzir o pico de RSS no carregamento, executar testes de quantização em um checkpoint Image realmente treinado, escolher e validar uma rota ONNX/Android com toolchain presente e medir no próprio dispositivo. Nenhum checkpoint treinado foi publicado no repositório; por isso, a compatibilidade de nomes/formatos foi coberta por pesos sintéticos compatíveis e pelo teste de regressão, não por um arquivo histórico real.

Foram executados 15 testes cumulativos para as gramáticas e pipelines 0.1–0.8, cache, INT8 e pipeline de demo. Também foi feito smoke train/inference Image e Motion em datasets sintéticos pequenos, avaliação held-out de 16 amostras para cada modelo e renderização do pipeline demo. Esses treinos de três passos não são modelos utilizáveis; não há pesos treinados distribuídos. Histórico de medições e comandos reproduzíveis ficam documentados aqui; os diretórios de dados/checkpoints permanecem locais e ignorados pelo Git.

O estado atual e as pendências priorizadas estão em [PLANO.md](PLANO.md).

## SVGIA 0.9.1 — preparação de inferência Android

`exportar_onnx.py` exporta checkpoints Image float para ONNX opset 17 com comprimento de sequência variável e valida logits no ONNX Runtime CPU. O código Kotlin em `android/SvgiaImageSession.kt` carrega o modelo via ONNX Runtime Android e recebe IDs do vocabulário para retornar os logits do token final. A integração deve começar pelo CPU. O estado KV do Python não foi exportado, portanto cada chamada Android reprocessa o prefixo completo.

```bash
.venv/bin/python -m pip install --no-cache-dir onnx==1.17.0
.venv/bin/python exportar_onnx.py --model checkpoints/modelo-v05.pt --out /tmp/svgia-image.onnx
```

Copie o ONNX gerado para `app/src/main/assets/` do aplicativo Android hospedeiro e siga [`android/README.md`](android/README.md) para dependência e exemplo Kotlin. O manifesto ao lado do modelo guarda o vocabulário, o contexto e os nomes/tipos dos tensores. Exportação e equivalência foram testadas em PyTorch 2.6.0 e ONNX Runtime 1.21.0 para prefixos de 1, 4 e 7 tokens.

Esse passo cobre execução do modelo e logits no Android. O aplicativo ainda precisa portar tokenização PT-BR, gramática de geração e renderização SVG. APK, aparelho Android, NNAPI e quantização móvel ainda não foram testados. A preparação de Android não altera o modelo Motion.
