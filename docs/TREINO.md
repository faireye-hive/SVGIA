# Treinar e avaliar o SVGIA no Kubuntu

O SVGIA aprende a emitir **comandos vetoriais**, não pixels. O fluxo é
`frase → Transformer → tokens de desenho → renderizador → SVG`.
Os módulos em `svgia.vector` também conseguem desenhar por **regras**, sem modelo.
Isso dá uma referência para comparar com o treino, não uma demonstração de
qualidade do modelo. Não há pesos treinados neste repositório.

## 1. Preparar o ambiente

Execute os comandos a partir da raiz do repositório. Se ainda não tiver uma cópia:

```bash
git clone https://github.com/faireye-hive/SVGIA.git
cd SVGIA
```

Os comandos abaixo já usam os módulos do pacote `svgia`; os atalhos antigos
da raiz foram removidos. Veja os [comandos atuais](../README.md#estrutura) se
estiver seguindo um tutorial antigo. A troca não exige refazer dados ou checkpoints.

Primeiro, veja se o renderizador funciona. Basta Python 3.10 ou mais recente, sem PyTorch:

```bash
python3 -m svgia.vector.estilos --seed 42 --out data/previews
xdg-open data/previews/anime.svg
```

Para treinar, use um ambiente virtual na pasta do projeto. No Linux x86-64
com Python 3.12, esta é a instalação CPU de referência:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
python -c 'import sys, torch; print(sys.version.split()[0], torch.__version__, torch.cuda.is_available())'
python -m unittest discover -s tests
```

`False` para CUDA é normal nessa instalação e não impede o treino. Se não houver
wheel para sua versão de Python, use o [seletor oficial do PyTorch](https://pytorch.org/get-started/locally/)
para encontrar uma combinação compatível. Evite instalar no Python do sistema.
Confira o espaço disponível na pasta do projeto e em `/tmp`; `--no-cache-dir`
desativa o cache permanente do pip, mas o download e a instalação ainda usam disco.
No Ryzen com vídeo integrado, comece com `--device cpu`. Não conte com a iGPU
apenas porque existe uma opção `cuda`.

## 2. Teste rápido: treinar, retomar, gerar e abrir o SVG

Este teste é para verificar o encadeamento de ponta a ponta. **20 passos não
ensinam o modelo a fazer anime**. Se já houver um teste salvo, escolha outro
valor para `SMOKE`. Por segurança, o treinador recusa sobrescrever um checkpoint
existente sem `--resume`.

```bash
SMOKE=data/runs/smoke
mkdir -p "$SMOKE"

python -m svgia.vector.vetor --style anime --count 96 --seed 42 \
  --out "$SMOKE/train.jsonl" --preview "$SMOKE/treino-referencia.svg"
python -m svgia.vector.vetor --style anime --count 24 --seed 43 \
  --out "$SMOKE/val.jsonl" --preview "$SMOKE/val-referencia.svg"

python -m svgia.image.treinar --data "$SMOKE/train.jsonl" --out "$SMOKE/modelo.pt" \
  --device cpu --dim 96 --layers 2 --heads 4 --context 256 \
  --batch 4 --threads 2 --seed 42 --steps 10 --save-every 10

python -m svgia.image.treinar --data "$SMOKE/train.jsonl" --out "$SMOKE/modelo.pt" \
  --device cpu --batch 4 --threads 2 --seed 42 --steps 20 --save-every 10 --resume

python -m svgia.image.gerar 'um personagem estilo anime com cabelo azul longo e olhos verdes camisa roxa braços abaixados sorrindo' \
  --model "$SMOKE/modelo.pt" --out "$SMOKE/gerado.svg" --size 512 \
  --temperature 0 --seed 42 --threads 2
xdg-open "$SMOKE/gerado.svg"

python -m svgia.evaluation.avaliar image --model "$SMOKE/modelo.pt" --data "$SMOKE/val.jsonl" --threads 2
```

O checkpoint é `modelo.pt`. O gerador grava o SVG e o fluxo de tokens em
`gerado.txt`. Se uma geração falhar, preserve a mensagem e registre a falha;
não a substitua por `treino-referencia.svg` e não a conte como sucesso do
modelo. Para fazer uma inspeção sem `xdg-open`, abra o SVG local no navegador
ou no Inkscape.

O último comando mede entropia cruzada por token: quanto menor, melhor o modelo
prevê os comandos corretos **quando recebe o prefixo correto**. Não mede se o
personagem gerado livremente ficou bonito, coerente ou fiel à frase.

## 3. Piloto maior no CPU

Crie o dataset inteiro e **separe por grupo**, em vez de gerar dois arquivos
só com seeds diferentes. Seeds distintas mudam os sorteios, mas podem repetir
frases e desenhos. Aqui o preparador mantém textos ou desenhos idênticos no
mesmo lado da divisão.

```bash
PILOTO=data/runs/anime-v1
mkdir -p "$PILOTO"
python -m svgia.vector.vetor --style anime --count 5300 --seed 42 \
  --out "$PILOTO/corpus.jsonl" --preview "$PILOTO/referencia.svg"
python -m svgia.data.preparar_dataset --input "$PILOTO/corpus.jsonl" \
  --train "$PILOTO/train.jsonl" --validation "$PILOTO/val.jsonl" \
  --validation-fraction 0.10 --seed 42 --context 256

time python -m svgia.image.treinar --data "$PILOTO/train.jsonl" --out "$PILOTO/modelo.pt" \
  --device cpu --dim 192 --layers 3 --heads 4 --context 256 --lr 0.0003 \
  --batch 4 --threads 4 --seed 42 --steps 200 --save-every 100

python -m svgia.evaluation.avaliar image --model "$PILOTO/modelo.pt" --data "$PILOTO/val.jsonl" \
  --threads 2 --generate 12 --seed 42 --samples-dir "$PILOTO/av-step-200"
```

O comando com `time` mede o **seu** computador, inclusive carregamento de dados
e salvamentos. Use a velocidade dos 200 passos para estimar a continuação e
compare amostras reais antes de aumentar o tempo. `--dim 192 --layers 3 --heads 4`
usa um modelo de cerca de 1,45 milhão de parâmetros; `--dim` precisa ser
divisível por `--heads`. O lote é de 4 exemplos por passo, não de 4 exemplos no
treino inteiro. Se estiver lento, compare 2 e 4 threads com o mesmo modelo e
volume de dados antes de aumentar dimensão ou contexto.
Como o código carrega as amostras do JSONL em RAM, lote menor reduz a memória do
modelo por passo, mas não resolve sozinho um arquivo grande demais. O currículo
anime padrão testado usa 214 tokens por linha contando o texto e os marcadores.
Com contexto 256 cabem esses exemplos; meça de novo se alterar o dataset. Partes
complexas podem estourar o contexto. Aumentar só `--size` na geração muda
o tamanho declarado do SVG, não adiciona detalhe ao desenho aprendido.

Para estender o piloto a **600 passos totais**, não 600 adicionais:

```bash
cp "$PILOTO/modelo.pt" "$PILOTO/modelo-step-200.pt"
python -m svgia.image.treinar --data "$PILOTO/train.jsonl" --out "$PILOTO/modelo.pt" \
  --device cpu --batch 4 --threads 4 --seed 42 --steps 600 --save-every 100 --resume
python -m svgia.evaluation.avaliar image --model "$PILOTO/modelo.pt" --data "$PILOTO/val.jsonl" \
  --threads 2 --generate 12 --seed 42 --samples-dir "$PILOTO/av-step-600"
```

### Checkpoint e retomada

- `--out` aponta para o único checkpoint atualizado a cada `--save-every`
  e no último passo. Ao interromper entre salvamentos, você perde os passos
  desde o último arquivo salvo. Faça cópias com outro nome se quiser comparar
  estágios; não há seleção automática de um melhor checkpoint.
- `--resume` carrega arquitetura, pesos, passo e otimizador do arquivo
  indicado por `--out`. Mantenha o mesmo arquivo de treino, lote e seed;
  checkpoints novos verificam essa compatibilidade e recompõem a posição na
  sequência de lotes. Isso não promete igualdade numérica entre hardwares ou
  versões do PyTorch. A taxa do otimizador é restaurada, mesmo se você passar outro `--lr`.
- Checkpoints antigos do mesmo vocabulário podem não registrar informação
  suficiente para reproduzir a ordem passada. Checkpoint INT8, exportação
  ONNX ou pesos Motion **não** servem para retomar o treino Image.
- Para um experimento de outra dimensão, n° de camadas, contexto ou dataset,
  use um `--out` novo e não use `--resume`. Use somente checkpoints de origem
  confiável.

## 4. Treinar com seus próprios desenhos

Use desenhos próprios, encomendas com permissão explícita para esse uso ou
materiais com licença verificada que permita o treino e o destino pretendido.
Guarde no dataset ou num manifesto a fonte, autoria, licença/permissão e o ID
de origem. Redesenhar por cima de uma imagem não substitui essa verificação.
Não copie coleções de anime ou personagens de terceiros só porque as imagens
estão acessíveis na internet.

O treinador lê **JSONL UTF-8 com um objeto por linha**, que contém uma frase
em português (`prompt`) e o desenho na gramática SVGIA (`drawing`). Não lê
PNG/JPG nem XML SVG bruto. Para adaptar um desenho existente, represente suas
formas e componentes com os comandos descritos no [protocolo](PROTOCOLO.md)
e renderize o resultado para conferir a aproximação. Não há importador genérico
de SVG neste fluxo.

Exemplo mínimo de uma linha (sintética, não um corpus suficiente):

```json
{"prompt":"um círculo azul no centro","drawing":"PAL 1 65 120 220 CIRCLE 128 128 40 0 <END>","group":"pingente-001","source":"vetor próprio","license":"uso próprio autorizado"}
```

Prefira descrições com ordem e vocabulário consistentes no começo. Para incluir
nomes inéditos de objetos, não basta adicioná-los ao JSONL: o vocabulário é
fixo. `--allow-unk` permite registrar palavras desconhecidas como `<UNK>`;
isso não ensina distinções entre essas palavras. Mantenha pose, recorte e
recolorações de uma mesma fonte com o mesmo `group` para não vazar o desenho
entre treino e avaliação. O preparador verifica a estrutura dos dados e
separa os grupos; ele não valida a propriedade intelectual nem adivinha
derivações visuais.

```bash
python -m svgia.data.preparar_dataset --input data/meus-vetores.jsonl \
  --train data/meus-vetores-train.jsonl --validation data/meus-vetores-val.jsonl \
  --validation-fraction 0.15 --seed 42 --context 256
```

Para treinar esses dados, troque `--data` no primeiro comando de treino e use
outro `--out`. No avaliador, aponte `--data` para a validação. Se todos os
arquivos pertencerem a um único grupo, obtenha fontes independentes em vez
de quebrar o grupo para forçar a divisão. Use um conjunto de teste preso
desde o início e não ajuste o modelo medindo sempre as mesmas imagens finais.

## 5. Saber se melhorou

Compare checkpoints com o mesmo arquivo de validação, `--seed`, quantidade de
desenhos e configuração de threads. A geração mede prompts distintos, escolhidos pela seed, sem repetir a mesma entrada
só porque ela tem mais de um desenho de referência. Use uma nova pasta por avaliação, porque
`--samples-dir` não deve sobrescrever uma avaliação anterior.

| Medida | O que responde |
| --- | --- |
| Entropia por token | O modelo prediz melhor o próximo comando diante da referência? |
| SVG renderizável | A sequência gerada é válida e tem conteúdo? |
| Compatibilidade com rig | Em personagens elegíveis, o desenho tem a estrutura que o animador espera? |
| Atributos, quando a referência os permite | O modelo acertou cabelo, pose, expressão e cores da referência sintética? |
| Revisão lado a lado | Silhueta, olhos, sobreposição, sombreamento e consistência parecem melhores? |

Para concluir que o visual melhorou, abra os SVGs reais de saída. Sugestão:
separe 24–36 prompts previamente, sem os usar no treino. Inclua casos em que
só muda uma cor, cabelo curto/longo, braços, expressão e combinações reservadas.
Marque as falhas em vez de trocar exemplos ruins por seeds melhores.
As métricas automáticas são diagnósticos, **não** notas de qualidade artística. Veja os [resultados do piloto](RESULTADOS-PILOTO.md).
Amostras do gerador procedural e do modelo neural devem ser identificadas
separadamente. Para medir tempo e RAM de inferência CPU de forma controlada,
use `python -m svgia.image.benchmark --model "$PILOTO/modelo.pt" --threads 4 --warmup 2 --runs 5 --tokens 32`;
ele mede passos do modelo, não toda a geração e abertura de um SVG.

## 6. Próximos passos para anime com mais qualidade

1. **Melhorar o desenho-base primeiro.** Escolha um busto frontal editável com
   cabelo de trás, cabeça, olhos, boca, cabelo da frente e roupa em grupos
   distintos. Desenhe boas silhuetas, contornos variáveis, sombras e brilhos
   numa direção consistente. Antes de treinar, peça para alguém comparar o
   molde novo e o antigo com nomes ocultos. O trabalho [See-through](https://arxiv.org/abs/2602.03749)
   é uma referência sobre camadas e regiões ocultas em anime, não um exportador
   de SVG ou uma fonte automática de dados reutilizáveis.
2. **Ensinar escolhas, não o traçado inteiro de uma vez.** Experimente o
   modelo prevendo um conjunto curto de atributos; um renderizador monta o
   retrato com componentes bem desenhados. Preserve o protocolo atual
   enquanto testa a ideia. Predizer todas as curvas de um cabelo consome
   contexto; um `PATH3` custa 22 tokens no formato atual. A separação entre
   formas de alto nível e os comandos que as desenham também aparece em
   [DeepSVG](https://proceedings.neurips.cc/paper_files/paper/2020/hash/bcf9d6bd14a2095866ce8c950b702341-Abstract.html),
   que trabalha com ícones vetoriais, não com anime. Se a estrutura já funcionar, deixe o modelo propor apenas pequenos detalhes residuais, como mechas ou adornos: sobram 42 tokens no exemplo atual de 214/256, e duas curvas `PATH3` já precisam de 44.
3. **Criar exemplos que isolem mudanças.** Hoje o sorteio de cabelo, camisa e
   olhos escolhe cores *diferentes* entre si. Acrescente pares com troca
   isolada de cor e casos com cabelo e olhos da mesma cor em um currículo
   novo; retenha algumas combinações. Só depois passe de frontal para ¾ e
   retoque poses/rig. Mais passos no dataset antigo não criam ângulos,
   roupas ou anatomia que ele nunca mostra.

Para comparar com outra abordagem, [OmniSVG](https://papers.neurips.cc/paper_files/paper/2025/hash/a510f05a574d4203ef3952973672fe2f-Abstract-Conference.html) é uma referência multimodal de geração vetorial em escala maior, não um substituto direto para o modelo executado neste CPU. [DuetSVG](https://arxiv.org/abs/2512.10894) modela imagem e comandos vetoriais; a aplicação mais leve aqui seria rasterizar os próprios SVGs para comparar a silhueta e detectar partes cortadas no mesmo conjunto, sem copiar a arquitetura.

Esses são experimentos propostos, não recursos implementados nem resultados
garantidos. Primeiro busque fidelidade aos atributos suportados e consistência
visual; só aumente o modelo se a comparação no mesmo conjunto justificar.

## Fora do treino Image

- [Motion](ANIMACAO.md#treinar-motion-na-cpu) aprende movimentos em um treino
  separado, com outro dataset e checkpoint. O treino acima aprende a desenhar
  personagens; não aprende a animá-los.
- [INT8 CPU](EXPORTACAO.md#int8-na-cpu) é opcional
  para inferência; compare a saída e o desempenho com o checkpoint float
  antes de escolher. [Exportação ONNX](EXPORTACAO.md#onnx-e-android)
  não equivale à validação de um aplicativo Android. Os comandos deste
  tutorial focam no fluxo Image em CPU.

## Se algo der errado

- **`ModuleNotFoundError: torch`**: ative a `.venv` e confira
  `python -c 'import torch; print(torch.__version__)'`. O Python do sistema
  e o Python da venv não compartilham o pacote.
- **`contexto insuficiente`**: o contexto inclui texto, os marcadores e os
  comandos. Simplifique a peça ou reavalie o limite antes de calibrar outro
  treino. Mudar o contexto de um checkpoint existente altera a arquitetura.
- **Palavra desconhecida ou desenho inválido no preparo**: siga a linha
  indicada; ajuste vocabulário, paleta, grupos e `<END>`. Não cole XML no
  campo `drawing`. `--allow-unk` não corrige tokens de desenho.
- **Checkpoint já existe**: use `--resume` para continuar o mesmo treino ou
  escolha outro `--out` para começar do zero. Na retomada, mantenha os bytes
  do JSONL (inclusive ordem das linhas), `--batch` e `--seed`; passe
  `--steps` maior que o passo salvo.
- **SVG válido, mas genérico ou diferente da frase**: não é um problema de
  resolução. Compare amostra procedural, composição inédita e curvas de
  validação. Se o modelo repete o mesmo retrato para toda frase, melhore
  a diversidade e o balanceamento antes de aumentar os passos.
