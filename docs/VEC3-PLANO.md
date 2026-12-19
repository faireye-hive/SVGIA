# VEC 3 — plano de componentes parametrizáveis

**Status:** planejamento. Não implementado. O VEC 2 continua sendo o
formato funcional atual; os experimentos de PNG → SVG formam uma etapa de
aquisição de dados independente.

## Objetivo

O VEC 2 reutiliza geometrias idênticas, estilos e grupos. O VEC 3 deverá
reutilizar também geometrias relacionadas, sem precisar aprender cada
variação como um novo símbolo: olhos semelhantes com dimensões diferentes,
bocas e sobrancelhas com pequenas alterações, cabelos com variações de
forma e poses com transformações locais.

A referência compartilhada deve ser opcional. A IA precisa continuar
podendo desenhar um path totalmente novo, sem ficar limitada ao catálogo.

## Proposta de representação (ainda não é uma gramática)

```text
V3 <catalog_sha256>
COMP eye_03
  TX 145 TY 204
  SX 1.05 SY .95
  ROT 0
  COLOR iris 34 81 132
  MORPH eyelid_open 0.72
END
PATH <geometria inédita>
```

O exemplo é conceitual. Na versão executável os símbolos, parâmetros e
valores deverão ter representação numérica compacta, vocabulário
versionado e sem execução de código arbitrário.

## Etapas

### 1. Corpus e medição de referência

- Manter SVGs originais, normalizados, VEC2 e métricas por arquivo.
- Medir tamanho do pacote incluindo catálogo, tokens por desenho, p50/p95
  de contexto, tempo de encode/decode, qualidade visual e RAM.
- Separar famílias de personagens antes de ajustar catálogo ou templates.
- Ampliar o corpus com line art PNG convertido para SVG e revisão visual.
  Não assumir que contornos de tinta correspondam automaticamente a
  olhos, lábios, cabelo ou outras partes semânticas.

### 2. Transformações exatas

- Extração de famílias de paths com os mesmos comandos e coordenadas
  relacionadas por translação, escala e reflexo. Depois considerar rotação
  e transformação afim se a reconstrução puder ser verificada.
- Normalizar coordenadas locais em torno de uma âncora, preservando
  precisão e ordem de desenho.
- Detectar simetria sem eliminar assimetrias reais; manter componentes
  direito/esquerdo e detalhes individuais.
- Aceitar a referência apenas quando reduzir tokens/bytes e a reconstrução
  atingir os critérios exatos. Caso contrário emitir VEC2/geometry inline.

### 3. Templates com parâmetros

- Componentes anotados semanticamente: rosto, olhos, boca, sobrancelhas,
  nariz, orelhas, cabelos, mãos e corpo. Campos de âncora, escala,
  posição, rotação, cor e parâmetros próprios.
- Transformações de grupo devem preservar estilos, gradientes, recortes e
  ordem de pintura; usar IDs locais que não colidam entre instâncias.
- Permitir sobrepor detalhes arbitrários novos aos templates.
- Definir intervalos dos parâmetros e validar os valores no decoder.
- Avaliar dependências entre slots, por exemplo olhos e sobrancelhas
  acompanhando mudanças na cabeça.

### 4. Deformações aproximadas (opt-in)

- Agrupar paths pela topologia e landmarks; só interpolar caminhos com
  comandos compatíveis e pontos correspondentes.
- Comparar template + residual de pequenas diferenças com path completo.
- Testar morfologia paramétrica de boca e pálpebras, intensidade de curva,
  espessura e encaixe do cabelo, poses com transformações locais.
- Nunca confundir similaridade com igualdade. Modo exato permanece padrão;
  simplificação aproximada exige tolerância explícita, com fallback para
  geometria original.
- Reportar IoU de regiões de tinta, pixels diferentes, distância de borda
  e tamanho de sequência. Não usar apenas acurácia global, que favorece
  imagens com muito espaço branco.

### 5. Formato, tokenizer e treinamento

- Formato VEC3 autocontido por catálogo versionado; conservar leitores
  VEC1/VEC2 sem alterar seus IDs existentes.
- Cada referência de template ocupa um token. Valores inteiros comuns
  devem representar coordenadas e parâmetros escalados quando possível.
- Hash do catálogo e do vocabulário no dataset/checkpoint; não retomar
  checkpoints incompatíveis. Catálogo aprendido somente do treino.
- Exportador JSONL com máscaras de loss e orçamento de contexto, sem
  truncar desenhos. Integração ao Transformer em etapa independente,
  com geração restrita pela gramática e renderização para avaliar.
- Avaliar generalização com componentes inéditos e famílias retidas,
  além de reconstruções do catálogo.

### 6. Critérios de aceite

- Round-trip exato dos exemplos suportados, sem aproximação implícita.
- Não regressão dos testes VEC1 e VEC2.
- Benchmark lado a lado VEC2 vs VEC3 usando o mesmo corpus e splits,
  incluindo custo do catálogo, contexto e qualidade.
- Validação explícita de referências, parâmetros e limites de expansão;
  sem scripts/URLs externas.
- Relatório de casos em que um template aumenta custo ou perde qualidade.
  Não ativar esses atalhos automaticamente.

## Fora do escopo deste plano

Reconhecer partes anatômicas de qualquer PNG, reconstruir camadas ocultas,
gerar versões 3D ou animar automaticamente não são garantias de VEC3. A
animação é futura (VEC5), e a geração de geometrias inéditas será
desenvolvida e avaliada ao longo de VEC3/VEC4. Nenhuma meta de redução
percentual é uma promessa antes de medir em um corpus maior.

## Próxima ação

Antes de iniciar VEC3: completar, testar e ampliar o importador PNG → SVG,
organizar os dados e integrar VEC2 ao treinamento experimental. Este documento
preserva as ideias para retomar depois sem mudar o formato atual.
