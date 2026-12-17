# Plano do SVGIA

## O que existe

- Image: treino CPU, retomada verificável, geração vetorial e avaliação de SVGs
  e atributos. O [piloto](docs/RESULTADOS-PILOTO.md) mede o currículo sintético,
  não generalização artística.
- Motion: treino separado e animação de personagens compatíveis com o rig.
- Deploy: INT8 PyTorch CPU e exportação ONNX float validados no desktop.
  Há uma preparação Kotlin, mas não um aplicativo Android testado.
- Nenhum peso treinado é distribuído. Veja o [histórico](docs/HISTORICO.md).

## Próximas prioridades

1. **Arte-base:** desenhar um busto anime frontal com silhueta forte, olhos,
   cabelo de trás/franja e sombras em grupos editáveis. Comparar às amostras
   atuais antes de mexer na arquitetura. Depois acrescentar a vista de ¾.
2. **Dados e fidelidade:** incluir variações de um atributo por vez,
   combinações inéditas e grupos de origem. Comparar um modelo que escolhe
   peças e atributos com um parser de regras usando o mesmo renderizador.
3. **Desempenho e Android:** medir latência e RAM com um checkpoint real no
   dispositivo de interesse. Validar a geração inteira, incluindo
   tokenização, gramática e SVG, antes de prometer suporte móvel ou INT4.

O [guia de treino](docs/TREINO.md#6-próximos-passos-para-anime-com-mais-qualidade)
detalha os experimentos de qualidade.
