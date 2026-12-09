# Plano e estado do SVGIA

## Estado da versão

- **Versão publicada:** 0.9.0 — quantização e otimização CPU.
- **Próxima versão em preparação:** 0.9.1 — exportação ONNX e ponto de integração Kotlin para Android.
- **Base verificada:** `main` em `f1792a7fa89ff984a5c96186be7a71a359411f7d` (SVGIA 0.8.0).
- **Estado da 0.9.0:** publicada em `main`; commit `fd2e195` e tag `v0.9.0` apontando para esse commit. O commit `ec5e126` registra a publicação.
- **Estado da 0.9.1:** exportação dinâmica validada em CPU desktop com ONNX Runtime; suíte com 16 testes passa. Android SDK, APK e aparelho ainda não foram validados.
- **Pesos publicados:** nenhum. Os checkpoints usados na validação são temporários e não foram adicionados ao Git.

## Concluído em 0.9.0

- Cache KV causal incremental no Image, preservando os parâmetros e os nomes do `state_dict` float.
- Carregamento de checkpoints Image float existentes e formato persistente INT8 CPU para inferência; embedding quantizado por linha, camadas feed-forward e projeção final quantizadas dinamicamente. Atenção permanece float32.
- Benchmark com seed, warm-up, repetição, tamanho/bytes dos pesos, pico RSS e latência.
- Avaliador para perda em conjuntos sintéticos retidos Image e Motion.
- Regressões para os recursos acumulados 0.1–0.8, equivalência do cache, round-trip INT8, fidelidade de logits e demo integrada.
- Smoke train/inference para Image e Motion e execução do pipeline procedural demo.

## Pendências / critérios para as próximas versões

1. **Pico de RAM:** reduzir a memória transitória do carregador INT8; medir cold-start e RSS estável em checkpoints treinados reais.
2. **Qualidade:** obter um checkpoint Image treinado representativo e medir erro de quantização em prompts retidos. Validade XML/SVG continua sendo uma métrica estrutural, não artística.
3. **Android:** escolher um runtime e formato compatíveis com os operadores concretos, construir com toolchain disponível e medir em um dispositivo Android.
4. **ONNX:** instalar/obter `onnx` em ambiente de desenvolvimento e testar exportação e execução end-to-end antes de declarar suporte.
5. **INT4:** avaliar backend e esquema de quantização para embeddings, MHA e lineares; manter adiado até haver equivalência e teste CPU/Android reproduzíveis.

Motion continua um modelo separado e independente nesta versão. Não há conversão ou quantização Motion em 0.9.0.

## Preparação Android 0.9.1

- Exportador ONNX float32 opset 17 com sequência dinâmica e manifesto de vocabulário/contexto.
- Comparação PyTorch/ONNX Runtime para prefixos de 1, 4 e 7 tokens.
- Exemplo Kotlin para abrir o artefato Android e obter logits do último token, com número configurável de threads CPU.
- Cache KV não exportado. NNAPI, INT8/INT4 móvel, geração completa do SVG e execução em dispositivo permanecem pendentes.
