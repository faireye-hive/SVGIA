# SVGIA Image no Android

O primeiro alvo móvel é a inferência Image float32 via ONNX Runtime no CPU. O grafo aceita prefixos de tamanho variável até `context`; o código Kotlin retorna os logits do último token. A aplicação hospedeira fica responsável pela tokenização PT-BR, amostragem/gramática de comandos e renderização SVG.

## Exportar o modelo

Na raiz do repositório SVGIA, com a [venv e as dependências ONNX](../docs/EXPORTACAO.md#onnx-e-android), exporte um checkpoint Image float:

```bash
python -m svgia.image.exportar_onnx \
  --model data/runs/anime-v1/modelo.pt --out /tmp/svgia-image.onnx
```

O exportador valida o grafo com ONNX Checker e compara logits do PyTorch com ONNX Runtime em prefixos de comprimentos diferentes. Copie `svgia-image.onnx` para `app/src/main/assets/`. O arquivo `svgia-image.manifest.json` inclui vocabulário, limite de contexto e nomes/tipos dos tensores. Um checkpoint quantizado PyTorch não pode ser usado como entrada deste exportador.

## Integrar ao aplicativo

Adicione ONNX Runtime Android à dependência Gradle do módulo. Mantenha a versão igual à versão ONNX Runtime usada para a validação do grafo.

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.21.0")
}
```

Inclua `SvgiaImageSession.kt` no source set Kotlin e use a sessão fora da thread da interface:

```kotlin
val image = SvgiaImageSession(applicationContext)
val logits = image.nextLogits(longArrayOf(1, 27, 31, 2))
// image.close() ao liberar o modelo
```

`nextLogits` espera IDs do vocabulário do manifesto, não texto. O exemplo apenas verifica inferência do próximo token. A geração completa do SVG ainda precisa portar a tokenização, as regras de gramática e o renderizador Python para o aplicativo.

## Limites validados

- Exportação ONNX opset 17 com comprimento de sequência dinâmico e lote 1.
- Equivalência de logits validada no CPU por ONNX Runtime 1.21.0 para comprimentos 1, 4 e 7, com PyTorch 2.6.0.
- Modelo exportado em float32. O cache KV não está no grafo móvel, então cada chamada reprocessa o prefixo completo.
- NNAPI, quantização ONNX/INT8, APK, NDK e execução em dispositivo Android ainda precisam de validação no projeto e hardware de destino.

Para builds com R8/minificação, confira a regra de preservação do pacote `ai.onnxruntime` na documentação da versão escolhida do ONNX Runtime.
