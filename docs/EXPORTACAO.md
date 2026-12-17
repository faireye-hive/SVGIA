# Exportação e desempenho

## INT8 na CPU

Use um checkpoint **Image float** do [treino](TREINO.md). Execute da raiz, com
a venv ativada:

```bash
MODEL=data/runs/anime-v1/modelo.pt
python -m svgia.image.quantizar --model "$MODEL" --out data/runs/anime-v1/modelo-int8.pt --threads 4
python -m svgia.image.benchmark --model "$MODEL" --threads 4 --warmup 2 --runs 5 --tokens 32
python -m svgia.image.benchmark --model data/runs/anime-v1/modelo-int8.pt --threads 4 --warmup 2 --runs 5 --tokens 32
```

INT8 é para **inferência PyTorch CPU**, não para retomar treino. Quantiza
embeddings e algumas lineares; a atenção continua em float32. Compare tamanho,
latência e amostras com o mesmo prompt. Um arquivo menor não implica inferência
mais rápida. `python -m svgia.image.gerar --model` aceita float ou INT8.

## ONNX e Android

```bash
python -m pip install --no-cache-dir 'numpy==2.2.6' 'onnx==1.17.0' 'onnxruntime==1.21.0'
python -m svgia.image.exportar_onnx --model data/runs/anime-v1/modelo.pt --out data/runs/anime-v1/modelo.onnx
```

Esse comando usa o checkpoint **float**, gera o manifesto de vocabulário/contexto
e verifica a saída com ONNX Runtime na CPU. As versões acima são as usadas na
validação Linux com Python 3.12 e PyTorch 2.6.0. Não são requisitos para só
treinar o modelo Image. Para testar a integração, veja o [exemplo Android](../android/README.md).

**Limite:** o Android tem preparação para carregar o modelo e obter logits,
não um aplicativo completo de geração. Não foram validados APK, dispositivo,
NNAPI nem inferência INT4. O grafo exportado também não inclui cache KV.
