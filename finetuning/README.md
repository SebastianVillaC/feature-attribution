# Ajuste fino

Esta carpeta no es un experimento independiente: produce los modelos clasificadores sobre los que se mide la
fidelidad de las atribuciones en [faithfulness](../faithfulness/README.md). Replica el setup del artículo de
AttnLRP, que evalúa la fidelidad sobre un LLM adaptado a una tarea de clasificación.

Hay dos formas de adaptar `meta-llama/Llama-3.2-1B-Instruct` a la clasificación de sentimiento de SST-2. Las dos
dejan un modelo estándar de transformers que LXT puede parchear sin cambios.

| Ruta | Script | Qué se entrena | Modelo resultante |
|---|---|---|---|
| A | `cabeza_lineal/ft_cabeza_lineal.py` | Solo una capa lineal sobre el modelo congelado | `LlamaForSequenceClassification` |
| B | `lora/ft_lora.py` | Adaptadores LoRA, fusionados al final en los pesos | `LlamaForCausalLM` |

Los modelos se guardan en `finetuning/modelos/` (excluida de git). Cada script deja su registro de ejecución en
`log_*.txt` dentro de su carpeta.

## Ruta A: cabeza lineal sobre el modelo congelado

Réplica del setup del artículo de AttnLRP para IMDB (Achtibat et al., 2024, Ap. B.1): un LLM congelado más una
capa lineal final entrenada.

- **Modelo:** `h` = estado oculto del último token (ya normalizado por la RMSNorm final), dimensión 2048.
  La cabeza es `z = W h` con `W` de 2 × 2048, sin sesgo, igual que `score` de `LlamaForSequenceClassification`.
- **Entrenamiento:** como el LLM está congelado, `h` no depende de `W`. Las representaciones se calculan una sola
  vez (en bf16) y la cabeza se entrena sobre ellas en fp32. Equivale a una regresión logística sobre `h`.
- **Datos:** todo el split de entrenamiento de SST-2. La validación (872 frases) no se usa para entrenar, porque es
  el conjunto donde luego se mide la fidelidad.
- **Parámetros:** AdamW, tasa de aprendizaje 1e-3, weight decay 1e-2, 5 épocas, lote de 64, semilla 0.
- **Salida:** `W` se copia en `model.score.weight` y se guarda un `LlamaForSequenceClassification` normal. Al final
  se comprueba que el modelo guardado predice igual que la cabeza entrenada.

## Ruta B: LoRA

LoRA (Hu et al., 2022) añade a cada matriz seleccionada `W0` un término de bajo rango `(α/r) · B A`. `W0` queda
congelado y solo `A` y `B` reciben gradiente; como `B` empieza en cero, el modelo arranca idéntico al base.

- **Tarea:** responder `positive` o `negative` en formato chat, sin ejemplos en el prompt.
- **Pérdida:** solo sobre los tokens de la respuesta; los del prompt no cuentan.
- **Configuración LoRA:** `r = 16`, `α = 32`, dropout 0.05, en las proyecciones `q`, `k`, `v`, `o`, `gate`, `up`
  y `down`.
- **Entrenamiento:** AdamW, tasa de aprendizaje 2e-4 con OneCycleLR, 1 época sobre 8000 frases de
  entrenamiento, micro-lote de 8 con acumulación de 2, bf16, gradient checkpointing, semilla 0.
- **Fecha fija en el chat template:** la plantilla de Llama 3.2 inserta la fecha del día en el bloque de sistema.
  Se fija en `26 Jul 2024` para que el prompt sea idéntico en entrenamiento, evaluación y atribución.
- **Salida:** los adaptadores se fusionan en los pesos (`merge_and_unload`) y se guarda un `LlamaForCausalLM`
  estándar, junto con `prompt_config.json` (instrucción, fecha y etiquetas). La medición de fidelidad lee ese
  archivo para reconstruir exactamente el mismo prompt.

### Por qué no ajuste completo ni QLoRA

- **Ajuste completo:** pesos, gradientes y los dos estados de AdamW en fp32 requieren del orden de 15 GB, más que
  la GPU usada.
- **QLoRA:** cuantizar a 4 bits cambiaría la función que se quiere explicar. El modelo que se atribuye debe ser
  el mismo que se entrenó.

## Entorno

El ajuste fino se ejecutó en una GPU NVIDIA con el entorno de `requirements.txt` de esta carpeta. Los scripts
detectan el dispositivo disponible (CUDA, MPS o CPU).

## Fuentes

- Achtibat, R. et al. (2024). AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers.
  ICML 2024. Ap. B.1. [arXiv:2402.05602](https://arxiv.org/abs/2402.05602)
- Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Socher, R. et al. (2013). Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.
  EMNLP 2013. [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2)
