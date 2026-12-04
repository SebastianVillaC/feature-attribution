# AttnLRP (Layer-wise Relevance Propagation para transformers)

Script: `lxt_llama.py` · Salida: `lxt_llama_heatmap_mps.pdf` (3 páginas: completo, sin BOS, solo contexto) · Condiciones comunes: [notas técnicas](../../docs/notas-tecnicas.md)

## Cómo funciona

**Layer-wise Relevance Propagation (LRP)** parte del valor que se quiere explicar (aquí, el logit del token
predicho) y lo reparte hacia atrás, capa por capa, entre las entradas de cada capa. Cada una recibe una parte
según cuánto contribuyó, hasta llegar a los embeddings del prompt. La suma de las relevancias de entrada debería
ser (idealmente) igual al logit: esto se llama **conservación**.

**AttnLRP** (Achtibat et al., ICML 2024) define reglas de reparto para las piezas de un transformer que el LRP
clásico no trataba bien. Los números de abajo son los que usa `lxt.efficient` para Llama:

| Pieza | Regla | Cómo lo implementa lxt |
|---|---|---|
| RMSNorm | identidad: la normalización no se lleva relevancia | Corta el gradiente a través de la varianza. |
| Activación del MLP (SiLU) | identidad | `identity_rule_implicit` |
| Producto `gate * up` del MLP | uniforme: mitad para cada factor | `divide_gradient(·, 2)` |
| Atención: `q·k` y `softmax·v` | uniforme | Divide el gradiente de q y k por 4 y el de v por 2. |
| Dropout | desactivado | Devuelve la entrada sin cambios. |

`lxt.efficient` implementa estas reglas **modificando el gradiente**: con `monkey_patch` reemplaza el
`forward` de esas piezas para que su backward sea el de LRP. Después basta con un backward normal, y la
relevancia de cada entrada es **gradiente × entrada**. Cuesta lo mismo que un gradiente: un forward más un backward.

## Implementación

1. `monkey_patch(modeling_llama)` parchea `LlamaMLP`, `LlamaRMSNorm`, `Dropout` y las funciones de atención.
   **Antes** de cargar el modelo.
2. Carga el modelo en bf16 en MPS y desactiva los gradientes de los parámetros.
3. `model.train()` + `gradient_checkpointing_enable()`: HF solo aplica el checkpointing en modo train. Es seguro
   porque el dropout está parcheado (y Llama-3.2 tiene `attention_dropout = 0`).
4. Obtiene los embeddings del prompt y hace el forward con `inputs_embeds.requires_grad_()`.
5. Toma el logit máximo de la última posición e imprime el top-5.
6. `max_logits.backward()` → `relevance = (grad * input).float().sum(-1)`.
7. Imprime la conservación `ΣR / logit`, normaliza a [-1, 1] y guarda el PDF.
8. Guarda un segundo PDF sin el BOS, renormalizado con el resto de los tokens (ver [el token BOS](../../docs/notas-tecnicas.md#el-token-bos)).

## Parámetros

| Variable / línea | Valor | Por qué |
|---|---|---|
| `path` | `'meta-llama/Llama-3.2-1B-Instruct'` | Modelo común a los tres métodos. |
| `device_map` | `'mps'` | Mac. En una GPU NVIDIA: `'cuda'`. |
| `torch_dtype` | `torch.bfloat16` | El del paper; ver [bf16 vs fp32](../../docs/notas-tecnicas.md#bfloat16-vs-float32). |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | activado | Si una operación no existe en Metal, cae a CPU en vez de fallar. |
| `max_logits.backward()` | sin argumento | Ver la nota de abajo. |
| `.float()` antes de `.sum(-1)` | fp32 | Suma de 2048 dimensiones con precisión. |

**Resultado actual:** token `'320'`, logit 25.125, `ΣR = 13.899`, `ΣR/logit = 0.553`. Con AttnLRP la
conservación no es exacta y parte de la relevancia no llega a la entrada. Se imprime como diagnóstico,
igual que la completeness de IG.

### Nota: `backward()` vs `backward(max_logits)`

El quickstart del paper usa `max_logits.backward(max_logits)` porque usa `lxt.explicit`, donde el gradiente
**ya es** la relevancia y hay que sembrarlo con el valor del logit. Con `lxt.efficient` (este script) la
relevancia es gradiente × entrada, y ese producto ya parte del valor del logit con un `backward()` simple.
Copiar la línea del paper multiplica toda la relevancia por el logit una vez más (medido: ΣR pasa de 13.1 a
316.4 = 24.25 × 13.1). El heatmap normalizado no cambia, pero los valores sin normalizar sí.

### Diferencias con el quickstart del paper que no se copiaron

- `lxt.explicit` + `attnlrp.register(model)`: exige torch 2.1 y transformers 4.46, y aquí hay 2.6 y 4.52.
  `lxt.efficient` es la API de lxt 2.x y aplica las mismas reglas AttnLRP. Se verificó que el mapa por defecto
  para Llama es `attnLRP` y no `cp_LRP`.
- El paper usa Llama-3.1-8B en CUDA; aquí Llama-3.2-1B en MPS.

## Fuentes

| Elemento de la implementación | Fuente | Cita / detalle |
|---|---|---|
| Reglas AttnLRP vía `lxt.efficient` + `monkey_patch` | Repositorio oficial [rachtibat/LRP-eXplains-Transformers](https://github.com/rachtibat/LRP-eXplains-Transformers) y su documentación ([lxt.readthedocs.io](https://lxt.readthedocs.io)) | Implementación de los autores del paper (lxt 2.1). |
| Prompt del Monte Everest y token explicado | Paper de AttnLRP, Fig. A.4 (p. 22) | El mismo texto y pregunta, en LLaMa 2-7b: *"How high did they climb in 1922? According to the text, the 1922 expedition reached 8,"*. |
| bf16 | Paper, App. B.1 (p. 21) | *"All computations are performed in the Brain Floating Point (bfloat16) half-precision format"*. |
| Se explica el logit, sin softmax | Paper, §4.1.1 (p. 8) | *"we attribute all methods without the softmax at the classification output"*. |
| Backward sembrado con el logit | Paper, App. B.1 (p. 22) | *"initiating the backward pass at the designated token positions with the logit output for LRP"*. Con `lxt.efficient` eso equivale a `backward()` + gradiente × entrada (ver la nota de arriba). |
| Relevancia por token = suma sobre el embedding | Paper, App. B.2 (p. 23) | *"In the case of LLMs, we aggregated the relevance for each token"*. |

Referencia: R. Achtibat et al., "AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers",
ICML 2024 ([arXiv:2402.05602](https://arxiv.org/abs/2402.05602)).

## Cambiar de modelo

Solo funciona con arquitecturas para las que lxt 2.1 tiene reglas:
`llama`, `qwen2`, `qwen3`, `gemma3`, `bert`, `gpt2`. Hay que tocar tres lugares:

```python
# 1) línea 9: el módulo de la arquitectura
from transformers.models.qwen2 import modeling_qwen2

# 2) línea 18: parchear ese módulo
monkey_patch(modeling_qwen2, verbose=True)

# 3) líneas 22-23: el modelo y su clase
path = 'Qwen/Qwen2.5-1.5B-Instruct'
model = modeling_qwen2.Qwen2ForCausalLM.from_pretrained(
```

Y opcionalmente el nombre del PDF (líneas 87 y 109).

Limitaciones:
- **Arquitectura no soportada:** `monkey_patch` lanza `ValueError`. Hay que escribir un `patch_map` propio
  (ver `lxt/efficient/models/llama.py` como plantilla).
- **La clase importa, no solo el nombre.** SmolLM2 es `llama` (sirve tal cual con `modeling_llama`).
  `gemma-3-4b-it` es multimodal (`Gemma3ForConditionalGeneration`), no un `ForCausalLM` de texto.
- **Si el modelo no se parchea bien**, el backward es un gradiente normal y el resultado deja de ser LRP sin
  ningún error. `verbose=True` imprime qué se parcheó: deben aparecer el MLP, la norma y la atención.
- **BOS:** Qwen2.5 no antepone BOS; Llama y Gemma sí. Cambia el primer token del heatmap. La página sin BOS siempre quita el primer token: con un modelo sin BOS quitaría una palabra del texto (el script imprime un aviso).
- **Memoria:** en 16 GB, modelos de hasta ~3B en bf16.

## Otros archivos

- `dementia/`: la misma técnica sobre una nota clínica (1B y 3B). La versión `_FResponse` genera la respuesta
  completa y guarda un heatmap renormalizado sin el BOS.
- `analyze_relevance.py`: análisis numérico del `.pt` que guardan los scripts de `dementia/`. Agrega la
  relevancia de subtoken a palabra y a frase.
