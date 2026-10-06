# IG: Integrated Gradients

Script: `ig_llama.py` · Salida: `ig_heatmap_<baseline>_m<N_ITER>.pdf` (3 páginas: completo, sin BOS, solo contexto) · Condiciones comunes: [README principal](../README.md)

## Cómo funciona el método

El gradiente dice cuánto cambia el logit si se mueve un poco la entrada, pero solo **localmente**. Integrated
Gradients (Sundararajan et al., 2017) recorre un camino recto desde una entrada de referencia (el **baseline**
x′, "sin información") hasta la entrada real x, y acumula el gradiente a lo largo de todo el camino:

```
IG_i = (x_i − x′_i) · ∫₀¹ ∂f/∂x_i (x′ + α(x − x′)) dα
```

La integral se aproxima con una suma de Riemann de `m = N_ITER` pasos (α = 1/m, 2/m, …, 1): **cada paso es un
forward y un backward**. La relevancia de un token es la suma de IG sobre sus 2048 dimensiones de embedding.

**Completeness:** la suma de todas las atribuciones debe ser igual a `f(x) − f(x′)`. Si no lo es, la integral no
convergió (faltan pasos). El script imprime el error relativo `|ΣIG − Δf| / |Δf|`; el objetivo es < 0.05.

## Implementación

- `zennit.attribution.IntegratedGradients`: la librería y configuración que usó el paper de AttnLRP para comparar
  contra IG (App. A.1.2). Por defecto usa baseline cero y 20 pasos.
- `f` = clase `LogitObjetivo`: recibe los embeddings y devuelve el logit del token objetivo en la última posición.
  Usa `logits_to_keep=1` para calcular solo la última posición.
- El backward de cada paso se inicia con 1 (`lambda out: torch.ones_like(out)`), como en el paper (App. B.1).
- **Sin `monkey_patch`**: IG necesita el gradiente real del modelo, no el de LRP.
- Gradient checkpointing con `model.train()`, igual que LXT. Hay un `assert` de que `attention_dropout == 0`
  para que `train()` no cambie el forward.
- `liberar()` (`gc.collect()` + `torch.mps.empty_cache()`) entre pasos: devuelve al sistema la memoria que
  PyTorch dejó reservada. **No cambia el resultado**: se probó con y sin, y da idéntico bit a bit. Solo evita
  que la memoria de Metal crezca paso a paso.
- Antes de IG imprime la respuesta greedy (`N_GEN` tokens) y el top-5. Al final imprime la completeness y los
  10 tokens más relevantes.

## Variables y valores

| Variable | Valor | Opciones | Por qué |
|---|---|---|---|
| `path` | `'meta-llama/Llama-3.2-1B-Instruct'` | cualquier causal LM | Modelo común. |
| `DTYPE` | `torch.bfloat16` | `torch.float32` | Mismo que LXT. bf16 vs fp32 cambia poco el ranking de IG. |
| `BASELINE` | `"cero"` | `"eot"` | El de zennit y el paper. |
| `N_ITER` | **50** | 20 (paper), 100 | Ver abajo. |
| `N_GEN` | 20 | | Tokens de la respuesta que se imprimen (solo informativo). |

### Por qué `N_ITER = 50` y no 20 como el paper

Con el baseline cero, el camino empieza en embeddings casi nulos. Ahí la RMSNorm amplifica mucho los gradientes,
así que con pocos pasos la integral se estima mal. Medido con este modelo y prompt (bf16, MPS):

| m | error de completeness | tiempo | tokens del heatmap que cambian > 0.05 respecto a m = 100 |
|---|---|---|---|
| 20 (paper) | **0.42** | 15 s | 30 |
| **50** | 0.068 | 43 s | 11 |
| 100 | 0.085 | 83 s | — |

Con m = 20 la suma de atribuciones explica solo el 58 % del logit, y comparar así contra LXT deja a IG en
desventaja. m = 50 alcanza la completeness de m = 100 en la mitad de tiempo. La memoria no crece con m porque
los pasos se calculan de a uno; solo crece el tiempo. Para reproducir exactamente el paper: `N_ITER = 20`.

### Por qué bf16

Se comparó contra fp32 (con una versión anterior del prompt). La diferencia entre bf16 y fp32 es menor que la
que produce cambiar `N_ITER`. Acumular la integral en fp32 o calcular el logit final en fp32 no cambió nada.
Así que se usa bf16, como LXT.

### Por qué baseline cero

Es la elección del paper. El baseline **define** qué explica IG ("respecto a qué"): con `"eot"` (embedding de
`<|eot_id|>`) la integral converge antes (error 0.035 con m = 100), pero el ranking de tokens no se parece al
del baseline cero (Spearman ≈ 0.07). No son versiones más o menos precisas del mismo resultado, son preguntas
distintas.

### Limitaciones

- **La completeness no llega a 0.05** con m = 50 (0.068). Es cercana, no exacta.
- **El BOS es inestable:** su relevancia cambia de signo según m (−5.2 con m = 20, −3.2 con m = 50, +3.4 con
  m = 100). No hay que interpretarlo. En la página sin BOS, el token siguiente (`Context`) queda casi igual
  de rojo que `320`: el primer token de texto también absorbe parte de ese efecto.
- **Costo:** cada paso es un forward + backward sobre todo el prompt. Con prompts largos o modelos grandes el
  tiempo crece linealmente con m.

## Cómo cambiar de LLM

IG no depende de la arquitectura: sirve cualquier causal LM de transformers que acepte `inputs_embeds` y
`logits_to_keep`. En transformers 4.52 lo aceptan Llama, Qwen2, Qwen3 y Gemma3; GPT-2 no, y ahí hay que quitar
`logits_to_keep=1` de la línea 129. Líneas a modificar:

```python
# línea 50: el módulo de la arquitectura
from transformers.models.qwen2 import modeling_qwen2

# línea 54: el modelo
path = 'Qwen/Qwen2.5-1.5B-Instruct'

# línea 67: la clase
model = modeling_qwen2.Qwen2ForCausalLM.from_pretrained(path, torch_dtype=DTYPE).to(device)
```

Alternativa genérica: `from transformers import AutoModelForCausalLM` y
`AutoModelForCausalLM.from_pretrained(path, torch_dtype=DTYPE)`.

A revisar después del cambio:
- **Línea 111: `assert model.config.attention_dropout == 0.0`.** Protege el uso de `model.train()`. Si el config
  no tiene ese atributo (p. ej. `gemma-3-4b-it`, que es multimodal y lo guarda en `text_config`; o GPT-2, que
  usa `attn_pdrop`), falla. Hay que verificar a mano que el dropout sea 0 y adaptar la línea.
- **`N_ITER`:** los números de arriba son de Llama-3.2-1B. Con otro modelo hay que mirar la completeness impresa
  y subir m si el error es grande.
- **`BASELINE = "eot"`** usa `tokenizer.eos_token_id`, que no siempre es `<|eot_id|>`: en Qwen2.5 es
  `<|im_end|>`.
- **BOS:** Qwen2.5 no antepone BOS; Llama y Gemma sí. La página sin BOS siempre quita el primer token: con un modelo sin BOS quitaría una palabra del texto (el script imprime un aviso).
- **Memoria:** en 16 GB, modelos de hasta ~3B en bf16. El gradient checkpointing ya está activo.
