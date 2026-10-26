# Grad×AttnRoll: gradient-weighted attention rollout

Script: `gradattnroll_llama.py` · Salida: `gradattnroll_heatmap.pdf` (3 páginas: completo, sin BOS, solo contexto) · Condiciones comunes: [README principal](../README.md)

## Cómo funciona el método

La matriz de atención A_l de cada capa dice cuánto mira cada token (fila, query) a cada token anterior
(columna, key). **Attention rollout** (Abnar & Zuidema, 2020) encadena esas matrices de la primera capa a la
última para estimar cuánto llega de cada token de entrada a cada posición de salida. La identidad I representa
la conexión residual: lo que el token ya tenía pasa a la capa siguiente sin pasar por la atención.

La atención por sí sola no dice si lo que se mira **sirve para la predicción**. **Grad×AttnRoll** (Chefer, Gur &
Wolf, ICCV 2021a) pondera cada peso de atención por el gradiente del logit respecto a ese peso, se queda con la
parte positiva y promedia sobre las cabezas:

```
Ā_l = E_h[ (∂f/∂A_l ⊙ A_l)^+ ]                       (T × T)
R_0 = I,   R_l = (I + Ā_l) · R_{l−1}                  (ec. 23 del paper de AttnLRP)
relevancia del token i = R_L[T−1, i]                  fila de la última posición
```

Es la versión que el paper de AttnLRP (App. A.1.4 y B.3) usó como comparación. En LLaMa-2-7b obtuvo
ΔA = 1.61 (IMDB) y 9.79 (Wikipedia): el mejor método que no es LRP de la Tabla 1.

Diferencias con LXT e IG:
- **Solo hay relevancia positiva.** El `^+` descarta lo que va en contra de la predicción (limitación señalada
  por el paper, §2.2). El heatmap es solo rojo.
- **No es aditivo.** La suma de la fila no tiene relación con el logit. Los valores no se comparan con los de LXT
  ni IG, solo los rankings.

## Implementación

- **Atención eager** (`attn_implementation="eager"`): SDPA y FlashAttention no devuelven los pesos A. Es lo mismo
  que hizo el paper en su benchmark (App. B.8).
- Un forward con `output_attentions=True` y `logits_to_keep=1` devuelve las L matrices A_l (1, h, T, T), ya
  después de la softmax. `torch.autograd.grad(f, attentions)` da ∂f/∂A_l en un solo backward, iniciado con 1
  (App. B.1 del paper).
- `f` es el logit del token predicho en la última posición, sin softmax, igual que en los otros métodos.
- Los parámetros no tienen gradiente. Se pone `requires_grad` en los embeddings de entrada solo para que las A
  queden dentro del grafo; el gradiente respecto a la entrada no se usa.
- Gradient checkpointing con `model.train()`, igual que LXT e IG, con el `assert` de `attention_dropout == 0`.
- **Sin `monkey_patch`**: hace falta el gradiente real del modelo.
- El producto `∂f/∂A ⊙ A`, el promedio sobre cabezas y el rollout se calculan en fp32 (`.float()` antes de
  promediar, como en los demás).
- Llama-3.2-1B usa GQA (8 cabezas key/value), pero A viene por cabeza de query: se promedia sobre 32.
- **Normalización a [0, 1] sin la última posición.** R_L[T−1, T−1] incluye su propio término identidad y vale
  ≥ 1, así que dominaría la escala. Se pone a 0 antes de dividir por el máximo y su valor se imprime aparte.
  En el heatmap el último token (`,`) queda en blanco.
- Imprime la respuesta greedy, el top-5, los 10 tokens más relevantes, el valor del token explicado y el del BOS.

## Variables y valores

| Variable | Valor | Opciones | Por qué |
|---|---|---|---|
| `path` | `'meta-llama/Llama-3.2-1B-Instruct'` | cualquier causal LM; también la variable de entorno `MODEL` | Modelo común. |
| `DTYPE` | `torch.bfloat16` | `torch.float32` | Mismo que LXT. Ver abajo. |
| `DISCARD` | 1.0 | (0, 1) | Umbral dt de Gildenblat: los valores de Ā por encima de ese cuantil se ponen a 0. 1.0 = no se descarta nada. |
| `N_GEN` | 20 | | Tokens de la respuesta que se imprimen (solo informativo). |

### Por qué bf16, y qué implica

Medido con este modelo y prompt (414 tokens, MPS), contra fp32:

| | bf16 | fp32 |
|---|---|---|
| Logit de `'320'` | 25.875 | 25.946 |
| Spearman sobre los tokens de contexto | 0.9999 | — |
| Top-10 / top-20 en común | 10 / 10, 20 / 20 | — |
| Diferencia máxima en el heatmap normalizado | 0.003 | — |
| Tokens visibles (> 0.05) | 15 | 15 |
| Tiempo del método | ~1 s | ~1 s |

bf16 no cambia el resultado, así que se usa bf16 como en los demás.

**Detalle:** en bf16 la atención eager no calcula exactamente lo mismo que SDPA. El logit de `'320'` es 25.875
con eager y 25.125 con SDPA (el valor de LXT e IG). En fp32 las dos dan 25.946. Así que, en bf16,
Grad×AttnRoll explica una versión numérica del modelo un poco distinta a la de los otros dos. No se puede
evitar, porque el método necesita los pesos A, pero el token explicado es el mismo y, como muestra la tabla, la
diferencia numérica no cambia el heatmap.

### Por qué dt = 1

El paper probó el descarte de Gildenblat y en LLMs no vio efecto, así que usó dt = 1. Se deja la opción en el
script para reproducir la variante.

### Resultado actual

Token `'320'`, logit 25.875 (bf16, eager). Valor del token explicado (con su identidad): 1.070. Suma del
contexto: 1.046. Ningún token queda en 0 exacto.

| Token (posición) | Relevancia normalizada |
|---|---|
| `320` (212, en "8,**320** m" del contexto) | 1.00 |
| `<\|begin_of_text\|>` (0) | 0.74 |
| `8` (412, en "reached **8**,") | 0.42 |
| ` ` (411) | 0.20 |
| `,` (404) | 0.12 |
| ` text` (403) | 0.10 |
| `595` (326, en "8,**595** m") | 0.10 |
| ` reached` (410) | 0.10 |

El token que más aporta es la respuesta correcta en el contexto. `595` es el distractor (la altura de 1952).

### Limitaciones

- **Solo positivo:** no muestra qué tokens van en contra. Al comparar con LXT o IG hay que comparar solo
  la parte positiva, o rankings.
- **Solo mira la atención:** lo que hacen los MLP y los vectores value entra solo a través del gradiente
  ∂f/∂A, no como un camino propio.
- **El BOS es el 2.º token más rojo** (0.74). Es estable entre bf16 y fp32 (0.156 vs 0.157 sin normalizar),
  pero refleja el "attention sink": mucha atención va al primer token aunque no aporte información.
- **Escala sin significado propio:** no es aditivo ni conservativo; comparar rankings, no valores.
- **Memoria cuadrática en T:** se guardan L × h matrices T × T para A y otras tantas para ∂f/∂A. Con 414 tokens
  son ~175 MB cada una en bf16; con 2048 tokens serían ~4.3 GB cada una, demasiado para 16 GB.

## Sustento (fuentes)

El script reproduce el código oficial de Chefer et al. (2021a), en el repositorio
[hila-chefer/Transformer-MM-Explainability](https://github.com/hila-chefer/Transformer-MM-Explainability)
(`lxmert/lxmert/src/ExplanationGenerator.py`), con la configuración del paper de AttnLRP:

| Elemento de la implementación | Fuente | Cita / detalle |
|---|---|---|
| Ā_l = E_h[(∇A ⊙ A)^+] | Código de Chefer, `avg_heads`; AttnLRP, App. A.1.4 (p. 14) | `cam = grad * cam; cam = cam.clamp(min=0).mean(dim=0)`. En el script: `(G * A).clamp(min=0).mean(dim=1)`. Paper: *"weights the attention matrix with the gradient […] computing the mean value of only positive values"*. |
| R_0 = I, R_l = R_{l−1} + Ā_l · R_{l−1} | Código de Chefer, `apply_self_attention_rules` e inicialización; AttnLRP, ec. 23 | `R_t_t = torch.eye(...)`, `R_ss_addition = torch.matmul(cam_ss, R_ss)`, `R_t_t += R_t_t_add`. En el script: `R = torch.eye(T)`, `R = R + A_bar @ R`. |
| A = pesos de atención tras la softmax; ∇A = ∂f/∂A | Código de Chefer | Usa los mapas de atención (probabilidades tras la softmax) y su gradiente, guardados con hooks. Aquí: `output_attentions=True` y `torch.autograd.grad(f, attentions)`. |
| Objetivo = logit, backward iniciado con 1 | Código de Chefer; AttnLRP, §4.1.1 (p. 8) y App. B.1 (p. 22) | Chefer: `one_hot = torch.sum(one_hot * output)`, sin softmax. Paper: *"without the softmax at the classification output"* y *"with the value 1 for all other baselines"*. |
| dt = 1 (sin descarte) | AttnLRP, App. B.3 (p. 23) y Tablas B.8/B.9 | *"For LLMs, we have not noticed a significant impact on the heatmaps for different discard threshold values of G×AttnRoll. […] we choose the default value of 1 (nothing is discarded, as proposed in the original works)"*. |
| Descarte opcional por cuantil (`DISCARD < 1`) | AttnLRP, App. A.1.4 (Gildenblat, 2023) | Valores de Ā por encima del cuantil Q(dt) se ponen a 0. |
| Atención eager (sin SDPA/FlashAttention) | AttnLRP, App. B.8 (p. 27) | *"Because AtMan, LRP and AttnRollout-variants need access to the attention weights, we did not use flash-attention"*. |
| bf16 | AttnLRP, App. B.1 (p. 21) | *"All computations are performed in the Brain Floating Point (bfloat16) half-precision format"*. |

**Adaptación a un LLM causal (no está escrita en las fuentes):** Chefer lee la fila del token que se explica
(el [CLS] en BERT/ViT, o el de la respuesta en VQA). En un LLM decoder, el token que predice es el último, así que
se toma `R_L[T−1, :]`. Es el análogo directo, pero es una decisión de este proyecto.

Referencias:
- H. Chefer, S. Gur, L. Wolf, "Generic Attention-model Explainability for Interpreting Bi-Modal and
  Encoder-Decoder Transformers", ICCV 2021 (arXiv:2103.15679).
- S. Abnar, W. Zuidema, "Quantifying Attention Flow in Transformers", ACL 2020 (arXiv:2005.00928).
- J. Gildenblat, "Exploring Explainability for Vision Transformers", 2023 (blog, citado por el paper de AttnLRP).
- R. Achtibat et al., "AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers", ICML 2024
  (PDF en la raíz del proyecto; arXiv:2402.05602).

## Cómo cambiar de LLM

Sirve cualquier causal LM de transformers que soporte `attn_implementation="eager"` y devuelva los pesos con
`output_attentions=True`. Si el modelo es de arquitectura `llama` (p. ej. SmolLM2), basta con la variable de
entorno:

```bash
MODEL=HuggingFaceTB/SmolLM2-1.7B-Instruct ../venv/bin/python gradattnroll_llama.py
```

Para otra arquitectura hay que cambiar estas líneas:

```python
# línea 48: el módulo de la arquitectura
from transformers.models.qwen2 import modeling_qwen2

# línea 53: el modelo (o la variable de entorno MODEL)
path = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

# línea 63: la clase (manteniendo attn_implementation="eager")
model = modeling_qwen2.Qwen2ForCausalLM.from_pretrained(path, torch_dtype=DTYPE,
                                                        attn_implementation="eager").to(device)
```

Alternativa genérica: `AutoModelForCausalLM.from_pretrained(path, torch_dtype=DTYPE, attn_implementation="eager")`.

A revisar después del cambio:
- **`logits_to_keep=1` (línea 118):** GPT-2 no lo acepta; hay que quitarlo.
- **Línea 109: `assert model.config.attention_dropout == 0.0`.** Igual que en IG: falla si el config no tiene ese
  atributo (`gemma-3-4b-it`, multimodal, lo guarda en `text_config`; GPT-2 usa `attn_pdrop`).
- **dtype:** comparar una vez bf16 contra fp32, porque la diferencia entre eager y SDPA depende del modelo.
- **BOS:** Qwen2.5 no antepone BOS; Llama y Gemma sí. La página sin BOS siempre quita el primer token: con un modelo sin BOS quitaría una palabra del texto (el script imprime un aviso).
- **Memoria:** además del modelo, la atención eager crece con T² (ver Limitaciones).
