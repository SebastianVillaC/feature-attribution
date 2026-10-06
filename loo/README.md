# LOO: Leave-one-out (oclusión de un token)

Script: `loo_llama.py` · Salida: `loo_heatmap_<reemplazo>.pdf` (3 páginas: completo, sin BOS, solo contexto) · Condiciones comunes: [README principal](../README.md)

## Cómo funciona el método

Es el método más directo: **quitar un token y ver cuánto cambia la predicción**. Para cada token i del prompt:

```
LOO_i = f(x) − f(x con el embedding del token i reemplazado por b)
```

- `LOO_i > 0`: al quitar el token baja el logit, así que el token **apoya** la predicción.
- `LOO_i < 0`: al quitarlo sube el logit, así que el token **va en contra**.

No usa gradientes, solo forwards: T + 1 evaluaciones del modelo (T = número de tokens, aquí 414).
Es la referencia de perturbación contra la que You et al. (BlackboxNLP 2025) miden la divergencia de LRP.

**No es aditivo:** a diferencia de LXT e IG, la suma de LOO no tiene por qué igualar al logit. Quitar un token a
la vez ignora las interacciones: si dos tokens dicen lo mismo, quitar uno solo casi no cambia nada. Aquí
ΣLOO ≈ 150 contra un logit de 25.

## Implementación

- `captum.attr.FeatureAblation` (Captum es la librería que el paper de AttnLRP usó para su método de
  perturbación). Se usa un **grupo por token** (`feature_mask`): las 2048 dimensiones del embedding del token i
  se reemplazan juntas.
- Se ocluye en el espacio de **embeddings**, no en el texto. El token no se borra: su embedding se reemplaza
  por `b`. Así la secuencia conserva la longitud y las posiciones, y el resto de tokens no se re-tokeniza.
- `f` devuelve el logit del token objetivo en la última posición (`logits_to_keep=1`), con `torch.no_grad()`.
- `LOO_BATCH` versiones ocluidas se evalúan en un mismo forward.
- **Sin `monkey_patch`**: solo hace falta el forward original. **Sin gradient checkpointing**: no hay backward.
- `liberar()` entre lotes, igual que en IG: libera memoria reservada y no cambia el resultado.
- Imprime la respuesta greedy, el top-5, los tokens más positivos y negativos y el valor del BOS.

## Variables y valores

| Variable | Valor | Opciones | Por qué |
|---|---|---|---|
| `path` | `'meta-llama/Llama-3.2-1B-Instruct'` | cualquier causal LM | Modelo común. |
| `DTYPE` | `torch.bfloat16` | `torch.float32` | Mismo que LXT. Ver abajo. |
| `REEMPLAZO` | `"cero"` | `"eot"` | Mismo baseline que IG: "ausencia" = vector cero. |
| `LOO_BATCH` | 4 | 1–8 | Oclusiones por forward. Más rápido cuanto más alto, pero usa más memoria. |
| `N_GEN` | 20 | | Tokens de la respuesta que se imprimen (solo informativo). |

### Por qué bfloat16, y qué implica

LOO es la **resta de dos forwards casi iguales**, y la mayoría de los tokens cambian el logit muy poco. En bf16
un número cercano a 25 solo se puede representar en pasos de **0.125**, así que todo LOO_i es múltiplo de
0.125 (se ve en la salida: +14.875, +14.688, …). Medido contra fp32 con este modelo y prompt:

| | bf16 | fp32 |
|---|---|---|
| Tokens con LOO = 0 exacto | 143 de 414 | 0 |
| Valores distintos | 27 | 413 |
| Tokens visibles en el heatmap (\|r\| > 0.05) que quedan en 0 en bf16 | 0 de 38 | — |
| Top-20 en común | 18 / 20 | — |
| BOS | **+10.8** | **−0.86** |
| Tiempo | ~85 s | ~270 s |

**Se eligió bf16** porque explica el mismo modelo numérico que LXT: en fp32 el logit ya es otro, 25.95 contra
25.125. Además, los tokens que bf16 no resuelve están todos por debajo de lo visible en el heatmap.

**Usar fp32** (`DTYPE = torch.float32`) cuando se necesiten valores finos: el ranking completo, tokens poco
relevantes o correlaciones entre métodos sobre todos los tokens.

### Por qué reemplazo cero

Es el mismo baseline que IG, así que ambos métodos miden "qué pasa si este token no aporta nada". Llama no
tiene token de padding, así que no hay un "token neutro" natural. `"eot"` usa el embedding de `<|eot_id|>`,
que es un token real con significado (fin de turno).

### Limitaciones

- **Resolución de 0.125 en bf16** (depende de la magnitud del logit: entre 16 y 32 el paso es 0.125, entre 32
  y 64 es 0.25).
- **El BOS no es confiable:** cambia de +10.8 a −0.86 entre bf16 y fp32. Como entra en la normalización, en bf16
  es el 4.º token más rojo.
- **Ignora interacciones** entre tokens (ver "No es aditivo").
- **El vector cero está fuera de distribución:** ningún token real tiene embedding cero. Parte del efecto puede
  deberse a eso y no a la "ausencia" del token.
- **Costo:** T + 1 forwards; crece linealmente con el largo del prompt.

## Cómo cambiar de LLM

Igual que IG: sirve cualquier causal LM que acepte `inputs_embeds` y `logits_to_keep` (en transformers 4.52:
Llama, Qwen2, Qwen3, Gemma3; GPT-2 no, y ahí hay que quitar `logits_to_keep=1` de la línea 114).

```python
# línea 46: el módulo de la arquitectura
from transformers.models.qwen2 import modeling_qwen2

# línea 49: el modelo
path = 'Qwen/Qwen2.5-1.5B-Instruct'

# línea 62: la clase
model = modeling_qwen2.Qwen2ForCausalLM.from_pretrained(path, torch_dtype=DTYPE).to(device)
```

Alternativa genérica: `AutoModelForCausalLM.from_pretrained(path, torch_dtype=DTYPE)`.

A revisar después del cambio:
- **dtype:** la resolución en bf16 depende del logit del nuevo modelo. Conviene correr una vez en fp32 y comparar.
- **`REEMPLAZO = "eot"`** usa `tokenizer.eos_token_id`; en Qwen2.5 es `<|im_end|>`, no `<|eot_id|>`.
- **BOS:** Qwen2.5 no antepone BOS; Llama y Gemma sí. La página sin BOS siempre quita el primer token: con un modelo sin BOS quitaría una palabra del texto (el script imprime un aviso).
- **Memoria:** con `LOO_BATCH = 4` se procesan 4 copias del prompt a la vez; si falta memoria, bajarlo.
