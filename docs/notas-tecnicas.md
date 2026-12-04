# Notas técnicas

Decisiones comunes a los tres métodos de atribución ([AttnLRP](../attribution/attnlrp/README.md), [Integrated Gradients](../attribution/ig/README.md) y [Grad×AttnRoll](../attribution/gradattnroll/README.md)), para que la única diferencia entre sus heatmaps sea el método. Los términos están explicados en el [glosario](glosario.md).

## Condiciones comunes a los tres métodos

| Condición | Valor | Por qué |
|---|---|---|
| Modelo | `meta-llama/Llama-3.2-1B-Instruct` | El que ya usaba el script de LXT; cabe holgado en 16 GB. |
| dtype | `torch.bfloat16` | El del paper y el de LXT. Ver [bf16 vs fp32](#bfloat16-vs-float32). |
| Prompt | El del quickstart del paper de AttnLRP (Monte Everest, 414 tokens) | Reproducir el ejemplo del paper. |
| Token explicado | El de mayor logit en la última posición (`'320'`, logit 25.125; 25.875 en Grad×AttnRoll, ver [bf16](#bfloat16-vs-float32)) | Igual que el paper. |
| Qué se explica | El **logit** del token, sin softmax | Igual que el paper; la softmax mezclaría a los demás tokens. |
| Relevancia por token | Suma sobre las H dimensiones del embedding (LXT, IG); Grad×AttnRoll toma la fila de la última posición del rollout | Un número por token. |
| Precisión de la suma | `.float()` antes de sumar (en Grad×AttnRoll, antes de promediar cabezas y del rollout) | Sumar 2048 valores en bf16 pierde precisión. |
| Normalización | `relevance / relevance.abs().max()`, BOS incluido | Igual que el paper: rango [-1, 1] para el heatmap. **Excepción:** Grad×AttnRoll no tiene negativos y normaliza a [0, 1] sin el último token, cuyo término identidad (≥ 1) dominaría la escala. |
| Heatmap | `lxt.utils.pdf_heatmap` + `clean_tokens`, backend `xelatex` | Mismo formato visual para los tres; rojo = positivo, azul = negativo (Grad×AttnRoll solo rojo). |
| Dispositivo | MPS (Mac). LXT lo fija con `device_map='mps'`; IG y Grad×AttnRoll detectan cuda → mps → cpu | Resultados equivalentes. |
| Atención | La de cada script por defecto (SDPA en IG, la parcheada por lxt en LXT); **eager** en Grad×AttnRoll | Grad×AttnRoll necesita los pesos de atención, que SDPA no devuelve. |
| Gradientes de los parámetros | Desactivados (`requires_grad = False`) | Solo interesan los gradientes respecto a la entrada; ahorra memoria. |

### El prompt

```python
prompt = """\
Context: Mount Everest attracts ... on 25 May 1960. \
Question: How high did they climb in 1922? According to the text, the 1922 expedition reached 8,"""
```

Los `\` al final de línea son **continuación de línea** de Python: el texto queda en una sola línea, sin saltos.
Una versión anterior tenía el contexto partido en 15 líneas (423 tokens) y otra tenía `\\` (un backslash
literal en el texto). Las dos producen tokens distintos, así que los heatmaps no se podían comparar token a token.
Hoy el prompt es idéntico, carácter por carácter, en los tres scripts.

### bfloat16 vs float32

Ambos formatos usan 32 o 16 bits para guardar un número con signo, exponente y mantisa:

| | bits | exponente | mantisa | dígitos decimales útiles | paso entre números cerca de 25 |
|---|---|---|---|---|---|
| float32 | 32 | 8 | 23 | ~7 | ~0.000002 |
| bfloat16 | 16 | 8 | 7 | ~2–3 | **0.125** |

bf16 tiene el mismo rango que fp32 (no se desborda), pero mucha menos precisión. A cambio, usa la mitad de
memoria (1B parámetros: ~2.5 GB en bf16 vs ~5 GB en fp32) y es más rápido.

**Por qué elegimos bf16 para los tres:**

1. **Es lo que usa LXT y el paper.** AttnLRP hace un solo backward, y la relevancia se pasa a fp32 antes de sumar;
   bf16 no le afecta de forma apreciable.
2. **Explica el mismo modelo numérico.** El modelo en bf16 y en fp32 no son exactamente la misma función:
   el logit de `'320'` es 25.125 en bf16 y 25.946 en fp32. Si LXT explica el modelo bf16, los demás deben
   explicar ese mismo modelo. Grad×AttnRoll no lo logra del todo: en bf16 la atención eager da 25.875, no 25.125
   (en fp32 eager y SDPA coinciden). El token explicado es el mismo.
3. **Se midió el efecto en cada método** (detalles en el README de cada carpeta):
   - IG: bf16 vs fp32 cambia poco el ranking de tokens; pesa mucho más el número de pasos `N_ITER`.
   - Grad×AttnRoll: bf16 vs fp32 da prácticamente lo mismo (Spearman 0.9999, top-20 idéntico).

**Cuándo usar fp32:** si se necesitan valores finos (rankings completos, tokens poco relevantes) o si
alguna operación falla en bf16. En cada script basta con cambiar `DTYPE` (o `torch_dtype` en LXT).
En un Mac de 16 GB, fp32 limita el tamaño del modelo: 3B parámetros en fp32 son ~13 GB.

### El token BOS

Llama antepone `<|begin_of_text|>` a todo prompt (`add_special_tokens=True`). Los modelos concentran mucha
atención en ese primer token ("attention sink"), y su relevancia es poco confiable en LXT e IG:
en IG cambia de signo según `N_ITER`. En Grad×AttnRoll es
estable, pero es el 2.º token más rojo (0.74): el rollout sigue la atención, y el BOS recibe mucha.
Como la normalización incluye el BOS, si su valor es grande apaga el color del resto del texto.
Por eso cada PDF tiene una segunda página sin el BOS: quita el primer token y vuelve a normalizar con el
resto (`r[1:] / r[1:].abs().max()`), como `examples/quantized_qwen3.py` de LXT y `attribution/attnlrp/dementia/quickStart_dementia_min.py`.
Se usa `abs().max()` y no `.max()` (como en el ejemplo de LXT) porque hay relevancia negativa. Es solo visualización:
el BOS sigue en el forward y en la relevancia, y el heatmap completo no cambia. Con este prompt el BOS no es el
token de mayor |relevancia| en ningún método (lo es `320`, o `Context` en IG), así que la página sin BOS casi no
cambia los colores; sirve en prompts donde el BOS sí fija el máximo. Si el primer token no es el BOS (p. ej.
Qwen2.5, que no lo antepone), el script imprime un aviso y lo quita igual.

La tercera página muestra solo el texto del contexto, sin el BOS y sin
" Question: …", normalizado con esos tokens. El corte se calcula con `prompt.split(" Question:")`, como en
`attribution/attnlrp/dementia/quickStart_dementia_min.py`, y es propio de este prompt: con otro prompt hay que cambiarlo.
Todos los tokens del contexto conservan su color, también `320`. Como `320` es el token más relevante del
contexto en LXT y Grad×AttnRoll (en LXT, 2.78 frente a 1.50 del más fuerte de la pregunta y 1.29 del BOS),
el resto del texto sigue viéndose pálido en esos métodos.

## Cambiar de modelo (resumen)

En los tres scripts hay que cambiar el **import del módulo de la arquitectura**, la **clase del modelo** y el
**`path`**. Lo que importa es la *arquitectura*, no el nombre: SmolLM2 es `llama`, Qwen2.5 es `qwen2`.
Se puede ver en `AutoConfig.from_pretrained(path).model_type`.

| | Restricción principal |
|---|---|
| LXT | Solo arquitecturas con reglas en lxt 2.1: `llama`, `qwen2`, `qwen3`, `gemma3`, `bert`, `gpt2`. Otra arquitectura requiere escribir un `patch_map`. |
| IG | Cualquier causal LM de transformers que acepte `inputs_embeds` y `logits_to_keep` (GPT-2 no lo acepta). Hay que revisar el `assert` de `attention_dropout` y volver a elegir `N_ITER`. |
| Grad×AttnRoll | Como IG (`inputs_embeds`, `logits_to_keep`, `assert` de `attention_dropout`), y además el modelo debe soportar `attn_implementation="eager"` y `output_attentions=True`. La memoria crece con T². Para modelos de arquitectura `llama` basta con la variable de entorno `MODEL`. |

Los pasos concretos están en el README de cada carpeta: [AttnLRP](../attribution/attnlrp/README.md), [IG](../attribution/ig/README.md) y [Grad×AttnRoll](../attribution/gradattnroll/README.md). Después de cambiar de modelo, las mediciones de este
proyecto (N_ITER = 50, bf16 en Grad×AttnRoll) dejan de valer: hay que revisar la completeness de IG y
comparar Grad×AttnRoll en bf16 contra fp32.
