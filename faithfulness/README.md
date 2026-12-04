# Medición de fidelidad

Evalúa los métodos de [attribution](../attribution/README.md): mide si una atribución refleja el cómputo real del modelo, perturbando la entrada en el orden que dicta la
atribución. Sigue el protocolo del artículo de AttnLRP (Achtibat et al., 2024, §4.1, Tabla 1, ec. 32 y Ap. B.2),
con la métrica de Blücher et al. (2024).

## Cómo funciona

1. La relevancia se agrega por token y se ordenan los `N` tokens perturbables.
2. **Perturbación acumulativa:** en cada paso `k` se reemplaza por cero el vector de embedding completo de un
   token más. En **MoRF** (*most relevant first*) se empieza por el más relevante; en **LeRF** (*least relevant
   first*), por el menos relevante.
3. En cada paso se registra `f`: el logit de la clase predicha sobre la entrada original, sin softmax.
4. El área de cada curva es su promedio, `A = (1/N) Σ f(x^k)`. La medida de fidelidad es la diferencia de áreas,
   `ΔA = A(LeRF) − A(MoRF)`: más alta significa más fiel.
5. Sobre el conjunto se reporta la media y el error estándar. Las muestras con NaN se descartan.

Como control se mide también una atribución **Random** (ruido normal por token, misma forma que la relevancia),
cuyo valor esperado es cercano a cero. Sirve para validar la métrica.

## Archivos

| Archivo | Qué hace |
|---|---|
| `faithfulness.py` | La métrica, compartida por todos los métodos: `flip_curve` (curva de perturbación) y `delta_A` (órdenes MoRF y LeRF, curvas y diferencia de áreas). No depende del modelo, del conjunto de datos ni del método. |
| `attnlrp/faithfulness_attnlrp.py` | AttnLRP sobre el modelo base, con la plantilla 4-shot de `prompt_4shot.txt` (SST-2). |
| `attnlrp/faithfulness_attnlrp_cabezaLineal.py` | AttnLRP sobre el modelo con cabeza lineal ([finetuning](../finetuning/README.md), ruta A). La entrada es solo la frase y `f` es el logit de la clase en la salida de `score`. |
| `attnlrp/faithfulness_attnlrp_loraR16.py` | AttnLRP sobre el modelo LoRA fusionado ([finetuning](../finetuning/README.md), ruta B). El prompt se reconstruye desde `prompt_config.json` y `f` es el logit del primer token de la etiqueta. |

Los resultados se guardan como `.pt` junto a cada script (excluidos de git).

## Parámetros

| Parámetro | Valor | Nota |
|---|---|---|
| `N_SAMPLES` | 20 | Frases de la validación de SST-2. Máximo 872; el artículo usó 4000. |
| dtype | bf16 | Como el artículo (Ap. B.1). |
| Baseline | cero | Sobre el embedding completo de cada token (Ap. B.2). |
| Semilla | 0 | Fija la atribución Random. |

## Adaptaciones propias

Estas decisiones no vienen del artículo:

- Solo se perturban los tokens de la frase evaluada. Las demostraciones, la plantilla y el BOS quedan fijos.
- En el modelo base, la clase sale del logit de vocabulario con la plantilla 4-shot. En los modelos ajustados sale
  de la cabeza lineal o del primer token de la etiqueta.
- El control Random es ruido normal por token.
- No hay código oficial de esta medición para LLMs, y el de Blücher et al. es específico de imágenes, así que la
  implementación es propia.

`ΔA` está en unidades de logit: no es comparable en valor absoluto entre modelos distintos ni con la Tabla 1 del
artículo. Lo comparable es el orden entre métodos sobre el mismo modelo.

## Fuentes

- Achtibat, R. et al. (2024). AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers.
  ICML 2024. [arXiv:2402.05602](https://arxiv.org/abs/2402.05602)
- Blücher, S., Vielhaben, J. y Strodthoff, N. (2024). Decoupling Pixel Flipping and Occlusion Strategy for
  Consistent XAI Benchmarks. Transactions on Machine Learning Research.
- Samek, W. et al. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned. IEEE
  Transactions on Neural Networks and Learning Systems. [arXiv:1509.06321](https://arxiv.org/abs/1509.06321)
