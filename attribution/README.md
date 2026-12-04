# Métodos de atribución

Tres métodos que asignan a cada token del prompt una relevancia para la predicción del modelo y la muestran como
un heatmap sobre el texto. Los tres corren en las mismas condiciones (modelo, dtype, prompt, token explicado y
normalización), de modo que la única diferencia entre sus heatmaps sea el método. Esas condiciones están en las
[notas técnicas](../docs/notas-tecnicas.md).

| Carpeta | Método | Implementación | Script | Costo por explicación |
|---|---|---|---|---|
| [`attnlrp/`](attnlrp/README.md) | AttnLRP (Layer-wise Relevance Propagation para transformers) | Librería LXT de los autores del método | `lxt_llama.py` | 1 forward + 1 backward modificado |
| [`ig/`](ig/README.md) | Integrated Gradients | Librería zennit | `ig_llama.py` | `N_ITER` forwards + backwards |
| [`gradattnroll/`](gradattnroll/README.md) | Grad×AttnRoll (gradient-weighted attention rollout) | Propia, a partir del código de Chefer et al. | `gradattnroll_llama.py` | 1 forward + 1 backward, con atención eager |

AttnLRP es la referencia del proyecto. Los tres métodos son los que compara el artículo de AttnLRP (Achtibat et
al., ICML 2024); leave-one-out se probó y se descartó porque el artículo no lo usa.

Cada script genera un PDF de tres páginas junto a él: heatmap completo, sin el token BOS y solo el contexto.
La fidelidad de las atribuciones se mide en [faithfulness](../faithfulness/README.md).
