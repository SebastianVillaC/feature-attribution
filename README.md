# faMethods: atribución de características en LLMs

Implementación y comparación de métodos de **atribución de características** (*feature attribution*) sobre
modelos de lenguaje grandes: qué tokens de la entrada sustentan la predicción del modelo. El repositorio incluye
tres métodos de atribución, una medición de **fidelidad** que los evalúa por perturbación de la entrada y
dos modelos ajustados por fine-tuning sobre los que se aplica esa medición.

La base del proyecto es el artículo de AttnLRP (Achtibat et al., ICML 2024). Los tres métodos y el protocolo
de fidelidad siguen la configuración de ese artículo; cada desviación está documentada en el README de su carpeta.

## Contenido

| Carpeta | Contenido | Documentación |
|---|---|---|
| `attribution/` | Los tres métodos de atribución de tokens, que generan el heatmap de relevancia sobre el texto | [README](attribution/README.md) |
| `faithfulness/` | Evaluación de los métodos: fidelidad de las atribuciones por perturbación de la entrada | [README](faithfulness/README.md) |
| `finetuning/` | Modelos clasificadores sobre SST-2 (cabeza lineal y LoRA) sobre los que se mide la fidelidad | [README](finetuning/README.md) |
| `docs/` | Notas técnicas comunes y glosario | [Notas técnicas](docs/notas-tecnicas.md) · [Glosario](docs/glosario.md) |

## Estructura

```
faMethods/
├── attribution/                # métodos de atribución de tokens
│   ├── attnlrp/                # AttnLRP, implementado con la librería LXT
│   │   ├── lxt_llama.py
│   │   ├── analyze_relevance.py
│   │   └── dementia/           # prueba sobre una nota clínica sintética (1B y 3B)
│   ├── ig/                     # Integrated Gradients, implementado con zennit
│   │   └── ig_llama.py
│   └── gradattnroll/           # Grad×AttnRoll, implementación propia
│       └── gradattnroll_llama.py
├── faithfulness/               # evaluación de los métodos de atribución
│   ├── faithfulness.py         # métrica compartida por todos los métodos
│   └── attnlrp/                # fidelidad de AttnLRP sobre el modelo base y los ajustados
├── finetuning/                 # modelos sobre los que se mide la fidelidad
│   ├── cabeza_lineal/ft_cabeza_lineal.py
│   ├── lora/ft_lora.py
│   └── requirements.txt        # entorno con CUDA usado para el ajuste fino
├── docs/
│   ├── notas-tecnicas.md
│   └── glosario.md
├── requirements.txt            # entorno de los métodos de atribución
└── mise.toml                   # versión de Python (3.11)
```

Cada script de atribución deja sus salidas (PDF del heatmap) junto a él. Los modelos ajustados se guardan en
`finetuning/modelos/`, que no se versiona por su tamaño.

## Instalación

1. Python 3.11 (definido en `mise.toml`) y un entorno virtual en la raíz:
   ```bash
   python -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
   Para el ajuste fino en una GPU NVIDIA se usa `finetuning/requirements.txt`.
2. Acceso a Llama 3.2: el modelo `meta-llama/Llama-3.2-1B-Instruct` tiene acceso restringido en Hugging Face.
   Hay que aceptar su licencia en la página del modelo y autenticarse con la CLI de Hugging Face o con la
   variable `HF_TOKEN` en un archivo `.env` (excluido de git).
3. `xelatex` (TeX Live) para generar los heatmaps en PDF.

## Uso

Los scripts calculan sus rutas a partir de su propia ubicación, así que se pueden ejecutar desde la raíz.

Métodos de atribución (cada uno genera un PDF de tres páginas: heatmap completo, sin BOS y solo contexto):

```bash
venv/bin/python attribution/attnlrp/lxt_llama.py
venv/bin/python attribution/ig/ig_llama.py
venv/bin/python attribution/gradattnroll/gradattnroll_llama.py
```

Ajuste fino y medición de fidelidad:

```bash
venv/bin/python finetuning/cabeza_lineal/ft_cabeza_lineal.py
venv/bin/python finetuning/lora/ft_lora.py
venv/bin/python faithfulness/attnlrp/faithfulness_attnlrp.py              # modelo base, 4-shot
venv/bin/python faithfulness/attnlrp/faithfulness_attnlrp_cabezaLineal.py  # requiere la cabeza lineal
venv/bin/python faithfulness/attnlrp/faithfulness_attnlrp_loraR16.py       # requiere el modelo LoRA
```

## Condiciones comunes

Los tres métodos de atribución corren en las mismas condiciones (modelo, dtype, prompt, token explicado,
normalización y formato del heatmap), de modo que la única diferencia entre sus resultados sea el método. El
detalle de cada decisión, el tratamiento del token BOS y la elección de bf16 están en
[docs/notas-tecnicas.md](docs/notas-tecnicas.md).

## Referencias

- Achtibat, R. et al. (2024). AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers.
  ICML 2024. [arXiv:2402.05602](https://arxiv.org/abs/2402.05602)
- Sundararajan, M., Taly, A. y Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML 2017.
  [arXiv:1703.01365](https://arxiv.org/abs/1703.01365)
- Chefer, H., Gur, S. y Wolf, L. (2021). Generic Attention-model Explainability for Interpreting Bi-Modal and
  Encoder-Decoder Transformers. ICCV 2021. [arXiv:2103.15679](https://arxiv.org/abs/2103.15679)
- Abnar, S. y Zuidema, W. (2020). Quantifying Attention Flow in Transformers. ACL 2020.
  [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
- Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Blücher, S., Vielhaben, J. y Strodthoff, N. (2024). Decoupling Pixel Flipping and Occlusion Strategy for
  Consistent XAI Benchmarks. Transactions on Machine Learning Research.
- Samek, W. et al. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned. IEEE
  Transactions on Neural Networks and Learning Systems. [arXiv:1509.06321](https://arxiv.org/abs/1509.06321)
- Socher, R. et al. (2013). Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.
  EMNLP 2013. Conjunto SST-2: [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2)

Software: [LXT](https://github.com/rachtibat/LRP-eXplains-Transformers) ·
[zennit](https://github.com/chr5tphr/zennit) ·
[Transformer-MM-Explainability](https://github.com/hila-chefer/Transformer-MM-Explainability) ·
[Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)

Los artículos no se incluyen en el repositorio; se consultan en los enlaces anteriores.

## Aviso sobre LRP

LXT se distribuye con licencia BSD-3, pero según su repositorio LRP es una tecnología patentada que solo puede
usarse sin costo con fines personales y científicos.
