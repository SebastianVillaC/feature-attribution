# Glosario

Términos que aparecen en los cuatro métodos (LXT, IG, LOO, Grad×AttnRoll), sus README y sus scripts. Los
ejemplos son de este proyecto: Llama-3.2-1B-Instruct con el prompt del Monte Everest.

## El modelo y su entrada

- **Token:** el trozo de texto con el que trabaja el modelo. Puede ser una palabra, parte de una palabra o un
  signo: `8,320` se parte en `8`, `,` y `320`. El prompt del proyecto tiene 414 tokens (T = 414).
- **Tokenizer:** convierte el texto en una lista de números (`input_ids`), uno por token, y viceversa.
- **Vocabulario:** el conjunto de todos los tokens que el modelo conoce (~128 000 en Llama 3).
- **BOS (`<|begin_of_text|>`):** token especial que Llama pone al inicio de todo prompt. Recibe mucha atención
  aunque no aporte información (ver *attention sink*), y por eso su relevancia es poco confiable.
- **Embedding:** el vector de números con el que el modelo representa cada token. En Llama-3.2-1B tiene
  H = 2048 dimensiones. Los métodos atribuyen relevancia a estos vectores (`inputs_embeds`) y no a los
  `input_ids`, porque sobre números enteros no se puede derivar.
- **Capa (layer):** el modelo es una pila de 16 bloques iguales. Cada uno tiene una **atención** y un **MLP**,
  y una **RMSNorm** antes de cada uno.
- **Atención:** la parte de la capa donde cada token toma información de los tokens anteriores. Los **pesos de
  atención** A (una matriz T × T por cabeza) dicen cuánto mira cada token (fila, *query*) a cada otro
  (columna, *key*). Lo que se trae de cada token es su vector *value*.
- **Cabeza (head):** cada capa tiene 32 atenciones en paralelo, cada una con sus propios pesos A.
- **MLP:** la otra mitad de la capa; transforma cada token por separado, sin mirar a los demás.
- **RMSNorm:** normalización que reescala cada vector a un tamaño estándar. Cerca de un embedding casi cero
  amplifica mucho los cambios, y por eso IG necesita más pasos.
- **Conexión residual:** cada capa *suma* su resultado a la entrada en vez de reemplazarla. Por eso la
  información de un token puede llegar a la salida sin pasar por la atención (la I en el rollout).
- **Attention sink:** los modelos aprenden a mandar la atención "sobrante" al primer token (el BOS). Que un
  token reciba mucha atención no significa que sea relevante.

## La salida

- **Forward (pasada hacia adelante):** correr el modelo con una entrada para obtener su salida. Es lo que pasa
  al usarlo normalmente.
- **Logit:** el puntaje, sin normalizar, que el modelo da a cada token del vocabulario como siguiente token.
  Puede ser cualquier número real; más alto = más probable. Aquí el token `'320'` tiene logit 25.125.
- **Softmax:** convierte los logits en probabilidades que suman 1 (`'320'`: p = 0.999). Los métodos explican el
  **logit** y no la probabilidad, porque la probabilidad depende también de los logits de todos los demás tokens.
- **Token explicado / objetivo:** el token cuya predicción se explica: el de mayor logit en la última posición
  del prompt (`'320'`). En el código, `max_logits` o `target`; en las fórmulas, `f`.
- **Greedy:** generar texto eligiendo siempre el token más probable. Los scripts lo usan solo para mostrar la
  respuesta del modelo (`N_GEN` tokens).
- **Top-5:** los 5 tokens con mayor logit en la última posición. Muestra qué otras opciones consideraba el modelo.
- **`logits_to_keep=1`:** pide al modelo calcular los logits solo de la última posición. Ahorra memoria; el
  resultado es el mismo.
- **`use_cache=False` / KV cache:** el cache guarda cálculos de la atención para generar texto más rápido. Al
  atribuir no hace falta, así que se apaga.

## Gradientes

- **Gradiente (∂f/∂x):** cuánto cambia la salida f si se mueve un poco la entrada x. Es una aproximación
  **local**: vale para cambios pequeños.
- **Backward (pasada hacia atrás):** el cálculo que obtiene los gradientes. Recorre el modelo desde la salida
  hacia la entrada y cuesta más o menos lo mismo que un forward. En PyTorch: `f.backward()` o
  `torch.autograd.grad(f, x)`.
- **Iniciar el backward con 1:** el backward empieza con un valor en la salida. Con 1 se obtiene el gradiente
  de f tal cual. LXT con `lxt.efficient` también usa `backward()` simple (ver `LXT/README.md`).
- **`requires_grad`:** marca qué tensores necesitan gradiente. Se desactiva en los **parámetros** (pesos) del
  modelo, porque solo interesa el gradiente respecto a la entrada; así se ahorra memoria.
- **Gradiente × entrada:** multiplicar cada dimensión de la entrada por su gradiente. Es la forma en que LXT
  obtiene la relevancia (con el gradiente modificado por LRP) y la base de IG.
- **`monkey_patch`:** reemplazar, mientras corre el programa, el código de algunas piezas del modelo. LXT lo usa
  para que el backward calcule LRP en vez del gradiente normal. IG, LOO y Grad×AttnRoll no lo usan: necesitan
  el gradiente real o solo el forward.
- **Gradient checkpointing:** durante el forward no guarda todos los resultados intermedios y los recalcula en
  el backward. Usa menos memoria a cambio de más tiempo. Hugging Face solo lo activa con `model.train()`.
- **`model.train()` / `model.eval()`:** modos del modelo. Solo cambian el comportamiento del **dropout**; como
  en Llama-3.2 el dropout es 0 (lo verifica un `assert`), el forward es el mismo en los dos modos.
- **Dropout:** apaga valores al azar durante el entrenamiento. Al explicar debe estar apagado para que el
  resultado sea determinista.

## Atribución

- **Atribución / relevancia:** el número que un método asigna a cada token del prompt según cuánto aportó a la
  predicción. Rojo = a favor, azul = en contra.
- **Relevancia por token:** los métodos producen un valor por dimensión del embedding (2048 por token) y se suman
  para tener un número por token. LOO y Grad×AttnRoll dan directamente un valor por token.
- **Baseline / referencia:** la entrada "sin información" con la que se compara. Aquí es el vector cero. IG
  recorre un camino desde el baseline hasta la entrada real; LOO reemplaza un token por el baseline.
- **Conservación (LRP) / completeness (IG):** la propiedad de que la suma de las relevancias sea igual a lo que
  se explica (el logit, o el logit menos el del baseline). Sirve como diagnóstico: LXT llega a 0.55 del logit,
  IG tiene un error de 0.068.
- **Aditivo:** un método es aditivo si la suma de sus relevancias tiene sentido (LXT, IG). LOO y Grad×AttnRoll no
  lo son: sus valores sirven para ordenar tokens, no para sumarlos.
- **Normalización:** dividir las relevancias por el valor absoluto máximo, para que queden en [−1, 1] y se puedan
  pintar. Grad×AttnRoll usa [0, 1] porque no tiene negativos.
- **Heatmap:** el PDF con el texto del prompt coloreado por relevancia (`lxt.utils.pdf_heatmap`, compilado con
  `xelatex`).
- **Ranking / top-k:** los tokens ordenados por relevancia. Es lo que más se puede comparar entre métodos con
  escalas distintas.
- **Spearman:** correlación entre dos rankings (1 = mismo orden, 0 = sin relación). Se usa para comparar
  configuraciones (bf16 vs fp32, distintos baselines).

## Los métodos

- **LRP / AttnLRP (LXT):** reparte el logit hacia atrás, capa por capa, según cuánto contribuyó cada entrada.
  AttnLRP agrega reglas para la atención. 1 forward + 1 backward.
- **Integrated Gradients (IG):** promedia el gradiente a lo largo de un camino recto desde el baseline hasta la
  entrada, con m = `N_ITER` pasos (suma de Riemann). m forwards + m backwards.
- **Leave-one-out (LOO):** ocluye un token a la vez y mide cuánto baja el logit. Solo forwards: T + 1.
- **Grad×AttnRoll:** encadena las matrices de atención de todas las capas (**rollout**), ponderadas por su
  gradiente. 1 forward + 1 backward.

## Números y hardware

- **dtype:** el formato numérico con que se guardan los pesos y se hacen las cuentas.
- **fp32 (float32):** 32 bits, ~7 dígitos de precisión.
- **bf16 (bfloat16):** 16 bits, mismo rango que fp32 pero solo ~2–3 dígitos. Usa la mitad de memoria. Cerca de
  25 solo puede representar pasos de 0.125. Es el dtype de los cuatro métodos (ver el README principal).
- **`.float()`:** convierte a fp32. Se usa antes de sumar muchos valores, para no perder precisión.
- **SDPA / atención eager:** dos implementaciones de la misma atención. SDPA es más rápida pero no devuelve los
  pesos A; eager sí, y por eso la usa Grad×AttnRoll. En bf16 dan logits algo distintos (25.125 vs 25.875).
- **MPS / CUDA / CPU:** dónde corre el modelo. MPS es la GPU de los Mac (Metal), CUDA la de NVIDIA.
- **Memoria unificada y `liberar()`:** en un Mac, CPU y GPU comparten la memoria. PyTorch guarda memoria
  reservada entre pasos; `liberar()` (`gc.collect()` + `torch.mps.empty_cache()`) se la devuelve al sistema
  sin cambiar el resultado.
