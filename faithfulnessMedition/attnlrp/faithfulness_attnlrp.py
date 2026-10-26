"""
Faithfulness de AttnLRP (LXT, implementación eficiente) · Llama-3.2-1B-Instruct · SST-2 4-shot.

Protocolo de Achtibat et al. (ICML 2024):
  §4.1 (p. 7)      perturbación de entrada como medida de faithfulness
  Tabla 1 (p. 8)   ΔA^F, área entre curvas LeRF y MoRF (Blücher et al., 2024); logit sin softmax
  Ap. B.1 (p. 21)  bf16; mismo conjunto fijo de muestras para todos los métodos
  Ap. B.1 (p. 22)  backward de LRP iniciado con el valor del logit
  Ap. B.2 (p. 23)  baseline 0 sobre el embedding completo de cada token; muestras con NaN se descartan

Notación de los comentarios:
  T = tokens del prompt completo · N = tokens de la frase evaluada (los perturbables)
  d = 2048 (dimensión del embedding) · V = 128256 (tamaño del vocabulario)
"""
import math, sys                       # math.isnan para descartar muestras; sys para modificar la ruta de imports
from pathlib import Path               # rutas relativas a este archivo (funciona desde cualquier carpeta)
import torch
from datasets import load_dataset      # descarga/lee SST-2 desde el Hub de Hugging Face (con caché local)
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama   # el MÓDULO de Llama: es lo que LXT parchea
from lxt.efficient import monkey_patch

# Añade la carpeta padre (faithfulnessMedition/) a la ruta de búsqueda de Python,
# para poder importar faithfulness.py, que está un nivel arriba de este script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from faithfulness import delta_A       # la métrica: órdenes MoRF/LeRF, curvas y ΔA (compartida por todos los métodos)

# Reemplaza capas de Llama (RMSNorm, MLP, atención, dropout) por versiones con las reglas de AttnLRP.
# Solo cambia el BACKWARD: el forward da los mismos números, así que f y las curvas no se ven afectadas.
# Debe ir ANTES de cargar el modelo, para que el modelo se construya con las clases ya parcheadas.
monkey_patch(modeling_llama)

PATH = "meta-llama/Llama-3.2-1B-Instruct"                  # modelo (ya está en la caché de HF)
# Plantilla 4-shot con el hueco "{sentence}". rstrip() quita un posible salto de línea final
# que agregan los editores: el prompt debe terminar exactamente en "Sentiment:".
TEMPLATE = (Path(__file__).parent / "prompt_4shot.txt").read_text().rstrip()
LABELS = [" negative", " positive"]    # respuestas posibles; con espacio inicial porque siguen a "Sentiment:"
N_SAMPLES = 20                         # frases a evaluar (máx. 872 = validación completa; el paper usó 4000, p. 21)

# Carga el modelo en bf16 (como el paper, Ap. B.1) directamente en la GPU del Mac (MPS).
model = modeling_llama.LlamaForCausalLM.from_pretrained(PATH, torch_dtype=torch.bfloat16, device_map="mps")
# eval(): desactiva dropout. requires_grad_(False): los pesos no acumulan gradiente
# (solo nos interesa el gradiente respecto a la ENTRADA), ahorra memoria.
model.eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(PATH)
# Convierte cada etiqueta a ids de token, sin BOS: " negative" -> [id], " positive" -> [id]
label_ids = [tok.encode(w, add_special_tokens=False) for w in LABELS]
# f tiene que ser UN logit: si una etiqueta se partiera en varios tokens, no habría un único logit que explicar
assert all(len(t) == 1 for t in label_ids), "cada etiqueta debe ser un único token"
label_ids = [t[0] for t in label_ids]  # [[id_neg], [id_pos]] -> [id_neg, id_pos]

torch.manual_seed(0)                   # fija la semilla de la atribución Random (reproducible)
res = {"AttnLRP": [], "Random": []}    # aquí se acumula un resultado por frase y por método

# Recorre las primeras N_SAMPLES frases de la validación de SST-2 (cada ex = {"sentence", "label", "idx"})
for ex in load_dataset("stanfordnlp/sst2", split="validation").select(range(N_SAMPLES)):

    # ---------- 1. Construir el prompt ----------
    s = ex["sentence"].strip()                         # la frase a clasificar, sin el espacio final de SST-2
    prompt = TEMPLATE.replace("{sentence}", s)         # 4 demos + "Review: <frase>\nSentiment:"
    # Tokeniza (añade BOS). offset_mapping = para cada token, su rango de caracteres (inicio, fin) en el prompt
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True)

    # ---------- 2. Ubicar los tokens perturbables (solo la frase) ----------
    # [a, b) = rango de caracteres de la frase dentro del prompt. rindex = última aparición,
    # para no confundirla con una demo si coincidieran.
    a = prompt.rindex(s); b = a + len(s)
    # Un token es perturbable si su rango (o0, o1) se solapa con [a, b).
    # Demos, "Review:", "Sentiment:" y BOS quedan fuera: nunca se ponen a cero.
    positions = torch.tensor([i for i, (o0, o1) in enumerate(enc.offset_mapping[0].tolist()) if o0 < b and o1 > a],
                             device=model.device)      # (N,) índices dentro del prompt

    # ---------- 3. Atribución AttnLRP ----------
    # Embeddings de entrada (1, T, d). Se calculan aparte para poder (a) pedir su gradiente
    # y (b) más tarde poner a cero filas concretas en la perturbación.
    # requires_grad_() los marca como la "hoja" respecto a la que se derivará.
    embeds = model.get_input_embeddings()(enc.input_ids.to(model.device)).requires_grad_()

    # Forward. logits_to_keep=1: solo calcula los logits de la ÚLTIMA posición (ahorra memoria: V es enorme).
    # .logits es (1, 1, V); [0, -1] -> (V,) = logits del token que seguiría a "Sentiment:"
    logits = model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1).logits[0, -1]
    # Clase predicha j: de las dos etiquetas, la de mayor logit. Se fija aquí, sobre la entrada ORIGINAL,
    # y se mantiene en todas las entradas perturbadas.
    j = label_ids[logits[label_ids].argmax().item()]
    # Backward desde f(x) = logit_j (sin softmax, p. 8). Gracias al monkey_patch, el "gradiente"
    # que llega a embeds sigue las reglas de AttnLRP. Con LXT eficiente se siembra con 1 (no con el logit):
    # la relevancia ya sale como gradiente × entrada, que equivale a iniciar LRP con el logit (p. 22).
    logits[j].backward()
    # Relevancia por token (Eq. 31, p. 23): R_i = Σ_d e_{i,d} · ∂f/∂e_{i,d}
    # embeds * grad -> (1, T, d); .float() para sumar en fp32; .sum(-1) suma las d dimensiones -> (1, T); [0] -> (T,)
    R = (embeds * embeds.grad).float().sum(-1)[0]
    embeds = embeds.detach()           # desde aquí solo forwards: se corta el grafo de gradiente

    # ---------- 4. Medición de fidelidad ----------
    # f recibe un LOTE de entradas perturbadas (B, T, d) y devuelve (B,): el logit de la MISMA clase j
    # en la última posición. Es la misma f que se atribuyó: así se mide lo que se explicó.
    f = lambda x: model(inputs_embeds=x, use_cache=False, logits_to_keep=1).logits[:, -1, j].float()
    # Se mide AttnLRP y un control Random (ruido normal por token, misma forma que R).
    # Random sirve para validar la métrica: su ΔA esperado es 0.
    for name, rel in (("AttnLRP", R), ("Random", torch.randn_like(R))):
        # delta_A ordena positions por rel (MoRF y su inverso LeRF), arma las curvas poniendo a cero
        # 0, 1, ..., N-1 tokens, y devuelve A_MoRF, A_LeRF, dA = A_LeRF - A_MoRF y las curvas.
        out = delta_A(f, embeds, rel, positions)
        if not math.isnan(out["dA"]):  # el paper descarta las muestras que dan NaN (p. 23)
            res[name].append(out)

# ---------- 5. Resumen sobre todas las frases ----------
for name, rows in res.items():
    # Tabla (n, 3): una fila por frase con [A_MoRF, A_LeRF, dA]
    t = torch.tensor([[o["A_MoRF"], o["A_LeRF"], o["dA"]] for o in rows])
    # Media por columna y error estándar de la media = desviación estándar / √n (el "±" de la Tabla 1)
    m, sem = t.mean(0), t.std(0) / len(t) ** 0.5
    print(f"{name:8s} ΔA^F = {m[2]:.2f} ± {sem[2]:.2f} | A^F_MoRF = {m[0]:.2f} | A^F_LeRF = {m[1]:.2f} | n = {len(t)}")
# Guarda todo (incluidas las curvas de cada frase) junto a este script, para analizarlo después
torch.save(res, Path(__file__).parent / "faithfulness_attnlrp.pt")