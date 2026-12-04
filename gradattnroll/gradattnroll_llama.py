"""
Grad×AttnRoll (gradient-weighted attention rollout) sobre Llama-3.2-1B-Instruct, en las mismas condiciones
que attnlrp/lxt_llama.py e ig/ig_llama.py: mismo modelo, mismo dtype (bf16), mismo prompt;
se explica el logit máximo en la última posición y se obtiene la relevancia por token de entrada.

Método: Chefer, Gur & Wolf (ICCV 2021a), tal como lo describe y evalúa el paper de AttnLRP
(Achtibat et al., ICML 2024, App. A.1.4 y B.3). En LLaMa 2-7b obtuvo ΔA = 1.61 (IMDB) y 9.79 (Wikipedia),
el mejor método no-LRP de la Tabla 1. El cálculo sigue el código oficial de Chefer
(github.com/hila-chefer/Transformer-MM-Explainability, lxmert/lxmert/src/ExplanationGenerator.py):
avg_heads = (grad * cam).clamp(min=0).mean(heads); R = eye; R += cam @ R; objetivo = logit (sin softmax).

Por capa l, con A_l (h × T × T) los pesos de atención tras la softmax y ∇A_l = ∂f/∂A_l:

    Ā_l = E_h[ (∇A_l ⊙ A_l)^+ ]            media sobre cabezas de la parte positiva (T × T)
    R_0 = I,    R_l = (I + Ā_l) · R_{l−1} = R_{l−1} + Ā_l · R_{l−1}     (ec. 23 del paper)

  - Filas de R: tokens de salida (queries); columnas: tokens de entrada (keys).
  - La relevancia de cada token de entrada para la predicción es la fila de la última posición: R_L[T−1, :].
  - La I modela la conexión residual. Por eso R_L[T−1, T−1] ≥ 1 siempre: el token explicado recibe su propio
    término identidad. El heatmap se normaliza sin esa posición y su valor se imprime aparte.
  - f: logit del token predicho, sin softmax; el backward se inicia con 1 (App. B.1 del paper).
  - Umbral de descarte dt (Gildenblat): valores de Ā por encima del cuantil dt se ponen a 0. Para LLMs el
    paper no vio efecto y usó dt = 1 (no se descarta nada), que es el valor por defecto aquí.
  - Solo atribuye positivamente: no hay relevancia negativa (limitación señalada por el paper, §2.2).

Requiere los pesos de atención explícitos: attn_implementation="eager" (sin SDPA/FlashAttention), igual que
en el benchmark del paper (App. B.8). Coste: 1 forward + 1 backward, como LXT.

dtype: bf16, como LXT e IG. Medido con este modelo y prompt (414 tokens, MPS), contra fp32:
  - Spearman 0.9999 sobre los tokens de contexto, top-20 idéntico, diferencia máxima en el heatmap 0.003.
  - En bf16 la atención eager no da el mismo logit que SDPA: 25.875 contra 25.125 (el de LXT e IG).
    En fp32 las dos coinciden (25.946). El token explicado es el mismo ('320').

Salidas:
  - en consola: respuesta del modelo (greedy), top-5 del siguiente token y tokens más relevantes;
  - gradattnroll_heatmap.pdf: heatmap con lxt.utils.pdf_heatmap (requiere xelatex), en la carpeta del script.
"""
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # evita el aviso de tokenizers al llamar a xelatex
HERE = Path(__file__).resolve().parent                    # las salidas se guardan junto al script

import torch
from transformers import AutoTokenizer, GenerationConfig
from transformers.models.llama import modeling_llama
from lxt.utils import pdf_heatmap, clean_tokens
from pypdf import PdfWriter

# --- configuración ---------------------------------------------------------------------------------
path = os.environ.get("MODEL", "meta-llama/Llama-3.2-1B-Instruct")
DTYPE = torch.bfloat16    # mismo dtype que attnlrp/lxt_llama.py
DISCARD = 1.0             # umbral de descarte dt; 1.0 = no se descarta nada (valor del paper para LLMs)
N_GEN = 20                # tokens de la respuesta que se muestran

prompt = """Context: Mount Everest attracts many climbers, including highly experienced mountaineers. There are two main climbing routes, one approaching the summit from the southeast in Nepal (known as the standard route) and the other from the north in Tibet. While not posing substantial technical climbing challenges on the standard route, Everest presents dangers such as altitude sickness, weather, and wind, as well as hazards from avalanches and the Khumbu Icefall. As of November 2022, 310 people have died on Everest. Over 200 bodies remain on the mountain and have not been removed due to the dangerous conditions. The first recorded efforts to reach Everest's summit were made by British mountaineers. As Nepal did not allow foreigners to enter the country at the time, the British made several attempts on the north ridge route from the Tibetan side. After the first reconnaissance expedition by the British in 1921 reached 7,000 m (22,970 ft) on the North Col, the 1922 expedition pushed the north ridge route up to 8,320 m (27,300 ft), marking the first time a human had climbed above 8,000 m (26,247 ft). The 1924 expedition resulted in one of the greatest mysteries on Everest to this day: George Mallory and Andrew Irvine made a final summit attempt on 8 June but never returned, sparking debate as to whether they were the first to reach the top. Tenzing Norgay and Edmund Hillary made the first documented ascent of Everest in 1953, using the southeast ridge route. Norgay had reached 8,595 m (28,199 ft) the previous year as a member of the 1952 Swiss expedition. The Chinese mountaineering team of Wang Fuzhou, Gonpo, and Qu Yinhua made the first reported ascent of the peak from the north ridge on 25 May 1960. \
Question: How high did they climb in 1922? According to the text, the 1922 expedition reached 8,"""

# --- modelo (igual que attnlrp/lxt_llama.py, sin monkey_patch; atención eager para obtener A) ------------
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = modeling_llama.LlamaForCausalLM.from_pretrained(path, torch_dtype=DTYPE,
                                                        attn_implementation="eager").to(device)
tokenizer = AutoTokenizer.from_pretrained(path)

# deactive gradients on parameters to save memory
for param in model.parameters():
    param.requires_grad = False

input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
input_embeds = model.get_input_embeddings()(input_ids).detach()

# --- salida del modelo -----------------------------------------------------------------------------
model.eval()
with torch.no_grad():
    logits = model(inputs_embeds=input_embeds, use_cache=False).logits[0, -1].float()
    probs = logits.softmax(-1)
    # greedy con una configuración limpia: el generation_config de Llama trae valores de muestreo
    gen = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                         generation_config=GenerationConfig(max_new_tokens=N_GEN, do_sample=False,
                                                            eos_token_id=model.generation_config.eos_token_id,
                                                            pad_token_id=tokenizer.eos_token_id))
max_logit, max_index = torch.max(logits, dim=-1)       # token que se explica: el predicho
target = max_index.item()

print("\nRespuesta del modelo (greedy):", repr(tokenizer.decode(gen[0, input_ids.shape[1]:])))
print("Top-5 del siguiente token:")
for p, i in zip(*probs.topk(5)):
    print(f"   {tokenizer.decode([i.item()])!r:14s} p={p.item():.3f}  logit={logits[i].item():.3f}")
print(f"Se explica el token {tokenizer.decode([target])!r} (logit {max_logit.item():.3f})")
respuesta = tokenizer.decode(gen[0, input_ids.shape[1]:])


def liberar():
    """Devuelve al sistema la memoria que el asignador de PyTorch retiene (MPS/CUDA)."""
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


del logits, probs, gen
liberar()

# optional gradient checkpointing to save memory (como en attnlrp/lxt_llama.py). HF solo lo aplica en
# train(); Llama 3.2 tiene attention_dropout = 0, así que train() no cambia el forward ni los pesos A.
assert model.config.attention_dropout == 0.0
model.train()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

# --- Grad×AttnRoll ---------------------------------------------------------------------------------
t0 = time.time()
# requires_grad en la entrada: con los parámetros congelados y checkpointing, es lo que mantiene a las
# matrices de atención dentro del grafo. El gradiente respecto a la entrada no se usa.
x = input_embeds.clone().requires_grad_(True)
out = model(inputs_embeds=x, use_cache=False, output_attentions=True, logits_to_keep=1)
f = out.logits[0, -1, target].float()                  # logit del token predicho (sin softmax)
attentions = out.attentions                            # L tensores (1, h, T, T), tras la softmax
grads = torch.autograd.grad(f, attentions)             # ∂f/∂A_l; backward iniciado con 1

T = input_ids.shape[1]
R = torch.eye(T, device=device, dtype=torch.float32)   # R_0 = I
for A, G in zip(attentions, grads):                    # de la primera capa a la última
    A_bar = (G.float() * A.float()).clamp(min=0).mean(dim=1)[0]   # Ā_l = E_h[(∇A ⊙ A)^+], en fp32
    if DISCARD < 1.0:                                  # descarte de valores atípicos (Gildenblat)
        A_bar = torch.where(A_bar > torch.quantile(A_bar, DISCARD), torch.zeros_like(A_bar), A_bar)
    R = R + A_bar @ R                                  # R_l = (I + Ā_l) · R_{l−1}

relevance = R[-1].detach().cpu()                       # fila del token explicado: relevancia por entrada
del out, attentions, grads, R, x
liberar()

print(f"\nGrad×AttnRoll: capas={model.config.num_hidden_layers}  cabezas={model.config.num_attention_heads}  "
      f"dt={DISCARD}  {time.time() - t0:.1f}s")
tokens_txt = [tokenizer.decode([i]) for i in input_ids[0].tolist()]
print(f"Token explicado {tokens_txt[-1]!r} (término identidad incluido): {relevance[-1].item():.3f}")
contexto = relevance[:-1]
top = torch.argsort(contexto, descending=True)[:10].tolist()
print("Tokens más relevantes:", ", ".join(f"{tokens_txt[i]!r} {contexto[i].item():.4f}" for i in top))
print(f"Primer token {tokens_txt[0]!r}: {relevance[0].item():.4f}")

# normalize relevance to [0, 1] for plotting, sin la posición explicada (su identidad dominaría la escala)
rel_plot = relevance.clone()
rel_plot[-1] = 0.0
rel_plot = rel_plot / rel_plot.max()


# --- heatmap en PDF (como attnlrp/lxt_llama.py), guardado en la carpeta de este script -------------------
# remove special characters from token strings and plot the heatmap
tokens = clean_tokens(tokenizer.convert_ids_to_tokens(input_ids[0]))
# los tres heatmaps se guardan como páginas sueltas y al final se unen en un solo PDF
paginas = [HERE / f"gradattnroll_heatmap_{n}.pdf" for n in ("1_completo", "2_sinBOS", "3_contexto")]
pdf_heatmap(tokens, rel_plot, path=str(paginas[0]), backend="xelatex")   # backend='xelatex' supports more characters

# segundo heatmap sin el primer token (<|begin_of_text|>), que recibe mucha relevancia y apaga el resto
# (como examples/quantized_qwen3.py de LXT). Solo visualización: el BOS sigue en el forward y en la relevancia.
# Aquí .max() basta: Grad×AttnRoll no tiene relevancia negativa.
if input_ids[0, 0].item() != tokenizer.bos_token_id:
    print(f"Aviso: el primer token es {tokens[0]!r}, no el BOS; se quita igual")
rel_sin_bos = rel_plot[1:] / rel_plot[1:].max()
pdf_heatmap(tokens[1:], rel_sin_bos, path=str(paginas[1]), backend="xelatex")

# Tercer heatmap: solo el contexto, sin el BOS ni la pregunta (" Question: …"), normalizado con esos tokens.
# Aquí .max() basta: Grad×AttnRoll no tiene relevancia negativa.
n_ctx = len(tokenizer(prompt.split(" Question:")[0], add_special_tokens=True).input_ids)
rel_ctx = rel_plot[1:n_ctx] / rel_plot[1:n_ctx].max()
pdf_heatmap(tokens[1:n_ctx], rel_ctx, path=str(paginas[2]), backend="xelatex")

# une los tres heatmaps en un solo PDF (pág. 1 completo, 2 sin BOS, 3 solo contexto) y borra los sueltos
writer = PdfWriter()
for p in paginas:
    writer.append(p)
writer.write(HERE / "gradattnroll_heatmap.pdf")
for p in paginas:
    p.unlink()
print(f"-> {HERE / 'gradattnroll_heatmap.pdf'} (3 páginas)")
