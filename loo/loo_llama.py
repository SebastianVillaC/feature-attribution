"""
Leave-one-out (oclusión de un token) sobre Llama-3.2-1B-Instruct, en las mismas condiciones que
LXT/lxt_llama.py e IG/ig_llama.py: mismo modelo, mismo prompt; se explica el logit máximo en la
última posición y se obtiene la relevancia por token de entrada.

    LOO_i = f(x) − f(x con el embedding del token i reemplazado por b)

  x : embeddings de entrada del prompt (T tokens × H dims)
  b : embedding de reemplazo; por defecto el vector cero (el mismo baseline que IG)
  f : logit del token predicho en la última posición (sin softmax, como en LXT)

LOO_i > 0: quitar el token baja el logit, es decir, el token apoya la predicción.
Es la referencia de perturbación contra la que You et al. (BlackboxNLP 2025) miden la divergencia
de LRP. No es aditivo: Σ LOO_i ≠ f(x) − f(b, …, b) en general, porque ignora interacciones.

Implementación: captum.attr.FeatureAblation (Captum es la librería que el paper de AttnLRP usó para
su método de perturbación, KernelSHAP), con un grupo por token. Solo forwards, sin backward:
T + 1 evaluaciones de f, en lotes de LOO_BATCH.

dtype: bf16, como LXT e IG, para explicar el mismo modelo numérico que LXT (en fp32 el logit ya es
otro: 25.95 vs 25.125). Límite: en bf16 el logit (~25) solo se resuelve en pasos de 0.125, así que
LOO_i es múltiplo de 0.125. Medido con este modelo y prompt (414 tokens, MPS), contra fp32:
  - 143 de 414 tokens dan LOO = 0 exacto, pero todos están por debajo de lo visible en el heatmap:
    los 38 tokens con |r| > 0.05 (normalizado) en fp32 son distintos de 0 en bf16; top-20 coincide 18/20.
  - El BOS difiere mucho: +10.8 en bf16 vs −0.86 en fp32. Leer su color con cuidado.
  - Para valores finos de LOO (rankings completos, tokens poco relevantes) usar DTYPE = torch.float32.

Salidas:
  - en consola: respuesta del modelo (greedy), top-5 del siguiente token y tokens más relevantes;
  - loo_heatmap_<reemplazo>.pdf: heatmap sobre el texto con lxt.utils.pdf_heatmap (requiere lxt y xelatex).

No se usa monkey_patch: LOO solo necesita el forward original del modelo.
"""
import gc
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # evita el aviso de tokenizers al llamar a xelatex
HERE = Path(__file__).resolve().parent                    # las salidas se guardan junto al script

import torch
from captum.attr import FeatureAblation
from transformers import AutoTokenizer, GenerationConfig
from transformers.models.llama import modeling_llama

# --- configuración ---------------------------------------------------------------------------------
path = 'meta-llama/Llama-3.2-1B-Instruct'   # mismo modelo que LXT/lxt_llama.py
DTYPE = torch.bfloat16    # mismo dtype que LXT/lxt_llama.py (resolución de 0.125 en el logit, ver docstring)
REEMPLAZO = "cero"        # "cero": vector cero, como el baseline de IG  |  "eot": embedding de <|eot_id|>
LOO_BATCH = 4             # versiones ocluidas por forward; bajar si falta memoria en el Mac
N_GEN = 20                # tokens de la respuesta que se muestran

# mismo prompt que LXT/lxt_llama.py (el del quickstart del paper de AttnLRP)
prompt = """\
Context: Mount Everest attracts many climbers, including highly experienced mountaineers. There are two main climbing routes, one approaching the summit from the southeast in Nepal (known as the standard route) and the other from the north in Tibet. While not posing substantial technical climbing challenges on the standard route, Everest presents dangers such as altitude sickness, weather, and wind, as well as hazards from avalanches and the Khumbu Icefall. As of November 2022, 310 people have died on Everest. Over 200 bodies remain on the mountain and have not been removed due to the dangerous conditions. The first recorded efforts to reach Everest's summit were made by British mountaineers. As Nepal did not allow foreigners to enter the country at the time, the British made several attempts on the north ridge route from the Tibetan side. After the first reconnaissance expedition by the British in 1921 reached 7,000 m (22,970 ft) on the North Col, the 1922 expedition pushed the north ridge route up to 8,320 m (27,300 ft), marking the first time a human had climbed above 8,000 m (26,247 ft). The 1924 expedition resulted in one of the greatest mysteries on Everest to this day: George Mallory and Andrew Irvine made a final summit attempt on 8 June but never returned, sparking debate as to whether they were the first to reach the top. Tenzing Norgay and Edmund Hillary made the first documented ascent of Everest in 1953, using the southeast ridge route. Norgay had reached 8,595 m (28,199 ft) the previous year as a member of the 1952 Swiss expedition. The Chinese mountaineering team of Wang Fuzhou, Gonpo, and Qu Yinhua made the first reported ascent of the peak from the north ridge on 25 May 1960. \
Question: How high did they climb in 1922? According to the text, the 1922 expedition reached 8,"""

# --- modelo (igual que LXT/lxt_llama.py, sin monkey_patch) ----------------------------------------
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = modeling_llama.LlamaForCausalLM.from_pretrained(path, torch_dtype=DTYPE).to(device)
tokenizer = AutoTokenizer.from_pretrained(path)

for param in model.parameters():
    param.requires_grad = False
model.eval()

input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
input_embeds = model.get_input_embeddings()(input_ids).detach()

# --- salida del modelo -----------------------------------------------------------------------------
with torch.no_grad():
    logits = model(inputs_embeds=input_embeds, use_cache=False).logits[0, -1].float()
    probs = logits.softmax(-1)
    # greedy con una configuración limpia: el generation_config del modelo trae valores de muestreo
    gen = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                         generation_config=GenerationConfig(max_new_tokens=N_GEN, do_sample=False,
                                                            pad_token_id=tokenizer.eos_token_id))
max_logit, max_index = torch.max(logits, dim=-1)       # token que se explica: el predicho
target = max_index.item()

print("\nRespuesta del modelo (greedy):", repr(tokenizer.decode(gen[0, input_ids.shape[1]:])))
print("Top-5 del siguiente token:")
for p, i in zip(*probs.topk(5)):
    print(f"   {tokenizer.decode([i.item()])!r:14s} p={p.item():.3f}  logit={logits[i].item():.3f}")
print(f"Se explica el token {tokenizer.decode([target])!r} (logit {max_logit.item():.3f})")


def liberar():
    """Devuelve al sistema la memoria que el asignador de PyTorch retiene entre lotes (MPS/CUDA)."""
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


del logits, probs, gen
liberar()

# --- leave-one-out con Captum ----------------------------------------------------------------------
T, H = input_embeds.shape[1], input_embeds.shape[2]
n_eval, t0 = [0], time.time()


@torch.no_grad()
def f(x):
    """x (b, T, H) -> logit del token 'target' en la última posición, (b,)."""
    liberar()
    n_eval[0] += x.shape[0]
    if n_eval[0] > 1 and (n_eval[0] // x.shape[0]) % 10 == 0:
        print(f"   LOO {min(n_eval[0] - 1, T)}/{T} tokens  {time.time() - t0:.0f}s", flush=True)
    return model(inputs_embeds=x, use_cache=False, logits_to_keep=1).logits[:, -1, target].float()


if REEMPLAZO == "cero":
    baselines = torch.zeros_like(input_embeds)
else:
    eot_vec = model.get_input_embeddings()(torch.tensor([[tokenizer.eos_token_id]], device=device))[0, 0].detach()
    baselines = eot_vec.expand(1, T, H)

# un grupo por token: Captum reemplaza las H dimensiones del token i a la vez y devuelve
# f(x) − f(x con el grupo i reemplazado), repetido en las H dimensiones del grupo
grupos = torch.arange(T, device=device).view(1, T, 1).expand(1, T, H)
attribution = FeatureAblation(f).attribute(input_embeds, baselines=baselines, feature_mask=grupos,
                                           perturbations_per_eval=LOO_BATCH)
relevance = attribution[0, :, 0].float().cpu()
print(f"   LOO {T}/{T} tokens  {time.time() - t0:.0f}s")

print(f"\nLOO: reemplazo={REEMPLAZO}  tokens={T}  forwards={T + 1}  dtype={DTYPE}")
print(f"ΣLOO = {relevance.sum().item():.3f}   f(x) = {max_logit.item():.3f}   (LOO no es aditivo: no deben coincidir)")
tokens_txt = [tokenizer.decode([i]) for i in input_ids[0].tolist()]
top = torch.argsort(relevance, descending=True)[:10].tolist()
print("Tokens más relevantes:", ", ".join(f"{tokens_txt[i]!r} {relevance[i].item():+.3f}" for i in top))
bottom = torch.argsort(relevance)[:5].tolist()
print("Tokens más negativos: ", ", ".join(f"{tokens_txt[i]!r} {relevance[i].item():+.3f}" for i in bottom))
print(f"Primer token {tokens_txt[0]!r}: {relevance[0].item():+.3f}")

# normalize relevance between [-1, 1] for plotting
relevance = relevance / relevance.abs().max()


# --- heatmap sobre el texto en PDF con la utilidad de LXT (requiere lxt y xelatex/pdflatex) --------
backend = next((b for b in ("xelatex", "pdflatex") if shutil.which(b)), None)
try:
    from lxt.utils import pdf_heatmap, clean_tokens
    from pypdf import PdfWriter
    if backend:
        tokens = clean_tokens(tokenizer.convert_ids_to_tokens(input_ids[0]))
        # los tres heatmaps se guardan como páginas sueltas y al final se unen en un solo PDF
        paginas = [HERE / f"loo_heatmap_{REEMPLAZO}_{n}.pdf" for n in ("1_completo", "2_sinBOS", "3_contexto")]
        pdf_heatmap(tokens, relevance, path=str(paginas[0]), backend=backend)
        # segundo heatmap sin el primer token (<|begin_of_text|>), que recibe mucha relevancia y apaga el resto
        # (como examples/quantized_qwen3.py de LXT). Solo visualización: el BOS sigue en el forward y en
        # la relevancia. abs().max() y no .max(): hay relevancia negativa.
        if input_ids[0, 0].item() != tokenizer.bos_token_id:
            print(f"Aviso: el primer token es {tokens[0]!r}, no el BOS; se quita igual")
        rel_sin_bos = relevance[1:] / relevance[1:].abs().max()
        pdf_heatmap(tokens[1:], rel_sin_bos, path=str(paginas[1]), backend=backend)
        # Tercer heatmap: solo el contexto, sin el BOS ni la pregunta (" Question: …"), normalizado con esos tokens.
        n_ctx = len(tokenizer(prompt.split(" Question:")[0], add_special_tokens=True).input_ids)
        rel_ctx = relevance[1:n_ctx] / relevance[1:n_ctx].abs().max()
        pdf_heatmap(tokens[1:n_ctx], rel_ctx, path=str(paginas[2]), backend=backend)
        # une los tres heatmaps en un solo PDF (pág. 1 completo, 2 sin BOS, 3 solo contexto) y borra los sueltos
        writer = PdfWriter()
        for p in paginas:
            writer.append(p)
        writer.write(HERE / f"loo_heatmap_{REEMPLAZO}.pdf")
        for p in paginas:
            p.unlink()
        print(f"-> loo_heatmap_{REEMPLAZO}.pdf (3 páginas)")
    else:
        print("(PDF no generado: no se encontró xelatex ni pdflatex)")
except Exception as err:
    print(f"(PDF no generado: {err})")
