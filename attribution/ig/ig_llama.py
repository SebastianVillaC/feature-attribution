"""
Integrated Gradients sobre Llama-3.2-1B-Instruct, en las mismas condiciones que attnlrp/lxt_llama.py:
mismo modelo, mismo dtype (bf16), mismo prompt; se explica el logit máximo en la última posición y se
obtiene la relevancia por token de entrada (suma sobre la dimensión del embedding). Solo cambia el
método de atribución.

IG se calcula con zennit, la librería y configuración que usó el paper de AttnLRP para comparar
(Achtibat et al., ICML 2024, App. A.1.2):

    IG_i = Σ_k (x_ik − x'_ik) · (1/m) Σ_{j=1..m} ∂f/∂x_ik |_{x' + (j/m)(x − x')}

  x   : embeddings de entrada del prompt (T tokens × H dims)
  x'  : baseline; zeros_like(x), como zennit y el paper
  f   : logit del token predicho en la última posición (sin softmax, como en LXT)
  m   : pasos de la suma de Riemann por la derecha (α = 1/m, 2/m, …, 1)

Completeness (axioma de IG): Σ_i IG_i ≈ f(x) − f(x'). El script imprime el error relativo.

Elección de m (medido con este modelo y prompt, 414 tokens, bf16, en MPS):
    m = 20  (paper)  completeness 0.42   15 s   30 tokens del heatmap cambian > 0.05 respecto a m=100
    m = 50           completeness 0.068  43 s   11 tokens
    m = 100          completeness 0.085  83 s
  Con m = 20 la integral desde el baseline cero no converge (RMSNorm amplifica los gradientes cerca de
  α ≈ 0); m = 50 llega a la misma completeness que m = 100 en la mitad de tiempo. Es la regla del paper
  de IG (Sundararajan et al., ICML 2017, §5): "check that the attributions approximately adds up to the
  difference beween the score at the input and that at the baseline […], and if not increase the step-size
  m". El baseline cero también viene de ahí (§3): "all-zero input embedding vector". La memoria no crece
  con m: los pasos se calculan de a uno. La relevancia del BOS es inestable (cambia de signo entre m).
Otras mediciones (con una versión anterior del prompt, 423 tokens):
  - bf16 vs fp32 cambia poco el resultado; acumular la integral o calcular el logit en fp32 no cambia nada.
  - El baseline decide la explicación: con <|eot_id|> como baseline el ranking no se parece al del
    baseline cero (Spearman ≈ 0.07), aunque converge antes (error 0.035 con m=100).
  - liberar() entre pasos no cambia el resultado (idéntico bit a bit con y sin liberar).

Salidas:
  - en consola: respuesta del modelo (continuación greedy), top-5 del siguiente token, completeness
    y los tokens más relevantes;
  - ig_heatmap_<baseline>_m<n>.pdf: heatmap sobre el texto con lxt.utils.pdf_heatmap (requiere lxt y xelatex).

No se usa monkey_patch: IG necesita los gradientes reales del modelo.
"""
import gc
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # evita el aviso de tokenizers al llamar a xelatex
HERE = Path(__file__).resolve().parent                    # las salidas se guardan junto al script

import torch
from transformers import AutoTokenizer, GenerationConfig
from transformers.models.llama import modeling_llama
from zennit.attribution import IntegratedGradients

# --- configuración ---------------------------------------------------------------------------------
path = 'meta-llama/Llama-3.2-1B-Instruct'   # mismo modelo que attnlrp/lxt_llama.py
DTYPE = torch.bfloat16    # mismo dtype que attnlrp/lxt_llama.py
BASELINE = "cero"         # "cero": zeros_like(x), como zennit/paper  |  "eot": embedding de <|eot_id|>
N_ITER = 50               # 20 en zennit/paper, pero con este modelo no converge (ver docstring)
N_GEN = 20                # tokens de la respuesta que se muestran

# mismo prompt que attnlrp/lxt_llama.py (el del quickstart del paper de AttnLRP)
prompt = """\
Context: Mount Everest attracts many climbers, including highly experienced mountaineers. There are two main climbing routes, one approaching the summit from the southeast in Nepal (known as the standard route) and the other from the north in Tibet. While not posing substantial technical climbing challenges on the standard route, Everest presents dangers such as altitude sickness, weather, and wind, as well as hazards from avalanches and the Khumbu Icefall. As of November 2022, 310 people have died on Everest. Over 200 bodies remain on the mountain and have not been removed due to the dangerous conditions. The first recorded efforts to reach Everest's summit were made by British mountaineers. As Nepal did not allow foreigners to enter the country at the time, the British made several attempts on the north ridge route from the Tibetan side. After the first reconnaissance expedition by the British in 1921 reached 7,000 m (22,970 ft) on the North Col, the 1922 expedition pushed the north ridge route up to 8,320 m (27,300 ft), marking the first time a human had climbed above 8,000 m (26,247 ft). The 1924 expedition resulted in one of the greatest mysteries on Everest to this day: George Mallory and Andrew Irvine made a final summit attempt on 8 June but never returned, sparking debate as to whether they were the first to reach the top. Tenzing Norgay and Edmund Hillary made the first documented ascent of Everest in 1953, using the southeast ridge route. Norgay had reached 8,595 m (28,199 ft) the previous year as a member of the 1952 Swiss expedition. The Chinese mountaineering team of Wang Fuzhou, Gonpo, and Qu Yinhua made the first reported ascent of the peak from the north ridge on 25 May 1960. \
Question: How high did they climb in 1922? According to the text, the 1922 expedition reached 8,"""

# --- modelo (igual que attnlrp/lxt_llama.py, sin monkey_patch) ----------------------------------------
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = modeling_llama.LlamaForCausalLM.from_pretrained(path, torch_dtype=DTYPE).to(device)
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
    """Devuelve al sistema la memoria que el asignador de PyTorch retiene entre pasos.
    En MPS la memoria es unificada: sin esto, 100 pasos de IG agotan la memoria de Metal."""
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


del logits, probs, gen          # el KV cache de la generación ya no hace falta
liberar()

# optional gradient checkpointing to save memory (como en attnlrp/lxt_llama.py). HF solo lo aplica en
# train(); Llama-3.2 tiene attention_dropout = 0, así que train() no cambia el forward.
assert model.config.attention_dropout == 0.0
model.train()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


# --- Integrated Gradients con zennit ---------------------------------------------------------------
class LogitObjetivo(torch.nn.Module):
    """x (b, T, H) -> f(x) = logit del token 'target' en la última posición, (b,)."""
    def __init__(self, lm, target):
        super().__init__()
        self.lm, self.target = lm, target
        self.paso, self.t0 = 0, time.time()

    def forward(self, x):
        liberar()                                        # libera la memoria del paso anterior de IG
        self.paso += 1
        if self.paso <= N_ITER and (self.paso % 10 == 0 or self.paso == N_ITER):
            print(f"   IG paso {self.paso}/{N_ITER}  {time.time() - self.t0:.0f}s", flush=True)
        return self.lm(inputs_embeds=x, use_cache=False, logits_to_keep=1).logits[:, -1, self.target].float()


if BASELINE == "cero":
    baseline_fn = torch.zeros_like                       # por defecto en zennit
else:
    eot_vec = model.get_input_embeddings()(torch.tensor([[tokenizer.eos_token_id]], device=device))[0, 0].detach()
    baseline_fn = lambda x: eot_vec.expand_as(x).clone()  # noqa: E731

f = LogitObjetivo(model, target)
ig = IntegratedGradients(f, baseline_fn=baseline_fn, n_iter=N_ITER)
# el backward se inicia con 1 en cada paso del camino (App. B.1 del paper)
_, attribution = ig(input_embeds, lambda out: torch.ones_like(out))

# relevancia por token: suma sobre la dimensión del embedding (como la relevancia de LXT)
relevance = attribution.float().sum(-1).detach().cpu()[0]

with torch.no_grad():
    delta_f = (f(input_embeds) - f(baseline_fn(input_embeds))).item()
print(f"\nIG: baseline={BASELINE}  n_iter={N_ITER}  dtype={DTYPE}")
print(f"completeness: ΣIG = {relevance.sum().item():.3f}   f(x) − f(x') = {delta_f:.3f}   "
      f"|δ|/|Δf| = {abs(relevance.sum().item() - delta_f) / max(abs(delta_f), 1e-6):.3f}   (objetivo < 0.05)")

tokens_txt = [tokenizer.decode([i]) for i in input_ids[0].tolist()]
top = torch.argsort(relevance, descending=True)[:10].tolist()
print("Tokens más relevantes:", ", ".join(f"{tokens_txt[i]!r} {relevance[i].item():+.3f}" for i in top))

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
        paginas = [HERE / f"ig_heatmap_{BASELINE}_m{N_ITER}_{n}.pdf" for n in ("1_completo", "2_sinBOS", "3_contexto")]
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
        writer.write(HERE / f"ig_heatmap_{BASELINE}_m{N_ITER}.pdf")
        for p in paginas:
            p.unlink()
        print(f"-> ig_heatmap_{BASELINE}_m{N_ITER}.pdf (3 páginas)")
    else:
        print("(PDF no generado: no se encontró xelatex ni pdflatex)")
except Exception as err:
    print(f"(PDF no generado: {err})")
