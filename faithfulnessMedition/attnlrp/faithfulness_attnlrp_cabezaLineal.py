"""
Faithfulness de AttnLRP (LXT, implementación eficiente) · Llama-3.2-1B-Instruct + cabeza lineal · SST-2 sin prompt.

Modelo: el setup del paper para IMDB (Achtibat et al., ICML 2024, Ap. B.1, pp. 22–23): LLM congelado + capa
lineal final entrenada. Aquí: finetuning/cabezaLineal → LlamaForSequenceClassification (`score`, W ∈ R^{2×2048}).

Protocolo (idéntico al script 4-shot):
  §4.1 (p. 7)      perturbación de entrada como medida de faithfulness
  Tabla 1 (p. 8)   ΔA^F, área entre curvas LeRF y MoRF (Blücher et al., 2024); logit sin softmax
  Ap. B.1 (p. 21)  bf16; mismo conjunto fijo de muestras para todos los métodos
  Ap. B.1 (p. 22)  backward de LRP iniciado con el valor del logit
  Ap. B.2 (p. 23)  baseline 0 sobre el embedding completo de cada token; muestras con NaN se descartan

Diferencias con el 4-shot:
  - Entrada = solo la frase, tal como se entrenó la cabeza: no hay demos, instrucción ni "Sentiment:".
  - f(x) = z_c = (W h_T)_c: logit de la clase c en la salida de `score`, leído en el ÚLTIMO token
    (h_T ya pasó por la RMSNorm final). No es un logit de vocabulario.

Notación: T = tokens de la entrada (BOS + frase) · N = tokens de la frase (los perturbables) · d = 2048
"""
import math, sys
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama   # el MÓDULO de Llama: es lo que LXT parchea
from lxt.efficient import monkey_patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # faithfulnessMedition/
from faithfulness import delta_A

# Parchea las clases de modeling_llama ANTES de cargar. LlamaForSequenceClassification usa el mismo
# LlamaModel parcheado; `score` es un nn.Linear sin sesgo y no necesita regla propia: en una capa
# lineal la regla ε de LRP coincide con gradiente × entrada, que es lo que propaga LXT eficiente.
monkey_patch(modeling_llama)

ROOT = Path(__file__).resolve().parents[2]            # raíz del repo (faithfulnessMedition/<carpeta>/script.py)
PATH = ROOT / "finetuning" / "modelos" / "llama32-1b-it_sst2_cabezaLineal"
N_SAMPLES = 20                                        # máx. 872 (validación completa)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = modeling_llama.LlamaForSequenceClassification.from_pretrained(PATH, torch_dtype=torch.bfloat16).to(dev)
model.eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(PATH)
# Con pad_token_id definido y entrada por inputs_embeds (sin input_ids), el modelo lee la última posición (-1).
# Todas las copias perturbadas tienen la misma longitud T y no hay padding, así que eso es correcto.
assert model.config.pad_token_id is not None

torch.manual_seed(0)
res = {"AttnLRP": [], "Random": []}

# Mismo dataset y orden que en el entrenamiento (nyu-mll/glue); la validación NO se usó para entrenar.
for k, ex in enumerate(load_dataset("nyu-mll/glue", "sst2", split="validation").select(range(N_SAMPLES))):

    # ---------- 1. Entrada ----------
    # SIN strip: la cabeza se entrenó con la frase tal cual viene en SST-2 (termina en " ").
    # Cambiar eso cambiaría el token en el que se lee la clase.
    text = ex["sentence"]
    s = text.strip()
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)   # añade BOS

    # ---------- 2. Tokens perturbables ----------
    # [a, b) = caracteres de la frase sin el espacio final. BOS (offset (0,0)) y el espacio final quedan fuera.
    a = text.index(s); b = a + len(s)
    offs = enc.offset_mapping[0].tolist()
    positions = torch.tensor([i for i, (o0, o1) in enumerate(offs) if o0 < b and o1 > a], device=dev)
    if k == 0:   # verificación visual una sola vez: qué tokens se perturban y en cuál se lee la clase
        toks = tok.convert_ids_to_tokens(enc.input_ids[0])
        print("tokens:", toks, "\nperturbables:", positions.tolist(), "| lectura de la clase en:", repr(toks[-1]))

    # ---------- 3. Atribución AttnLRP ----------
    embeds = model.get_input_embeddings()(enc.input_ids.to(dev)).requires_grad_()     # (1, T, d)
    logits = model(inputs_embeds=embeds, use_cache=False).logits[0]                   # (2,) = W h_T
    c = logits.argmax().item()          # clase predicha sobre la entrada original; se fija para las perturbaciones
    logits[c].backward()                # f(x) = z_c, sin softmax (p. 8); semilla 1 ≡ iniciar LRP con el logit (p. 22)
    R = (embeds * embeds.grad).float().sum(-1)[0]                                      # (T,) R_i = Σ_d e_{i,d} ∂f/∂e_{i,d}
    embeds = embeds.detach()

    # ---------- 4. Fidelidad ----------
    # Misma f que se atribuyó: logit de la clase c para un lote de entradas perturbadas (B, T, d) -> (B,)
    f = lambda x: model(inputs_embeds=x, use_cache=False).logits[:, c].float()
    for name, rel in (("AttnLRP", R), ("Random", torch.randn_like(R))):
        out = delta_A(f, embeds, rel, positions)
        if not math.isnan(out["dA"]):   # p. 23
            res[name].append(out)

# ---------- 5. Resumen ----------
for name, rows in res.items():
    t = torch.tensor([[o["A_MoRF"], o["A_LeRF"], o["dA"]] for o in rows])
    m, sem = t.mean(0), t.std(0) / len(t) ** 0.5
    print(f"{name:8s} ΔA^F = {m[2]:.2f} ± {sem[2]:.2f} | A^F_MoRF = {m[0]:.2f} | A^F_LeRF = {m[1]:.2f} | n = {len(t)}")
torch.save(res, Path(__file__).parent / "faithfulness_attnlrp_cabezaLineal.pt")