"""
Faithfulness de AttnLRP (LXT, implementación eficiente) · Llama-3.2-1B-Instruct + LoRA r=16 (fusionado) · SST-2 0-shot.

Modelo: finetuning/lora → LoRA fusionado en W0 (merge_and_unload), así que es un LlamaForCausalLM estándar
y LXT lo parchea igual que al modelo base.

Protocolo (idéntico al script 4-shot):
  §4.1 (p. 7)      perturbación de entrada como medida de faithfulness
  Tabla 1 (p. 8)   ΔA^F, área entre curvas LeRF y MoRF (Blücher et al., 2024); logit sin softmax
  Ap. B.1 (p. 21)  bf16; mismo conjunto fijo de muestras para todos los métodos
  Ap. B.1 (p. 22)  backward de LRP iniciado con el valor del logit
  Ap. B.2 (p. 23)  baseline 0 sobre el embedding completo de cada token; muestras con NaN se descartan

Diferencias con el 4-shot:
  - El prompt se reconstruye EXACTAMENTE como en el entrenamiento, desde prompt_config.json
    (chat template + bloque system con fecha fija + instrucción + reseña), sin demos.
  - Las etiquetas son "negative"/"positive" SIN espacio inicial (siguen a "assistant<|end_header_id|>\\n\\n");
    f(x) = logit del primer token de la etiqueta predicha, en la última posición.
  - Solo se perturban los tokens de la reseña; template e instrucción (~60 tokens) quedan intactos.

Notación: T = tokens del prompt completo · N = tokens de la reseña (perturbables) · d = 2048 · V = 128256
"""
import json, math, sys
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama
from lxt.efficient import monkey_patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # faithfulnessMedition/
from faithfulness import delta_A

monkey_patch(modeling_llama)                          # antes de cargar el modelo

ROOT = Path(__file__).resolve().parents[2]            # raíz del repo
PATH = ROOT / "finetuning" / "modelos" / "llama32-1b-it_sst2_loraR16"
N_SAMPLES = 20                                        # máx. 872
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = modeling_llama.LlamaForCausalLM.from_pretrained(PATH, torch_dtype=torch.bfloat16).to(dev)
model.eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(PATH)

cfg = json.loads((PATH / "prompt_config.json").read_text())
label_ids = cfg["first_token_ids"]                    # [id("negative"), id("positive")], guardados al entrenar

def build_prompt(sentence):
    # Mismo prompt que en ft_lora.py: termina en el header del asistente; fecha fija del bloque system
    return tok.apply_chat_template([{"role": "user", "content": cfg["instr"].format(s=sentence)}],
                                   add_generation_prompt=True, tokenize=False, date_string=cfg["date_string"])

torch.manual_seed(0)
res = {"AttnLRP": [], "Random": []}

for k, ex in enumerate(load_dataset("nyu-mll/glue", "sst2", split="validation").select(range(N_SAMPLES))):

    # ---------- 1. Prompt ----------
    # SIN strip: ft_lora.py entrenó con la frase tal cual (con el espacio final de SST-2).
    prompt = build_prompt(ex["sentence"])
    s = ex["sentence"].strip()
    # add_special_tokens=False: el template ya contiene <|begin_of_text|> (si no, habría dos BOS)
    enc = tok(prompt, add_special_tokens=False, return_tensors="pt", return_offsets_mapping=True)

    # ---------- 2. Tokens perturbables (solo la reseña) ----------
    a = prompt.rindex(s); b = a + len(s)
    offs = enc.offset_mapping[0].tolist()
    positions = torch.tensor([i for i, (o0, o1) in enumerate(offs) if o0 < b and o1 > a], device=dev)
    if k == 0:   # verificación visual: los tokens perturbables deben ser exactamente los de la reseña
        print("perturbables:", repr(tok.decode(enc.input_ids[0][positions.cpu()])), "| T =", enc.input_ids.size(1))

    # ---------- 3. Atribución AttnLRP ----------
    embeds = model.get_input_embeddings()(enc.input_ids.to(dev)).requires_grad_()     # (1, T, d)
    logits = model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1).logits[0, -1]   # (V,)
    j = label_ids[logits[label_ids].argmax().item()]  # token de la etiqueta predicha; fijo para las perturbaciones
    logits[j].backward()                              # f(x) = logit_j, sin softmax (p. 8)
    R = (embeds * embeds.grad).float().sum(-1)[0]                                      # (T,)
    embeds = embeds.detach()

    # ---------- 4. Fidelidad ----------
    f = lambda x: model(inputs_embeds=x, use_cache=False, logits_to_keep=1).logits[:, -1, j].float()
    for name, rel in (("AttnLRP", R), ("Random", torch.randn_like(R))):
        out = delta_A(f, embeds, rel, positions)
        if not math.isnan(out["dA"]):
            res[name].append(out)

# ---------- 5. Resumen ----------
for name, rows in res.items():
    t = torch.tensor([[o["A_MoRF"], o["A_LeRF"], o["dA"]] for o in rows])
    m, sem = t.mean(0), t.std(0) / len(t) ** 0.5
    print(f"{name:8s} ΔA^F = {m[2]:.2f} ± {sem[2]:.2f} | A^F_MoRF = {m[0]:.2f} | A^F_LeRF = {m[1]:.2f} | n = {len(t)}")
torch.save(res, Path(__file__).parent / "faithfulness_attnlrp_loraR16.pt")