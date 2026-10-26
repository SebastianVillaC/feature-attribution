"""
Ruta B — LoRA sobre Llama-3.2-1B-Instruct para responder "positive"/"negative" en formato chat,
SIN ejemplos en el prompt (sustituye la plantilla 4-shot).

LoRA (Hu et al., 2022): para cada matriz W0 ∈ R^{d×k} seleccionada,
    W = W0 + (α/r) · B A,   B ∈ R^{d×r} (init 0),  A ∈ R^{r×k},  r ≪ min(d,k)
W0 congelado; solo A y B reciben gradiente. Al inicio BA = 0 → el modelo arranca idéntico al base.

Pérdida solo sobre la respuesta C (los tokens del prompt llevan label = -100 y no cuentan):
    L(θ_LoRA) = -(1/|C|) Σ_{t∈C} log p_θ(x_t | x_<t)

VRAM (bf16): pesos 1.24B × 2 B ≈ 2.5 GB; parámetros LoRA (r=16, todas las proyecciones) ≈ 11M → < 0.2 GB
con AdamW en fp32. Full fine-tuning NO cabe en 8 GB: pesos + grads + 2 estados de Adam fp32 ≈ 15 GB.

Al final se fusiona BA en W0 (merge_and_unload): queda un LlamaForCausalLM estándar, que es lo que LXT
sabe parchear. No usar QLoRA (4-bit) para el modelo que se va a atribuir.
"""
import json, torch, torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
OUT_DIR  = Path(__file__).resolve().parents[1] / "modelos" / "llama32-1b-it_sst2_loraR16"
N_TRAIN, MICRO, ACCUM, LR, EPOCHS = 8000, 8, 2, 2e-4, 1
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

INSTR = ("Classify the sentiment of the movie review. "
         "Answer with exactly one word: positive or negative.\n\nReview: {s}")
# El chat template de Llama 3.2 inserta "Today Date: <fecha de hoy>" en un bloque system.
# Fijamos la fecha → el prompt es idéntico en entrenamiento, evaluación y atribución, sin importar el día.
DATE = "26 Jul 2024"
LABELS = ["negative", "positive"]

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token

def prompt_ids(s):
    txt = tok.apply_chat_template([{"role": "user", "content": INSTR.format(s=s)}],
                                  add_generation_prompt=True, tokenize=False, date_string=DATE)
    return tok(txt, add_special_tokens=False)["input_ids"]  # el template ya incluye <|begin_of_text|>

ans_ids = {l: tok.encode(l, add_special_tokens=False) for l in LABELS}
first = [ans_ids[l][0] for l in LABELS]
assert first[0] != first[1], "las etiquetas deben diferir en su primer token"
EOT = tok.convert_tokens_to_ids("<|eot_id|>")
print("prompt de ejemplo:\n" + tok.decode(prompt_ids("a gorgeous film .")))

def build(s, y):
    p = prompt_ids(s); a = ans_ids[LABELS[y]] + [EOT]
    return p + a, [-100] * len(p) + a                      # máscara: solo cuenta la respuesta

ds = load_dataset("nyu-mll/glue", "sst2")
train = ds["train"].shuffle(seed=0).select(range(N_TRAIN))
val   = ds["validation"]                                    # set de fidelidad → no se entrena con él
data = [build(s, y) for s, y in zip(train["sentence"], train["label"])]

def collate(batch):
    T = max(len(i) for i, _ in batch)
    ids  = torch.full((len(batch), T), tok.pad_token_id)
    lab  = torch.full((len(batch), T), -100)
    mask = torch.zeros((len(batch), T), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); mask[k, :len(i)] = 1
    return ids.to(dev), mask.to(dev), lab.to(dev)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(dev)
model.gradient_checkpointing_enable()                       # recalcula activaciones en el backward → menos VRAM
model.enable_input_require_grads()                          # necesario con checkpointing + pesos base congelados
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()             # A, B y Adam en fp32; el resto en bf16
model.print_trainable_parameters()

@torch.no_grad()
def accuracy(m, split, n=None):
    m.eval(); ok = 0; rows = split if n is None else split.select(range(n))
    for s, y in zip(rows["sentence"], rows["label"]):
        ids = torch.tensor([prompt_ids(s)], device=dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            z = m(input_ids=ids).logits[0, -1]              # logits del primer token de la respuesta
        ok += int(z[first].argmax().item() == y)             # logit("positive") vs logit("negative")
    m.train(); return ok / len(rows)

print("acc val (base, 0-shot, 200 ej.):", accuracy(model, val, 200))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps = EPOCHS * len(data) // (MICRO * ACCUM)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
model.train(); step = 0; run = 0.0
for ep in range(EPOCHS):
    order = torch.randperm(len(data)).tolist()
    for i in range(0, len(order) - MICRO + 1, MICRO):
        ids, mask, lab = collate([data[j] for j in order[i:i + MICRO]])
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask).logits
        # desplazamiento causal: el logit en t predice el token t+1.
        # Solo las posiciones de la respuesta (≈2 por ejemplo) pasan a fp32: evita materializar
        # [MICRO, T, 128256] en fp32 (~400 MB + su gradiente), que era lo que rozaba el OOM.
        tgt = lab[:, 1:]; sel = tgt != -100
        loss = F.cross_entropy(logits[:, :-1][sel].float(), tgt[sel]) / ACCUM
        loss.backward(); run += loss.item()
        if (i // MICRO + 1) % ACCUM == 0 and step < steps:
            opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % 50 == 0: print(f"step {step}/{steps}  loss media(50) {run / 50:.4f}"); run = 0.0

acc_lora = accuracy(model, val)
print("acc val (LoRA, 872 ej.):", acc_lora)

model = model.merge_and_unload()                            # W0 ← W0 + (α/r)BA ; vuelve a ser LlamaForCausalLM
model = model.to(torch.bfloat16)
acc_merged = accuracy(model, val)
print("acc val (fusionado, 872 ej.):", acc_merged, "| debe coincidir (± redondeo bf16) con", acc_lora)

OUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
# El script de LXT debe reconstruir EXACTAMENTE este prompt
json.dump({"instr": INSTR, "date_string": DATE, "labels": LABELS, "first_token_ids": first},
          open(OUT_DIR / "prompt_config.json", "w"), indent=2)
print("guardado en", OUT_DIR)