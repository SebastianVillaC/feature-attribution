"""
Ruta A — Réplica del setup del paper AttnLRP (Achtibat et al., ICML 2024, Apéndice B.1, pp. 22–23):
"añadimos una capa lineal final a un LLaMa 2-7b congelado y entrenamos solo esa capa" (93 % en IMDB).
Aquí: Llama-3.2-1B-Instruct congelado + cabeza lineal sobre SST-2.

Modelo:  h = LlamaModel(x)[último token no-pad]  ∈ R^2048   (ya pasa por la RMSNorm final)
         z = W h,   W ∈ R^{2×2048}   (sin sesgo: igual que `score` de LlamaForSequenceClassification)
         p(y|x) = softmax(z)_y
Pérdida: L(W) = -(1/N) Σ_n log softmax(W h_n)_{y_n}   → regresión logística sobre h congelado.

Como θ_LLM está congelado, h_n no depende de W: se calcula UNA vez y se entrena W sobre
vectores guardados (minutos en la RTX 4060). Al final W se copia en `model.score.weight`
y se guarda un LlamaForSequenceClassification normal, listo para LXT.
"""
import torch, torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel, LlamaForSequenceClassification

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
OUT_DIR  = Path(__file__).resolve().parents[1] / "modelos" / "llama32-1b-it_sst2_cabezaLineal"
N_TRAIN  = None          # None = las ~67k frases de train; p. ej. 10000 para una prueba rápida
BATCH    = 64
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token          # Llama 3 no trae pad; se reutiliza eos
tok.padding_side = "right"

ds = load_dataset("nyu-mll/glue", "sst2")
train = ds["train"] if N_TRAIN is None else ds["train"].shuffle(seed=0).select(range(N_TRAIN))
val   = ds["validation"]               # 872 ejemplos: es el set donde luego se mide fidelidad → NO se entrena con él

# ---------- 1) Extraer h (sin gradiente, bf16) ----------
base = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(dev).eval()

@torch.no_grad()
def features(split):
    H, Y = [], []
    for i in range(0, len(split), BATCH):
        b = split[i:i + BATCH]
        enc = tok(b["sentence"], return_tensors="pt", padding=True).to(dev)
        hs = base(**enc).last_hidden_state                  # [B, T, 2048]
        last = enc["attention_mask"].sum(1) - 1             # índice del último token real (padding a la derecha)
        H.append(hs[torch.arange(hs.size(0)), last].float().cpu())
        Y.append(torch.tensor(b["label"]))
    return torch.cat(H), torch.cat(Y)

Htr, Ytr = features(train)
Hva, Yva = features(val)
print("features:", Htr.shape, Hva.shape)

# ---------- 2) Entrenar W (fp32) ----------
W = torch.nn.Linear(Htr.size(1), 2, bias=False).to(dev)
opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=1e-2)
Htr, Ytr, Hva, Yva = Htr.to(dev), Ytr.to(dev), Hva.to(dev), Yva.to(dev)

for epoch in range(5):
    perm = torch.randperm(len(Htr), device=dev)
    for i in range(0, len(Htr), 256):
        idx = perm[i:i + 256]
        loss = F.cross_entropy(W(Htr[idx]), Ytr[idx])       # -log softmax(Wh)_y promediado
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (W(Hva).argmax(-1) == Yva).float().mean().item()
    print(f"epoch {epoch}  loss {loss.item():.4f}  val acc {acc:.4f}")

# ---------- 3) Empaquetar como LlamaForSequenceClassification ----------
del base; torch.cuda.empty_cache()
clf = LlamaForSequenceClassification.from_pretrained(
    MODEL_ID, num_labels=2, torch_dtype=torch.bfloat16,
    id2label={0: "negative", 1: "positive"}, label2id={"negative": 0, "positive": 1})
clf.config.pad_token_id = tok.pad_token_id                  # necesario para que elija el último token no-pad
clf.score.weight.data.copy_(W.weight.data.to(torch.bfloat16).cpu())
OUT_DIR.mkdir(parents=True, exist_ok=True)
clf.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
print("guardado en", OUT_DIR)

# Sanity check: misma predicción que la cabeza entrenada sobre las features
clf = clf.to(dev).eval()
with torch.no_grad():
    enc = tok(val[:16]["sentence"], return_tensors="pt", padding=True).to(dev)
    print("check:", clf(**enc).logits.argmax(-1).tolist(), "vs", W(Hva[:16]).argmax(-1).tolist())