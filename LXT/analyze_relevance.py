"""
Inspección numérica de la relevancia guardada por el script de atribución.

Agregación: la relevancia de LRP es aditiva (sum_i R_i ≈ y), así que la agregación
correcta de subtoken -> palabra -> frase es la SUMA. La media se reporta aparte
porque la suma favorece a los tramos largos.

Uso:
    python analyze_relevance.py attr_cuda.pt
"""

import re
import sys
import csv
import torch
from transformers import AutoTokenizer

MODEL = 'meta-llama/Llama-3.2-1B-Instruct'
data = torch.load(sys.argv[1] if len(sys.argv) > 1 else 'attr_cuda.pt', weights_only=True)

relevance = data['relevance'].float()          # R ∈ R^T
input_ids = data['input_ids']
prompt = data['prompt']

tokenizer = AutoTokenizer.from_pretrained(MODEL)
enc = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
assert enc.input_ids == input_ids.tolist(), "La tokenización no coincide con la guardada."
offsets = enc.offset_mapping
tokens = tokenizer.convert_ids_to_tokens(input_ids)

total_abs = relevance.abs().sum().item()
print(f"T = {len(tokens)} tokens   sum R = {relevance.sum():+.4f}   sum |R| = {total_abs:.4f}\n")

# ---------------------------------------------------------------------------
# 0. Reparto por zonas: BOS / nota / resto de la plantilla
# ---------------------------------------------------------------------------
MARKER = "\nQuestion:"
n_note = None
if MARKER in prompt:
    n_note = len(tokenizer(prompt.split(MARKER)[0], add_special_tokens=True).input_ids)
    zones = {
        "BOS / token 0": [0],
        "nota": list(range(1, n_note)),
        "plantilla (pregunta + cola)": list(range(n_note, len(tokens))),
    }
    print("Reparto de |R| por zona:")
    for name, idx in zones.items():
        s = sum(abs(relevance[i].item()) for i in idx)
        r = sum(relevance[i].item() for i in idx)
        print(f"  {name:>28}: {100 * s / total_abs:6.2f}% de |R|   R_sum={r:+8.4f}   ({len(idx)} tok)")
    print()

# ---------------------------------------------------------------------------
# 1. Por token
# ---------------------------------------------------------------------------
rows_tok = [
    {"i": i, "token": tokens[i], "R": round(relevance[i].item(), 6),
     "pct_abs": round(100 * abs(relevance[i].item()) / total_abs, 3)}
    for i in range(len(tokens))
]

print("Top-15 tokens por |R|:")
for r in sorted(rows_tok, key=lambda r: -abs(r["R"]))[:15]:
    print(f"  [{r['i']:>4}] {r['token']!r:>18}  R={r['R']:+.4f}  {r['pct_abs']:5.2f}% de |R|")

# ---------------------------------------------------------------------------
# 2. Por palabra (subtoken -> palabra)
# ---------------------------------------------------------------------------
# En BPE byte-level, 'Ġ' marca inicio de palabra y 'Ċ' un salto de línea.
words, cur_tokens, cur_r, cur_start = [], [], 0.0, 0
for i, t in enumerate(tokens):
    starts_word = (t.startswith('Ġ') or t.startswith('Ċ') or i == 0
                   or 'Ċ' in tokens[i - 1])      # el token anterior cerró línea
    if starts_word and cur_tokens:
        words.append(("".join(cur_tokens).replace('Ġ', '').replace('Ċ', '\\n'),
                      cur_r, len(cur_tokens), cur_start))
        cur_tokens, cur_r, cur_start = [], 0.0, i
    cur_tokens.append(t)
    cur_r += relevance[i].item()
if cur_tokens:
    words.append(("".join(cur_tokens).replace('Ġ', '').replace('Ċ', '\\n'),
                  cur_r, len(cur_tokens), cur_start))

rows_word = [{"word": w, "R_sum": round(r, 6), "n_tok": n, "start": s,
              "pct_abs": round(100 * abs(r) / total_abs, 3)} for w, r, n, s in words]

print("\nTop-15 palabras por |R| (suma de sus subtokens):")
for r in sorted(rows_word, key=lambda r: -abs(r["R_sum"]))[:15]:
    print(f"  {r['word']!r:>18}  R={r['R_sum']:+.4f}  ({r['n_tok']} tok)  {r['pct_abs']:5.2f}%")

# Mismo ranking restringido a la nota y renormalizado dentro de ella
if n_note is not None:
    note_words = [r for r in rows_word if 1 <= r["start"] < n_note]
    tot_note = sum(abs(r["R_sum"]) for r in note_words)
    print(f"\nTop-15 palabras DENTRO de la nota (|R| nota = {tot_note:.4f}):")
    for r in sorted(note_words, key=lambda r: -abs(r["R_sum"]))[:15]:
        print(f"  {r['word']!r:>18}  R={r['R_sum']:+.4f}  "
              f"{100 * abs(r['R_sum']) / tot_note:5.2f}% de la nota")
    print("\nMás negativas dentro de la nota:")
    for r in sorted(note_words, key=lambda r: r["R_sum"])[:5]:
        print(f"  {r['word']!r:>18}  R={r['R_sum']:+.4f}")

# ---------------------------------------------------------------------------
# 3. Por frase
# ---------------------------------------------------------------------------
# Frase = tramo delimitado por . ! ? o salto de línea. Cada token se asigna a la
# frase que contiene el inicio de su span de caracteres.
spans = [(m.start(), m.end(), m.group().strip())
         for m in re.finditer(r'[^.!?\n]+[.!?]*', prompt) if m.group().strip()]

rows_sent = []
for s, e, text in spans:
    idx = [i for i, (a, b) in enumerate(offsets) if b > a and s <= a < e]
    if not idx:
        continue
    r_sum = sum(relevance[i].item() for i in idx)
    rows_sent.append({
        "sentence": text,
        "R_sum": round(r_sum, 6),
        "R_mean": round(r_sum / len(idx), 6),
        "n_tok": len(idx),
        "pct_abs": round(100 * sum(abs(relevance[i].item()) for i in idx) / total_abs, 3),
    })

print("\nFrases ordenadas por |R| acumulada:")
for r in sorted(rows_sent, key=lambda r: -r["pct_abs"]):
    txt = r["sentence"][:70] + ("…" if len(r["sentence"]) > 70 else "")
    print(f"  {r['pct_abs']:5.2f}%  R_sum={r['R_sum']:+8.4f}  R_mean={r['R_mean']:+.4f}  "
          f"({r['n_tok']:>3} tok)  {txt}")

# ---------------------------------------------------------------------------
# 4. Export a CSV
# ---------------------------------------------------------------------------
for name, rows in [("relevance_tokens.csv", rows_tok),
                   ("relevance_words.csv", rows_word),
                   ("relevance_sentences.csv", rows_sent)]:
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nEscrito {name} ({len(rows)} filas)")