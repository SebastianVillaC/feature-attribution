import os
from pathlib import Path
# Algunas ops no tienen kernel en Metal y caen a CPU en vez de lanzar NotImplementedError.
# Debe fijarse antes de importar torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama
from lxt.efficient import monkey_patch
from lxt.utils import pdf_heatmap, clean_tokens
from pypdf import PdfWriter

HERE = Path(__file__).resolve().parent   # los PDF se guardan junto al script


# Modify the LLaMA module to compute LRP in the backward pass
monkey_patch(modeling_llama, verbose=True)


# Load the model
path = 'meta-llama/Llama-3.2-1B-Instruct'
model = modeling_llama.LlamaForCausalLM.from_pretrained(
    path,
    device_map='mps',            # doc original: 'cuda'
    torch_dtype=torch.bfloat16   # si alguna op falla en bf16: torch.float32 (~5 GB)
)

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(path)


# Deactivate gradients on parameters
for param in model.parameters():
    param.requires_grad = False

# Optionally enable gradient checkpointing (2x forward pass)
model.train()
model.gradient_checkpointing_enable()


# Define the prompt (el mismo que el quickstart del paper de AttnLRP: el "\" final une las líneas,
# así que contexto y pregunta quedan en una sola línea, sin saltos)

# prompt = """\
# Context: Mount Everest attracts many climbers, including highly experienced mountaineers. There are two main climbing routes, one approaching the summit from the southeast in Nepal (known as the standard route) and the other from the north in Tibet. While not posing substantial technical climbing challenges on the standard route, Everest presents dangers such as altitude sickness, weather, and wind, as well as hazards from avalanches and the Khumbu Icefall. As of November 2022, 310 people have died on Everest. Over 200 bodies remain on the mountain and have not been removed due to the dangerous conditions. The first recorded efforts to reach Everest's summit were made by British mountaineers. As Nepal did not allow foreigners to enter the country at the time, the British made several attempts on the north ridge route from the Tibetan side. After the first reconnaissance expedition by the British in 1921 reached 7,000 m (22,970 ft) on the North Col, the 1922 expedition pushed the north ridge route up to 8,320 m (27,300 ft), marking the first time a human had climbed above 8,000 m (26,247 ft). The 1924 expedition resulted in one of the greatest mysteries on Everest to this day: George Mallory and Andrew Irvine made a final summit attempt on 8 June but never returned, sparking debate as to whether they were the first to reach the top. Tenzing Norgay and Edmund Hillary made the first documented ascent of Everest in 1953, using the southeast ridge route. Norgay had reached 8,595 m (28,199 ft) the previous year as a member of the 1952 Swiss expedition. The Chinese mountaineering team of Wang Fuzhou, Gonpo, and Qu Yinhua made the first reported ascent of the peak from the north ridge on 25 May 1960. \
# Question: How high did they climb in 1922? According to the text, the 1922 expedition reached 8,"""


prompt = """Clinical note: 78-year-old right-handed retired schoolteacher, 12 years of education, brought in by her daughter for evaluation of progressive memory complaints.\
History of present illness: Over the past two to three years the family has noticed gradually worsening forgetfulness with an insidious onset and no abrupt decline. She repeats the same questions within minutes, forgets recent conversations and family visits, and has missed several medical appointments despite reminders. She misplaces objects around the house and has accused relatives of moving them. Six months ago she got lost driving home from a supermarket she had used for years and has not driven since. She occasionally has trouble finding words and substitutes general terms for specific nouns. Remote memory for events from decades ago remains comparatively preserved.\
Functional status: Her daughter took over the household bills after several went unpaid and a utility was disconnected. Cooking is now limited to reheating prepared food, as she left a pot on the stove twice. She requires supervision and a weekly pillbox for her medication. She continues to bathe, dress, groom and feed herself independently, and remains continent. She no longer uses the telephone to make calls unaided.\
Behaviour and mood: The family reports apathy and reduced participation in her church group. There is mild evening restlessness but no visual hallucinations, no delusions beyond the misplacement accusations, and no aggression. Sleep is fragmented. There is no history of depression, and she denies sadness on direct questioning.\
Past medical history: Hypertension, well controlled. Hypothyroidism on stable replacement. No history of stroke, transient ischaemic attack, head trauma or seizures. No alcohol or tobacco use. Family history is notable for a mother with late-life memory loss.\
Examination: Alert and cooperative. Speech is fluent with occasional word-finding pauses. No focal motor or sensory deficits, no tremor, no gait apraxia, normal gait and no history of falls. Cranial nerves intact.\
Cognitive testing: MMSE 19/30, with points lost on orientation to time and place, delayed recall and serial subtraction. Clock drawing is abnormal with disorganised number placement. Verbal fluency is reduced.\
Laboratory and imaging: Vitamin B12, TSH, complete blood count, electrolytes, renal and hepatic function all within normal limits. Non-contrast head CT shows generalised cortical atrophy with hippocampal predominance and no acute infarct, haemorrhage or mass lesion. \
Question: Classify the patient's dementia severity. Answer with exactly one word: severe , none, mild or moderate. Do not write a sentence.\
Answer (one word):"""


# Get input embeddings
input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)
input_embeds = model.get_input_embeddings()(input_ids)

# Inference
output_logits = model(inputs_embeds=input_embeds.requires_grad_(), use_cache=False).logits

# Take the maximum logit at last token position. You can also explain any other token, or several tokens together!
max_logits, max_indices = torch.max(output_logits[0, -1, :], dim=-1)
print("Explained token:", repr(tokenizer.decode(max_indices)))

# Top-5 tokens at the last position (como en el quickstart del paper)
topk_logits, topk_indices = torch.topk(output_logits[0, -1, :], k=5, dim=-1)
for token, logit in zip(tokenizer.convert_ids_to_tokens(topk_indices), topk_logits):
    print(f"Token: {token}, Logit: {logit.item()}")

# Backward pass (the relevance is initialized with the value of max_logits).
# El paper usa max_logits.backward(max_logits) porque con lxt.explicit el gradiente ya es la relevancia;
# con lxt.efficient la relevancia es grad * input y basta con backward(): copiar la línea del paper
# multiplicaría toda la relevancia por el logit otra vez.
max_logits.backward()

# Obtain relevance. (Works at any layer in the model!)
relevance = (input_embeds.grad * input_embeds).float().sum(-1).detach().cpu()  # Cast to float32 for higher precision

# Conservación: en LRP ΣR ≈ logit explicado, pero no es exacta (AttnLRP absorbe parte de la relevancia)
print(f"ΣR = {relevance.sum().item():.3f}   logit = {max_logits.item():.3f}   "
      f"ΣR/logit = {relevance.sum().item() / max_logits.item():.3f}")


# Normalize relevance between [-1, 1]
relevance = relevance / relevance.abs().max()

# Remove special characters that are not compatible wiht LaTeX
tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
tokens = clean_tokens(tokens)

# los tres heatmaps se guardan como páginas sueltas y al final se unen en un solo PDF
paginas = [HERE / f"lxt_llama_heatmap_mps_{n}.pdf" for n in ("1_completo", "2_sinBOS", "3_contexto")]

# Save heatmap as PDF
pdf_heatmap(tokens, relevance[0], path=str(paginas[0]), backend='xelatex')

# Plot again without the first token (<|begin_of_text|>), because it receives large relevance values
# overshadowing the rest (como examples/quantized_qwen3.py de LXT). Solo visualización: el BOS sigue en el
# forward y en la relevancia. abs().max() y no .max(): AttnLRP tiene relevancia negativa.
if input_ids[0, 0].item() != tokenizer.bos_token_id:
    print(f"Aviso: el primer token es {tokens[0]!r}, no el BOS; se quita igual")
rel_sin_bos = relevance[0, 1:] / relevance[0, 1:].abs().max()
pdf_heatmap(tokens[1:], rel_sin_bos, path=str(paginas[1]), backend='xelatex')

# Tercer heatmap: solo el contexto, sin el BOS ni la pregunta (" Question: …"), normalizado con esos tokens.
n_ctx = len(tokenizer(prompt.split(" Question:")[0], add_special_tokens=True).input_ids)
rel_ctx = relevance[0, 1:n_ctx] / relevance[0, 1:n_ctx].abs().max()
pdf_heatmap(tokens[1:n_ctx], rel_ctx, path=str(paginas[2]), backend='xelatex')

# une los tres heatmaps en un solo PDF (pág. 1 completo, 2 sin BOS, 3 solo contexto) y borra los sueltos
writer = PdfWriter()
for p in paginas:
    writer.append(p)
writer.write(HERE / 'lxt_llama_heatmap_mps.pdf')
for p in paginas:
    p.unlink()
print(f"-> {HERE / 'lxt_llama_heatmap_mps.pdf'} (3 páginas)")
