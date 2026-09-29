import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama
from lxt.efficient import monkey_patch
from lxt.utils import pdf_heatmap, clean_tokens


# Modify the LLaMA module to compute LRP in the backward pass
monkey_patch(modeling_llama, verbose=True)


# Load the model
path = 'meta-llama/Llama-3.2-3B-Instruct'
model = modeling_llama.LlamaForCausalLM.from_pretrained(
    path,
    device_map='mps',            # 'cuda' para graficas externas
    torch_dtype=torch.bfloat16
)

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(path)


# Deactivate gradients on parameters
for param in model.parameters():
    param.requires_grad = False

# Optionally enable gradient checkpointing (2x forward pass)
model.train()
model.gradient_checkpointing_enable()


# Define the prompt

# prompt = """Clinical note: 78-year-old right-handed retired schoolteacher, 12 years of education, brought in by her daughter for evaluation of progressive memory complaints.
# History of present illness: Over the past two to three years the family has noticed gradually worsening forgetfulness with an insidious onset and no abrupt decline. She repeats the same questions within minutes, forgets recent conversations and family visits, and has missed several medical appointments despite reminders. She misplaces objects around the house and has accused relatives of moving them. Six months ago she got lost driving home from a supermarket she had used for years and has not driven since. She occasionally has trouble finding words and substitutes general terms for specific nouns. Remote memory for events from decades ago remains comparatively preserved.
# Functional status: Her daughter took over the household bills after several went unpaid and a utility was disconnected. Cooking is now limited to reheating prepared food, as she left a pot on the stove twice. She requires supervision and a weekly pillbox for her medication. She continues to bathe, dress, groom and feed herself independently, and remains continent. She no longer uses the telephone to make calls unaided.
# Behaviour and mood: The family reports apathy and reduced participation in her church group. There is mild evening restlessness but no visual hallucinations, no delusions beyond the misplacement accusations, and no aggression. Sleep is fragmented. There is no history of depression, and she denies sadness on direct questioning.
# Past medical history: Hypertension, well controlled. Hypothyroidism on stable replacement. No history of stroke, transient ischaemic attack, head trauma or seizures. No alcohol or tobacco use. Family history is notable for a mother with late-life memory loss.
# Examination: Alert and cooperative. Speech is fluent with occasional word-finding pauses. No focal motor or sensory deficits, no tremor, no gait apraxia, normal gait and no history of falls. Cranial nerves intact.
# Cognitive testing: MMSE 19/30, with points lost on orientation to time and place, delayed recall and serial subtraction. Clock drawing is abnormal with disorganised number placement. Verbal fluency is reduced.
# Laboratory and imaging: Vitamin B12, TSH, complete blood count, electrolytes, renal and hepatic function all within normal limits. Non-contrast head CT shows generalised cortical atrophy with hippocampal predominance and no acute infarct, haemorrhage or mass lesion.
# Question: Classify the patient's dementia severity. Answer with exactly one word: moderate, none, mild or severe. Do not write a sentence.
# Answer (one word):"""

#Si no dejamos una repsuesta libre, sino que dejamos iniciada la repsuesta par que la complete con lo que queremos, tendremos una mejor clasificacion, si le damos una seria de respuestas posible, el modelo suele tomar la primera de la lista como la correcta.

prompt = """Clinical note: 78-year-old right-handed retired schoolteacher, 12 years of education, brought in by her daughter for evaluation of progressive memory complaints.
History of present illness: Over the past two to three years the family has noticed gradually worsening forgetfulness with an insidious onset and no abrupt decline. She repeats the same questions within minutes, forgets recent conversations and family visits, and has missed several medical appointments despite reminders. She misplaces objects around the house and has accused relatives of moving them. Six months ago she got lost driving home from a supermarket she had used for years and has not driven since. She occasionally has trouble finding words and substitutes general terms for specific nouns. Remote memory for events from decades ago remains comparatively preserved.
Functional status: Her daughter took over the household bills after several went unpaid and a utility was disconnected. Cooking is now limited to reheating prepared food, as she left a pot on the stove twice. She requires supervision and a weekly pillbox for her medication. She continues to bathe, dress, groom and feed herself independently, and remains continent. She no longer uses the telephone to make calls unaided.
Behaviour and mood: The family reports apathy and reduced participation in her church group. There is mild evening restlessness but no visual hallucinations, no delusions beyond the misplacement accusations, and no aggression. Sleep is fragmented. There is no history of depression, and she denies sadness on direct questioning.
Past medical history: Hypertension, well controlled. Hypothyroidism on stable replacement. No history of stroke, transient ischaemic attack, head trauma or seizures. No alcohol or tobacco use. Family history is notable for a mother with late-life memory loss.
Examination: Alert and cooperative. Speech is fluent with occasional word-finding pauses. No focal motor or sensory deficits, no tremor, no gait apraxia, normal gait and no history of falls. Cranial nerves intact.
Cognitive testing: MMSE 19/30, with points lost on orientation to time and place, delayed recall and serial subtraction. Clock drawing is abnormal with disorganised number placement. Verbal fluency is reduced.
Laboratory and imaging: Vitamin B12, TSH, complete blood count, electrolytes, renal and hepatic function all within normal limits. Non-contrast head CT shows generalised cortical atrophy with hippocampal predominance and no acute infarct, haemorrhage or mass lesion.
Question: What is the patient's dementia severity?
Answer: The patient's dementia severity is"""


# Get input embeddings
input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)

# --- Generar la respuesta completa (solo para leerla; no afecta la explicación LRP) ---
# monkey_patch solo modifica el backward, el forward es el del modelo original.
model.eval()                      # desactiva gradient checkpointing durante la generación
with torch.no_grad():
    gen_ids = model.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=100,       # ajustar según la longitud de la respuesta
        do_sample=False,          # greedy: el 1er token coincide con el argmax explicado abajo
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
answer_ids = gen_ids[0, input_ids.shape[1]:]
print("Respuesta completa:", repr(tokenizer.decode(answer_ids, skip_special_tokens=True)))
model.train()                     # volver al modo usado para el backward con checkpointing

input_embeds = model.get_input_embeddings()(input_ids)

# Inference
output_logits = model(inputs_embeds=input_embeds.requires_grad_(), use_cache=False).logits

# Take the maximum logit at last token position.
max_logits, max_indices = torch.max(output_logits[0, -1, :], dim=-1)
print("Explained token:", repr(tokenizer.decode(max_indices)))

# Backward pass (the relevance is initialized with the value of max_logits)
max_logits.backward()

# Obtain relevance.
relevance = (input_embeds.grad * input_embeds).float().sum(-1).detach().cpu()

# Guardar para inspección numérica (analyze_relevance.py)
torch.save({'input_ids': input_ids[0].cpu(), 'relevance': relevance[0], 'prompt': prompt},
           './attr_dementia_3B.pt')

tokens = clean_tokens(tokenizer.convert_ids_to_tokens(input_ids[0]))
tokens = [t.replace('Ċ', ' ') for t in tokens]

# 1) Prompt completo, normalizado por el máximo global (como en la doc)
r_full = relevance[0] / relevance[0].abs().max()
pdf_heatmap(tokens, r_full, path='./dementia_full_3B.pdf', backend='xelatex')

# 2) Solo la nota clínica, sin el token BOS, renormalizada dentro del span:
#    R_i / max_{j ∈ nota} |R_j|. Sin esto el heatmap de la nota es ilegible: el BOS
#    (attention sink) y las etiquetas de la lista de opciones fijan el máximo global.
n_note = len(tokenizer(prompt.split("\nQuestion:")[0], add_special_tokens=True).input_ids)
r_note = relevance[0, 1:n_note]
r_note = r_note / r_note.abs().max()
pdf_heatmap(tokens[1:n_note], r_note, path='./dementia_note_3B.pdf', backend='xelatex')


# python3 quickStart_dementia_min_3B_FResponse.py
# python3 analyze_relevance.py attr_dementia_3B.pt
