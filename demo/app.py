"""NyayaRAG demo: one UI, two ways to run the model.

Tabs:
- Understand a document: upload a legal document, get a plain-language explanation.
- Predict an appeal: the NyayaRAG research prompt (CaseText + Statutes).

Backends:
- Local (Ollama): the model runs on this computer. No API key.
- Hosted (Hugging Face): the model runs on Hugging Face's servers. Needs HF_TOKEN.

Run:  python app.py   then open http://localhost:7860
"""

import os
import re

import gradio as gr
import requests
from huggingface_hub import InferenceClient

import similar
from document import NeedsOCR, extract_text, shorten

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.1:8b"
HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# How much text the model can read at once (in tokens). Kept the same for every
# request so Ollama doesn't have to reload the model between tabs.
CONTEXT_TOKENS = 8192
# Roughly 5,000 tokens of document, leaving room for instructions and the answer.
MAX_DOC_CHARS = 20000

# Same few-shot prompt as code/2.CaseText_Statutes/inference_single.py
# (CaseText + Statutes had the best accuracy in the paper: 67.07%)
PROMPT_TEMPLATE = """You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided summary of the case and relevant statutes. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) based on the case proceedings and the applicable legal provisions provided below.

### Example 1:
Case proceedings: "The defendant was convicted for assaulting a police officer during a protest. The incident was recorded on CCTV footage."
Relevant statutes: "Section 96 of the Indian Penal Code (IPC) states that an act done in self-defense is not an offense if there is a reasonable apprehension of harm."
##PREDICTION: 0
##EXPLANATION: The appeal is rejected because while self-defense is a valid legal argument under Section 96 IPC, there is insufficient evidence to prove that the defendant's response was proportional or necessary to prevent harm.

### Example 2:
Case proceedings: "The defendant was accused of embezzling funds from a charity. An audit revealed the misappropriation of large sums of money."
Relevant statutes: "Section 405 of the IPC defines criminal breach of trust as dishonest misappropriation or conversion of entrusted property."
##PREDICTION: 1
##EXPLANATION: The appeal is accepted because, under Section 405 IPC, failing to account for entrusted funds constitutes a breach of trust, and the defendant could not provide a legitimate explanation for the missing money.

### Now, evaluate the following case:

Case proceedings: {case_text}

Relevant statutes: {statutes}

Provide your judgment by strictly following this format:

   ##PREDICTION: [Insert your prediction here]
   ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]

Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation. Do not hallucinate/repeat the same sentence again and again.
"""

SAMPLE_CASE = (
    "The appellant was convicted under Section 302 IPC for murder based solely on "
    "circumstantial evidence. The prosecution relied on the 'last seen together' theory, "
    "but the gap between when the appellant was last seen with the deceased and the time "
    "of death was nearly four days. No recovery of the weapon was made, and the motive "
    "alleged was weak. The High Court upheld the conviction. The appellant argues that "
    "the chain of circumstances is incomplete."
)
SAMPLE_STATUTES = "Section 302 IPC – Punishment for murder."

EXPLAIN_PROMPT = """You are helping an ordinary person in India who has no legal training understand a legal document. Read the document below and explain it in simple, everyday English. Use short sentences. Avoid legal jargon; if a legal term must appear, explain it in brackets.

Rules:
- Use only information that is in the document. If something is not mentioned, write "Not mentioned in the document." Never invent names, dates, amounts or section numbers.
- Do not predict whether anyone will win or lose.

Write your answer in exactly this format, using these headings:

### 📄 What is this document?
(One or two sentences: what type of document it is, such as a court judgment, FIR, legal notice or agreement, and who issued it.)

### 👥 Who is involved?
(Each person or organisation and their role, as a bullet list.)

### 📖 What is it about?
(What happened, in 3 to 6 simple bullet points.)

### ⚖️ What was decided or demanded?
(The decision, order, demand or claim in the document.)

### 📅 Important dates, deadlines and amounts
(Bullet list. Clearly point out any deadline the reader must act by. If there is none, say so.)

### 📌 What this means for you
(What this practically means for the person receiving the document, and general next steps such as replying before a deadline, consulting a lawyer, or contacting the District Legal Services Authority for free legal aid.)

### 📚 Legal words explained
(Each legal term or law section used in the document, with a one-line simple meaning.)

Document:
\"\"\"
{document}
\"\"\"
"""

DISCLAIMER = (
    "\n\n---\n⚠️ *This is an AI explanation to help you understand the document. "
    "It can make mistakes and is not legal advice. For your situation, talk to a lawyer "
    "or your District Legal Services Authority (free legal aid).*"
)


def ask_ollama(prompt, temperature, max_tokens):
    # Ollama is a program on your computer; we talk to it over localhost.
    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.9,
                    "num_predict": max_tokens,
                    "num_ctx": CONTEXT_TOKENS,
                },
            },
            timeout=1200,
        )
    except requests.ConnectionError:
        raise gr.Error("Ollama isn't running. Start it with `ollama serve` (or open the Ollama app).")
    if r.status_code == 404:
        raise gr.Error(f"Model not downloaded yet. Run: ollama pull {OLLAMA_MODEL}")
    r.raise_for_status()
    return r.json()["message"]["content"]


def ask_huggingface(prompt, temperature, max_tokens):
    # Sends the prompt over the internet to Hugging Face, which runs the model.
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise gr.Error("Set HF_TOKEN first: export HF_TOKEN=hf_xxx (from huggingface.co/settings/tokens)")
    client = InferenceClient(model=HF_MODEL, token=token)
    resp = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
    )
    return resp.choices[0].message.content


def ask(backend, prompt, temperature, max_tokens):
    if backend.startswith("Local"):
        return ask_ollama(prompt, temperature, max_tokens)
    return ask_huggingface(prompt, temperature, max_tokens)


def explain_document(backend, file_path, pasted_text):
    # Step 1: get the text out of the document.
    if file_path:
        try:
            text, how = extract_text(file_path)
        except (NeedsOCR, ValueError) as e:
            raise gr.Error(str(e))
    elif pasted_text.strip():
        text, how = pasted_text.strip(), "Used the pasted text."
    else:
        raise gr.Error("Upload a document or paste its text.")

    if len(text) < 30:
        raise gr.Error("Couldn't find readable text in this document. If it's a photo, try a clearer one.")

    doc_for_model, was_shortened = shorten(text, MAX_DOC_CHARS)
    if was_shortened:
        how += f" The document is long ({len(text):,} characters), so the middle part was skipped."

    steps = f"**How the document was read:** {how}"

    # Step 2: find similar real cases. This is fast, so show it straight away
    # while the model is still writing the explanation.
    similar_md = similar_cases(text)
    yield "*Writing the explanation... on the local model this takes a few minutes.*", steps, text, similar_md

    # Step 3: ask the model for a plain-language explanation.
    # Low temperature: we want it to stick closely to what the document says.
    answer = ask(backend, EXPLAIN_PROMPT.format(document=doc_for_model), temperature=0.2, max_tokens=1000)
    yield answer.strip() + DISCLAIMER, steps, text, similar_md


def similar_cases(text):
    if not similar.is_ready():
        return "*Similar cases aren't available yet: run `python build_index.py` once to build the case database.*"
    return similar.as_markdown(similar.find_similar(text, k=5))


def predict(backend, case_text, statutes):
    if not case_text.strip():
        raise gr.Error("Enter a case summary.")
    prompt = PROMPT_TEMPLATE.format(
        case_text=case_text.strip(),
        statutes=statutes.strip() or "None",
    )

    # Same generation settings as the research scripts (temperature 0.7, 750 tokens).
    raw = ask(backend, prompt, temperature=0.7, max_tokens=750)

    pred = re.search(r"##PREDICTION:\s*([01])", raw)
    expl = re.search(r"##EXPLANATION:\s*(.*)", raw, re.S)
    if pred:
        verdict = "✅ Appeal ACCEPTED (1)" if pred.group(1) == "1" else "❌ Appeal REJECTED (0)"
    else:
        verdict = "⚠️ Model didn't follow the format (see raw output)"
    explanation = expl.group(1).strip() if expl else raw

    return f"## {verdict}", explanation, f"Answered by: {backend}", raw, similar_cases(case_text)


with gr.Blocks(title="NyayaRAG Demo") as demo:
    gr.Markdown(
        "# ⚖️ NyayaRAG\n"
        "Understand Indian legal documents in simple language. "
        "Research demo only, not legal advice."
    )
    backend = gr.Radio(
        ["Local (Ollama)", "Hosted (Hugging Face API)"],
        value="Local (Ollama)",
        label="Where should the model run?",
    )

    with gr.Tab("📄 Understand a document"):
        with gr.Row():
            with gr.Column():
                doc_file = gr.File(
                    label="Upload a legal document (PDF, photo or .txt)",
                    file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt"],
                    type="filepath",
                )
                doc_text = gr.Textbox(label="...or paste the text here", lines=8)
                explain_btn = gr.Button("Explain in simple words", variant="primary")
                gr.Markdown("*On the local model this takes a few minutes; please wait.*")
            with gr.Column():
                doc_steps = gr.Markdown()
                doc_answer = gr.Markdown()
                with gr.Accordion("Text read from the document (check it's correct)", open=False):
                    doc_extracted = gr.Textbox(lines=12, show_label=False)
        doc_similar = gr.Markdown()

        explain_btn.click(
            explain_document,
            [backend, doc_file, doc_text],
            [doc_answer, doc_steps, doc_extracted, doc_similar],
        )

    with gr.Tab("⚖️ Predict an appeal"):
        gr.Markdown(
            "Predict whether an Indian Supreme Court appeal is accepted or rejected "
            "(the NyayaRAG research prompt; about 67% accurate in the paper)."
        )
        with gr.Row():
            with gr.Column():
                case_text = gr.Textbox(label="Case summary", lines=8, value=SAMPLE_CASE)
                statutes = gr.Textbox(label="Relevant statutes (optional)", lines=2, value=SAMPLE_STATUTES)
                btn = gr.Button("Predict", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                explanation = gr.Textbox(label="Explanation", lines=10)
                timing = gr.Markdown()
                with gr.Accordion("Raw model output", open=False):
                    raw = gr.Textbox(lines=10, show_label=False)
        pred_similar = gr.Markdown()

        btn.click(predict, [backend, case_text, statutes], [verdict, explanation, timing, raw, pred_similar])

if __name__ == "__main__":
    demo.launch()
