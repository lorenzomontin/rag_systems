"""Local RAG teaching app.

Learners upload documents, build the knowledge base, ask questions, and see
exactly which chunks the retriever fetched and what answer the model produced.
Everything runs locally: embeddings via sentence-transformers, answers via Ollama.
"""
import numpy as np
import requests
import gradio as gr
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"  # change here if you pulled a different model

embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ---------- Offline part: build the knowledge base ----------
def read_file(path):
    if path.lower().endswith(".pdf"):
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text, size, overlap):
    words = text.split()
    step = max(int(size) - int(overlap), 1)
    chunks = []
    for i in range(0, len(words), step):
        piece = words[i:i + int(size)]
        if piece:
            chunks.append(" ".join(piece))
    return chunks


def build_index(files, chunk_size, overlap):
    if not files:
        return None, "Please upload at least one document first."
    chunks = []  # (source, text)
    for f in files:
        path = getattr(f, "name", f)
        name = path.replace("\\", "/").split("/")[-1]
        for c in chunk_text(read_file(path), chunk_size, overlap):
            chunks.append((name, c))
    if not chunks:
        return None, "No text could be extracted from the uploaded files."
    vectors = embedder.encode([c for _, c in chunks], normalize_embeddings=True)
    state = {"chunks": chunks, "vectors": vectors}
    return state, f"Knowledge base ready: {len(chunks)} chunks from {len(files)} document(s)."


# ---------- Online part: retrieve and generate ----------
def call_llm(prompt):
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "Could not reach Ollama. Is it running? (Start the Ollama app or run `ollama serve`.)"
    except Exception as e:
        return f"Model error: {e}"


def ask(question, state, top_k, use_docs, flag_conflicts=False):
    if not question.strip():
        return "Please type a question.", []
    if not use_docs:
        return call_llm(question), []
    if not state:
        return "Please upload documents and click 'Build knowledge base' first.", []

    q_vec = embedder.encode([question], normalize_embeddings=True)[0] # retriever
    scores = state["vectors"] @ q_vec  # cosine similarity (vectors are normalized)
    top = np.argsort(-scores)[: int(top_k)]

    rows = [[rank + 1, state["chunks"][i][0], round(float(scores[i]), 3), state["chunks"][i][1]]
            for rank, i in enumerate(top)]
    context = "\n\n".join(f"[{r[0]}] (source: {r[1]}) {r[3]}" for r in rows) # prompt construnction 
    instructions = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you don't know."
    )
    if flag_conflicts:
        instructions += (
            " If different sources give different answers, do not pick one silently: "
            "mention both answers and name the source of each."
        )
    prompt = f"{instructions}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:" # prompt generation
    return call_llm(prompt), rows


def ask_and_show(question, state, top_k, use_docs, flag_conflicts):
    """Run ask() and show the question above the answer, since the box is cleared afterwards."""
    answer, rows = ask(question, state, top_k, use_docs, flag_conflicts)
    if question.strip():
        answer = f"Question: {question.strip()}\n\n{answer}"
    return answer, rows


# ---------- UI ----------
with gr.Blocks(title="RAG Explorer") as demo:
    gr.Markdown("# RAG Explorer\nUpload documents, build the knowledge base, then ask questions.")
    state = gr.State(None)

    with gr.Row():
        with gr.Column():
            files = gr.File(label="1. Upload documents (PDF, TXT, MD)", file_count="multiple",
                            file_types=[".pdf", ".txt", ".md"])
            with gr.Accordion("Advanced settings", open=False):
                chunk_size = gr.Slider(50, 500, value=150, step=10, label="Chunk size (words) - rebuild after changing")
                overlap = gr.Slider(0, 100, value=20, step=5, label="Chunk overlap (words) - rebuild after changing")
                top_k = gr.Slider(1, 10, value=3, step=1, label="Chunks to retrieve (top-k)")
                flag_conflicts = gr.Checkbox(value=False, label="Ask the model to point out conflicting sources")
            build_btn = gr.Button("2. Build knowledge base")
            status = gr.Textbox(label="Status", interactive=False)
        with gr.Column():
            question = gr.Textbox(label="3. Ask a question", lines=2)
            use_docs = gr.Checkbox(value=True, label="Use my documents (untick to see the model answer without them)")
            ask_btn = gr.Button("Ask")
            answer = gr.Textbox(label="Answer", lines=8, interactive=False)

    gr.Markdown("### Retrieved chunks (what the model was given)")
    table = gr.Dataframe(headers=["Rank", "Source", "Similarity", "Chunk text"],
                         wrap=True, interactive=False)

    build_btn.click(build_index, [files, chunk_size, overlap], [state, status])
    ask_btn.click(ask_and_show, [question, state, top_k, use_docs, flag_conflicts], [answer, table]).then(
        lambda: "", None, question)
    question.submit(ask_and_show, [question, state, top_k, use_docs, flag_conflicts], [answer, table]).then(
        lambda: "", None, question)

if __name__ == "__main__":
    demo.launch()
