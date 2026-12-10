"""End-to-end evaluation: retrieval metrics AND generated answers, one run.

evaluate.py measures retrieval only and expects an `expected_snippet` column.
This script reads the richer eval format directly:

    id,question,ground_truth,pdf_pages,section,type,answerable

For every question it retrieves the top-k chunks (same pipeline as app.py),
finds the rank of the gold chunk, asks Ollama for an answer, and writes
answers.csv with question, model answer and ground truth side by side.
Retrieval metrics (hit@1, hit@k, MRR) are printed overall and per question
type, so you can see WHICH kind of question your pipeline fails on.

Gold matching, in order of preference:
    1. an `expected_snippet` column (verbatim phrase): exact match;
    2. keyword anchors derived from `ground_truth`: numbers, percentages,
       capitalized terms and words of length >= 7, with stopwords removed.
       A chunk counts as gold when it contains at least half of the anchors.
       A heuristic: a miss is a soft signal, not proof.

Rows with answerable=no are not scored for retrieval (there is no gold chunk
to find). Their model answers still land in answers.csv, so you can check
whether the app admits ignorance instead of hallucinating.

Examples:
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv --no-llm
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv --chunk-size 200 --top-k 4
    python answers.py --docs thesis.pdf --eval thesis_rag_eval.csv --retriever hybrid --no-llm

Requirements: pypdf, sentence-transformers, numpy, requests. Ollama with
`llama3.2:3b` pulled, unless you pass --no-llm (retrieval-only, fast).
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

OLLAMA_URL = "http://localhost:11434/api/chat"
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}

# Common words that say nothing about WHERE an answer lives.
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "was", "were", "is", "are", "be", "been", "being", "by", "as", "at",
    "from", "that", "this", "these", "those", "not", "only", "than", "then",
    "when", "where", "which", "while", "so", "such", "both", "each", "more",
    "most", "other", "some", "any", "all", "into", "over", "under",
    "between", "during", "after", "before", "above", "below", "up", "down",
    "out", "off", "again", "further", "once", "here", "there", "its", "it",
    "they", "them", "their", "we", "our", "you", "your", "he", "she", "his",
    "her", "do", "does", "did", "have", "has", "had", "will", "would", "can",
    "could", "should", "may", "might", "must", "also", "however", "therefore",
    "instead", "across", "within", "without", "per", "via", "one", "two",
    "three", "four", "five", "using", "used", "use", "based", "data",
    "dataset", "datasets", "model", "models", "thesis", "article",
    "articles", "results", "result", "value", "values", "table", "section",
    "chapter", "test", "training", "validation", "the",
}

# Superscripts to plain digits, so 'R²' in the PDF matches 'R2' in the answer.
SUPERSCRIPTS = {"²": "2", "³": "3", "¹": "1", "⁰": "0"}


# ---------- Pipeline (same functions as app.py) ----------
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
    for i, text in enumerate(chunks[:5]):
        print(f"\n--- CHUNK {i} ---")
        print(text)
    return chunks


def collect_documents(items):
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in DOCUMENT_EXTENSIONS))
        elif p.is_file():
            paths.append(p)
        else:
            sys.exit(f"Could not find: {item}")
    if not paths:
        sys.exit("No PDF, TXT or MD documents found in the given paths.")
    return paths


def build_index(paths, size, overlap, embedder):
    chunks = []  # (source, text)
    for p in paths:
        for c in chunk_text(read_file(str(p)), size, overlap):
            chunks.append((p.name, c))
    if not chunks:
        sys.exit("No text could be extracted from the given documents.")
    vectors = embedder.encode([t for _, t in chunks], normalize_embeddings=True)
    # Normalized copies of every chunk, for anchor matching.
    chunks_norm = [normalize(t) for _, t in chunks]
    return chunks, vectors, chunks_norm


def retrieve(question, vectors, embedder, k, prefix=""):
    """Indices of the k chunks with the highest cosine similarity.
    `prefix` is prepended to the QUESTION before embedding (never to the
    documents): bge-style models are trained to expect a query instruction
    such as 'Represent this sentence for searching relevant passages: '."""
    q_vec = embedder.encode([prefix + question], normalize_embeddings=True)[0]
    scores = vectors @ q_vec
    return np.argsort(-scores)[:k]


# ---------- BM25 (lexical) retrieval ----------
BM25_K1 = 1.5   # term-frequency saturation: the 10th repetition adds little
BM25_B = 0.75   # length normalization: long chunks don't win by being long


def bm25_tokenize(text):
    """Lowercase word tokens, digits kept: '93,239' and 'CatBoost' both match."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25(chunks):
    """Pure-python BM25 index over all chunks: tokenized documents, inverse
    document frequencies, and average document length. No extra dependency."""
    doc_tokens = [bm25_tokenize(t) for _, t in chunks]
    df = {}
    for tokens in doc_tokens:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    n_docs = len(doc_tokens)
    idf = {t: math.log((n_docs - d + 0.5) / (d + 0.5) + 1.0) for t, d in df.items()}
    avgdl = sum(len(t) for t in doc_tokens) / max(len(doc_tokens), 1)
    return doc_tokens, idf, avgdl


def retrieve_bm25(question, bm25_index, k):
    """Indices of the k chunks with the highest BM25 score for the question.
    BM25 rewards exact term matches, especially rare ones: '77,863',
    'CatBoost', 'langdetect'. It cannot bridge vocabulary differences, which
    is exactly what the dense retriever is good at."""
    doc_tokens, idf, avgdl = bm25_index
    q_terms = bm25_tokenize(question)
    scores = []
    for tokens in doc_tokens:
        score, dl = 0.0, len(tokens)
        for term in q_terms:
            if term not in idf:
                continue
            tf = tokens.count(term)
            score += idf[term] * tf * (BM25_K1 + 1) / (
                tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
        scores.append(score)
    return np.argsort(-np.array(scores))[:k]


def fuse_ranks(dense_order, bm25_order, k, rrf_k=60):
    """Reciprocal Rank Fusion: score(chunk) = sum of 1/(60 + rank) across both
    retrievers. Merges two ranked lists without comparing raw scores (BM25
    and cosine live on different scales). One retriever being very sure beats
    two being lukewarm."""
    fused = defaultdict(float)
    for order in (dense_order, bm25_order):
        for rank, i in enumerate(order, start=1):
            fused[i] += 1.0 / (rrf_k + rank)
    best = sorted(fused.items(), key=lambda item: -item[1])
    return [i for i, _ in best[:k]]


# ---------- Gold matching ----------
def normalize(text):
    """Lowercase, superscripts to digits, drop thousands separators:
    '93,239' then matches '93239'-style text and 'R²' matches 'R2'."""
    for sup, digit in SUPERSCRIPTS.items():
        text = text.replace(sup, digit)
    return text.lower().replace(",", "")


def extract_anchors(ground_truth):
    """Distinctive tokens of the expected answer: numbers, percentages,
    capitalized terms, and long words that are not stopwords."""
    anchors = set()
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'+%./-]*", ground_truth):
        low = tok.lower()
        if low in STOPWORDS:
            continue
        if any(c.isdigit() for c in tok) or tok[0].isupper() or len(low) >= 7:
            anchors.add(normalize(tok))
    return sorted(anchors)


def anchor_in(anchor, chunk_norm):
    """Whole-token match, so 'r2' does not fire inside '2016'."""
    return re.search(r"(?<!\w)" + re.escape(anchor) + r"(?!\w)", chunk_norm) is not None


def rank_of_gold(order, gold, chunks_norm):
    """Rank (1-based) of the first chunk in `order` (a retriever's ranked
    chunk indices) containing the gold signal, or None. `gold` is a snippet
    string or a list of anchors."""
    for rank, i in enumerate(order, start=1):
        if isinstance(gold, str):  # verbatim snippet: exact match
            if normalize(gold) in chunks_norm[i]:
                return rank
        else:  # anchors: at least half of them must appear
            hits = sum(anchor_in(a, chunks_norm[i]) for a in gold)
            if hits * 2 >= len(gold):
                return rank
    return None


# ---------- Generation ----------
def call_llm(prompt, model):
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": model,
                  "messages": [{"role": "user", "content": prompt}],
                  "stream": False},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception:
        return None


def make_prompt(question, rows, flag_conflicts=False):
    context = "\n\n".join(
        f"[{rank + 1}] (source: {source}) {text}" for rank, (source, text) in enumerate(rows)
    )
        #"Answer the question using only the context below. "
        #"If the context does not contain the answer, say you don't know.""
    instructions = (
        "Answer the question using only the context below. "
        "Quote numbers exactly as they appear in the context, digit for digit. "
        "If a specific fact is not stated in the context, say 'not stated in the context' for that fact. "
        "Do not guess. If the context does not contain the answer at all, say you don't know."
    )

    if flag_conflicts:
        instructions += (" If different sources give different answers, do not pick one "
                         "silently: mention both answers and name the source of each.")
    return f"{instructions}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


# ---------- Report ----------
def print_metrics(scored, top_k):
    if not scored:
        print("\nNo scored questions (nothing answerable, or no anchors extracted).")
        return
    ranks = [r["rank"] for r in scored]
    n = len(ranks)
    hit1 = sum(r == 1 for r in ranks) / n
    hitk = sum(r is not None and r <= top_k for r in ranks) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"\n=== Retrieval ({n} scored questions) ===")
    print(f"hit@1: {hit1:.0%}   hit@{top_k}: {hitk:.0%}   MRR: {mrr:.3f}")
    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r["rank"])
    print("per question type:")
    for qtype, ranks in sorted(by_type.items()):
        t = len(ranks)
        tk = sum(r is not None and r <= top_k for r in ranks) / t
        tm = sum(1 / r for r in ranks if r) / t
        print(f"  {qtype:<20} n={t}   hit@{top_k}: {tk:.0%}   MRR: {tm:.3f}")
    return {"questions": n, "hit@1": hit1, f"hit@{top_k}": hitk, "mrr": mrr}


def append_history(json_path, entry):
    """Append this run's metrics to a JSON history file, so every pipeline
    change is a diff against previous runs instead of a memory exercise."""
    path = Path(json_path)
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    history.append(entry)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nAppended this run to {path}.")


# ---------- Main ----------
def load_eval(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"No rows in {path}.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--docs", nargs="+", required=True,
                    help="documents or directories (PDF, TXT, MD)")
    ap.add_argument("--eval", required=True,
                    help="CSV: id,question,ground_truth[,type,answerable,expected_snippet,...]")
    ap.add_argument("--out", default="answers.csv",
                    help="output CSV with question, model answer, ground truth")
    ap.add_argument("--chunk-size", type=int, default=150)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--embedder", default="all-MiniLM-L6-v2")
    ap.add_argument("--query-prefix", default="",
                    help="prepended to each question before embedding, e.g. "
                         "'Represent this sentence for searching relevant passages: ' for bge models")
    ap.add_argument("--llm", default="llama3.2:3b", help="Ollama model for answers")
    ap.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="dense",
                    help="dense: embeddings only; bm25: lexical only; "
                         "hybrid: both merged with reciprocal rank fusion")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip generation: retrieval metrics only, no Ollama needed")
    ap.add_argument("--json",
                    help="append this run's metrics to a JSON history file")
    args = ap.parse_args()

    doc_paths = collect_documents(args.docs)
    eval_rows = load_eval(args.eval)
    embedder = SentenceTransformer(args.embedder)
    chunks, vectors, chunks_norm = build_index(doc_paths, args.chunk_size, args.overlap, embedder)
    print(f"Indexed {len(chunks)} chunks from {len(doc_paths)} document(s).")
    bm25_index = build_bm25(chunks)
    print(f"Retriever: {args.retriever}.")

    def get_order(question, depth=10):
        """Ranked chunk indices for a question, by the chosen retriever."""
        dense = retrieve(question, vectors, embedder, depth, args.query_prefix)
        if args.retriever == "dense":
            return list(dense)
        lexical = retrieve_bm25(question, bm25_index, depth)
        if args.retriever == "bm25":
            return list(lexical)
        return fuse_ranks(dense, lexical, depth)

    scored, traps, out_rows, llm_unreachable = [], [], [], False
    for idx, row in enumerate(eval_rows, start=1):
        question = (row.get("question") or "").strip()
        if not question:
            continue
        rid = (row.get("id") or str(idx)).strip()
        qtype = (row.get("type") or "general").strip()
        ground_truth = (row.get("ground_truth") or "").strip()
        answerable = (row.get("answerable") or "yes").strip().lower() != "no"
        snippet = (row.get("expected_snippet") or "").strip() or None
        gold = snippet if snippet else (extract_anchors(ground_truth) if ground_truth else [])
        if not answerable:
            gold = []

        order = get_order(question)
        rank = None
        if gold:
            rank = rank_of_gold(order, gold, chunks_norm)

        model_answer = ""
        if not args.no_llm:
            context_rows = [chunks[i] for i in order[:args.top_k]]
            answer = call_llm(make_prompt(question, context_rows), args.llm)
            if answer is None:
                llm_unreachable = True
                model_answer = "(Ollama unreachable: run `ollama serve`, or use --no-llm)"
            else:
                model_answer = answer

        out_rows.append({
            "id": rid, "question": question, "type": qtype,
            "answerable": "yes" if answerable else "no",
            "gold_rank": rank if rank is not None else "-",
            "model_answer": model_answer, "ground_truth": ground_truth,
            "pdf_pages": (row.get("pdf_pages") or "").strip(),
        })

        if not answerable:
            traps.append(rid)
        elif gold:
            scored.append({"type": qtype, "rank": rank})
        else:
            print(f"  note: question {rid} not scored: no expected_snippet and "
                  "no anchors could be derived from ground_truth.")

    if llm_unreachable:
        print("Warning: could not reach Ollama; answers left as placeholders. "
              "Metrics are unaffected.")

    metrics = print_metrics(scored, args.top_k)

    if traps:
        print(f"\n=== Traps (answerable=no): questions {', '.join(traps)} ===")
        print("Not scored for retrieval. Open answers.csv and check whether the "
              "model admitted ignorance instead of hallucinating an answer.")

    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nWrote {len(out_rows)} rows to {out_path} "
          "(question, model answer and ground truth side by side).")

    if args.json and metrics:
        append_history(args.json, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": (f"chunk-size={args.chunk_size},overlap={args.overlap},"
                       f"top-k={args.top_k},embedder={args.embedder},"
                       f"retriever={args.retriever},"
                       f"llm={'off' if args.no_llm else args.llm},"
                       f"prefix={'on' if args.query_prefix else 'off'}"),
            **metrics,
        })


if __name__ == "__main__":
    main()