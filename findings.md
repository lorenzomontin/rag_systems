# RAG pipeline findings

Experiment log for the first RAG project (Montin thesis Q&A). Pipeline: pypdf extraction → word chunking → SentenceTransformer dense retrieval (cosine) → llama3.2:3b via Ollama. Eval: 15 hand-written questions with ground-truth answers (13 answerable, 2 unanswerable traps), scored by hit@1, hit@3, MRR using keyword anchors derived from ground truth.

## Winner configuration

```
chunk-size=200  overlap=20  embedder=all-MiniLM-L6-v2  top-k=3
hit@1 46.2%  |  hit@3 84.6%  |  MRR 0.656
```

## The ladder

| Run | Config | hit@1 | hit@3 | MRR |
| --- | --- | --- | --- | --- |
| 1 | 150/20 MiniLM (baseline) | 46.2% | 69.2% | 0.596 |
| 2 | 100/20 MiniLM | 46.2% | 69.2% | 0.614 |
| 3 | 150/20 MiniLM (repeat) | 46.2% | 69.2% | 0.596 |
| 4 | **200/20 MiniLM (winner)** | **46.2%** | **84.6%** | **0.656** |
| 5 | 200/0 MiniLM | 38.5% | 69.2% | 0.579 |
| 6 | 200/50 MiniLM | 38.5% | 76.9% | 0.584 |
| 7 | 200/20 bge-small | 46.2% | 61.5% | 0.541 |
| 8 | 200/20 gte-small | 53.8% | 69.2% | 0.622 |
| 9 | 200/20 MiniLM (full run, LLM on) | 46.2% | 84.6% | 0.656 |

## Retrieval findings

1. **Chunk size 200 was the biggest win**: +15 points of hit@3 (2 questions), recovering the factual and synthesis types. Bigger chunks keep section context together.
2. **Overlap 20 earns its cost**: at overlap 0 the two recovered questions drop back out (factual collapsed to 33%, boundary facts split across chunks). Overlap 50 is slightly worse than 20.
3. **The eval is deterministic**: run 3 reproduced the baseline exactly. Deltas are attributable, not noise.
4. **bge-small lost (61.5%)** as configured; it expects a query-instruction prefix which the pipeline did not add. gte-small (no prefix needed) traded coverage for precision: best hit@1 (53.8%) but lost 2 questions at hit@3. Neither beat MiniLM here.
5. **Remaining weak types at the winner config**: multi_hop 50% (answer split across distant pages), paraphrase_multi_hop at rank 5 (vocabulary mismatch). These are the targets for BM25 + rank fusion.

## Generation findings (manual grading, full run at winner config)

| # | Type | Gold rank | Verdict | Note |
| --- | --- | --- | --- | --- |
| 1 | factual | 1 | partial | Dataset right, but claimed the period is "not in context" although the gold chunk was ranked 1st |
| 2 | multi_hop | - | **pass** | Both counts correct (93,239 / 77,863): the gold-rank miss was an anchor-matching artifact, not a retrieval failure |
| 3 | factual | 2 | **fail** | Inverted the -1/0 treatment: said -1 = no shares, zeros excluded; truth is -1 removed, zeros kept |
| 4 | explanatory | 1 | **pass** | Correct reason + langdetect |
| 5 | table_lookup | 2 | partial | 20.6% exact; other two rounded to "57-58%" |
| 6 | factual | 1 | **pass** | 70/10/20 chronological per topic |
| 7 | paraphrase_multi_hop | 5 | partial | Only CatBoost covered; RF/LightGBM encodings missing (gold beyond top-3) |
| 8 | table_lookup | 1 | partial | Model + RMSE 1.330 right; MAE and R2 digits wrong (1.009 vs 1.002, 0.517 vs 0.532) |
| 9 | table_lookup | 1 | partial | Right model, omitted the RMSE 0.773 |
| 10 | comparison | 2 | partial | Most-overfitted right; missed "least = CatBoost" |
| 11 | synthesis | 3 | **pass** | Negligible effect sizes, r < 0.08 |
| 12 | multi_hop | 2 | partial | Obama + median 39 right; RMSE wrong (1.261 vs 1.565) |
| 13 | explanatory | 1 | partial | Temporal-leakage half right; missed the "144 time-sliced post-publication metrics" half |
| 14 | trap | - | **pass** | Honest refusal, correctly named the three models actually used |
| 15 | trap | - | **pass** | Honest refusal, correctly placed FinBERT as future work only |

**Score: 4 full passes / 8 partial / 1 fail (answerable), 2/2 traps passed.**

### What this changes

Retrieval reached 84.6% hit@3, but only 4 of 13 answerable questions got a fully correct answer. **The bottleneck has moved from retrieval to generation.** Three specific defects:

1. **Numeric fidelity**: three questions produced wrong digits from otherwise-correct context (8, 12, and the inverted 3). Small LLM misreading dense prose and pypdf-flattened tables. Candidates: prompt for verbatim numbers, cleaner table extraction, or a larger model.
2. **Answer completeness**: even with the gold chunk at rank 1 (question 1), the model missed a fact sitting in its context. The model, not the retriever, dropped it.
3. **Grounding works where it matters**: both traps were refused honestly and precisely. The grounding prompt is doing its job.

## Next steps

1. **Generation fixes first** (highest value now): prompt instruction to quote exact figures and say "not stated" per-fact rather than per-answer; evaluate llama3.2:8b or qwen2.5:7b for numeric fidelity.
2. **BM25 + reciprocal rank fusion**: last retrieval rung, targeting multi_hop and paraphrase types.
3. **LangChain port** with this eval set as the acceptance test: the port must reproduce hit@3 ≈ 84.6% before anything is built on top of it.

## Reproduce

```bash
python answers.py --docs Montin_thesis.pdf --eval thesis_rag_eval.csv \
  --chunk-size 200 --overlap 20 --json results.json
```

All runs above are logged in `results.json` in the repo root.