# Hybrid RAG & Retrieval Evaluation Benchmark (`hybrid-rag-eval-bench`)

A lightweight, reproducible benchmark demonstrating **Hybrid Retrieval (BM25 + Dense Embeddings + Reciprocal Rank Fusion)** and **Offline Relevance Evaluation Gates (`nDCG@10`, `MRR@10`, `Recall@10`)** for e-commerce product search.

## Architecture
1. **Sparse Retrieval (BM25):** Captures exact SKU/part-number matches and lexical term overlap.
2. **Dense Retrieval (BGE-M3 / Sentence Embeddings):** Captures semantic intent and synonyms.
3. **Reciprocal Rank Fusion (RRF):** Merges ranked lists using `score = sum(1 / (k + rank))` without requiring score calibration.
4. **Release Gate:** Automatically blocks model deployments unless `nDCG@10` improves by a configurable threshold over baseline.

## Quickstart
```bash
pip install -r requirements.txt
python eval_benchmark.py
```
