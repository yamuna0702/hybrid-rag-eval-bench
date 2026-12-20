# Hybrid RAG & Retrieval Evaluation Benchmark (`hybrid-rag-eval-bench`)

A lightweight, reproducible **example** benchmark for e-commerce product search, demonstrating **Hybrid Retrieval (BM25 + Dense Embeddings + Reciprocal Rank Fusion)** and **Offline Relevance Evaluation Gates (`nDCG@10`, `MRR@10`, `Recall@10`)**. This repository is an offline example and benchmark; it is not a deployed production service.

## Architecture
1. **Sparse Retrieval (BM25):** Captures exact SKU/part-number matches and lexical term overlap.
2. **Dense Retrieval (BGE-M3 / Sentence Embeddings):** Captures semantic intent and synonyms.
3. **Reciprocal Rank Fusion (RRF):** Merges ranked lists using `score = sum(1 / (k + rank))` without requiring score calibration.
4. **Evaluation Gate (example):** Demonstrates how a configurable nDCG@10 threshold can be used to compare a candidate against a baseline. This repository is an offline benchmark example; it is not connected to the user's production deployment pipeline.

## Quickstart

```bash
pip install -r requirements.txt
python eval_benchmark.py
```
