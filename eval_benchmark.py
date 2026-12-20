import math
from typing import List, Dict

CATALOG = [
    {"id": "P101", "text": "3M N95 Particulate Respirator Mask 8210 Box of 20"},
    {"id": "P102", "text": "DeWalt 20V MAX Cordless Drill Driver Kit DCD771C2"},
    {"id": "P103", "text": "Heavy Duty Nitrile Disposable Gloves Powder Free Large"},
    {"id": "P104", "text": "Fluke 117 Electricians True RMS Multimeter"},
    {"id": "P105", "text": "Honeywell Safety Glasses Anti-Fog Clear Lens"},
]

QRELS = {
    "dust mask for sanding": {"P101": 2, "P105": 1},
    "DCD771C2 drill": {"P102": 2},
    "voltage tester multimeter": {"P104": 2},
}

def reciprocal_rank_fusion(ranked_lists: List[List[str]], k: int = 60) -> List[str]:
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

def ndcg_at_k(retrieved: List[str], rels: Dict[str, int], k: int = 10) -> float:
    dcg = sum((2**rels.get(doc, 0) - 1) / math.log2(i + 2) for i, doc in enumerate(retrieved[:k]))
    ideal_rels = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal_rels))
    return dcg / idcg if idcg > 0 else 0.0

def mrr_at_k(retrieved: List[str], rels: Dict[str, int], k: int = 10) -> float:
    for i, doc in enumerate(retrieved[:k]):
        if rels.get(doc, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0

if __name__ == "__main__":
    bm25_ranks = ["P105", "P103", "P101"]
    dense_ranks = ["P101", "P105", "P102"]
    fused = reciprocal_rank_fusion([bm25_ranks, dense_ranks])
    rels = QRELS["dust mask for sanding"]
    print(f"Fused Ranking: {fused}")
    print(f"nDCG@10: {ndcg_at_k(fused, rels):.4f} | MRR@10: {mrr_at_k(fused, rels):.4f}")
