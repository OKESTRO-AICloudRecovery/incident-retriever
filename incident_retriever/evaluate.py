"""검색 품질 평가: recall@k, MRR, nDCG@k 와 레이블 기반 leave-one-out 평가.

정답이 하나 이상인 질의마다 검색 결과 순위를 매기고 평균을 낸다. 사례 모음에 레이블(예: 장애 유형,
근본 원인 분류)이 있으면 각 사례를 질의로 삼아 자기 자신을 뺀 나머지에서 같은 레이블 사례를
찾는지(leave-one-out)로 리트리버 설정(융합 방식, 재순위화 가중치)을 비교할 수 있다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

from .hybrid_embed import HybridEmbedding
from .hybrid_search import Hit, HybridIndex


def recall_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """상위 k개 안에 든 정답 비율 (정답 수 기준)."""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """상위 k개 안에 정답이 하나라도 있으면 1."""
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """이진 관련도 nDCG@k."""
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


@dataclass
class EvalReport:
    n_queries: int
    k: int
    metrics: Dict[str, float]
    per_query: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {"n_queries": self.n_queries, "k": self.k, "metrics": self.metrics}


def evaluate_runs(runs: Iterable[tuple], k: int = 5) -> EvalReport:
    """runs: (query_id, 순위 목록, 정답 집합) 묶음 → 평균 지표. 정답이 없는 질의는 건너뛴다."""
    rows = []
    for qid, ranked, relevant in runs:
        rel = set(relevant)
        if not rel:
            continue
        ranked = list(ranked)
        rows.append({"query": qid, f"recall@{k}": recall_at_k(ranked, rel, k), f"hit@{k}": hit_at_k(ranked, rel, k),
                     "mrr": reciprocal_rank(ranked, rel), f"ndcg@{k}": ndcg_at_k(ranked, rel, k), "n_relevant": len(rel)})
    keys = [f"recall@{k}", f"hit@{k}", "mrr", f"ndcg@{k}"]
    n = len(rows)
    metrics = {key: round(sum(r[key] for r in rows) / n, 4) if n else 0.0 for key in keys}
    return EvalReport(n, k, metrics, rows)


def leave_one_out(index: HybridIndex, label: str | Callable[[Dict[str, object]], Optional[str]], k: int = 5,
                  rerank: bool = False, fusion: str = "rrf", alpha: float = 0.5, depth: int = 50,
                  queries: Optional[Dict[str, HybridEmbedding]] = None) -> EvalReport:
    """색인된 사례마다 그 사례를 질의로 삼아 같은 레이블의 다른 사례를 찾는지 평가한다.

    label: payload 키 이름 또는 payload → 레이블 함수. 레이블이 없거나 같은 레이블 사례가 없으면 건너뛴다.
    queries: 사례 id → 질의 임베딩. 레이블이 임베딩에도 쓰이는 필드(예: fault)라면 그 필드를 뺀 질의를
             넘겨야 정답이 질의에 새지 않는다. 없으면 색인된 임베딩을 그대로 질의로 쓴다.
    """
    get = (lambda p: p.get(label)) if isinstance(label, str) else label
    labels = {d: get(index.payload.get(d, {})) for d in index.docs}
    runs = []
    for d, emb in index.docs.items():
        lab = labels[d]
        if lab is None:
            continue
        relevant = {o for o, l in labels.items() if o != d and l == lab}
        q = queries.get(d, emb) if queries else emb
        hits: List[Hit] = index.search(q, k=depth, fusion=fusion, alpha=alpha, exclude=[d])
        if rerank:
            hits = index.rerank(hits, q)
        runs.append((d, [h.doc_id for h in hits], relevant))
    return evaluate_runs(runs, k)
