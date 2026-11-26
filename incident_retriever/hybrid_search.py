"""희소·밀집 결합 하이브리드 검색 및 재순위화 리트리버 모듈.

인시던트 사례의 하이브리드 임베딩을 색인해 질의와 유사한 사례를 찾는다.
  - 희소 검색: 필드 항에 대한 BM25 점수 (k1, b 조정 가능)
  - 밀집 검색: 밀집 벡터 코사인 유사도
  - 융합: 역순위 융합(RRF) 또는 정규화 선형 결합
  - 재순위화: 서비스·신호 집합 겹침(Jaccard)과 사례 최신성을 반영
색인은 문서 단위로 추가·삭제되며 전체 재구축 없이 증분 갱신된다. JSON으로 저장·복원한다.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

from .hybrid_embed import HybridEmbedding, cosine


@dataclass
class Hit:
    doc_id: str
    score: float
    sparse: float = 0.0
    dense: float = 0.0
    rerank: float = 0.0
    source: str = ""
    payload: Dict[str, object] = field(default_factory=dict)


class HybridIndex:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: Dict[str, HybridEmbedding] = {}
        self.payload: Dict[str, Dict[str, object]] = {}
        self.postings: Dict[str, Dict[str, float]] = {}   # term → {doc → weight}
        self.doc_len: Dict[str, float] = {}

    # ----------------------------------------------------------------- 증분 색인
    def add(self, doc_id: str, emb: HybridEmbedding, payload: Optional[Mapping[str, object]] = None) -> None:
        if doc_id in self.docs:
            self.remove(doc_id)
        self.docs[doc_id] = emb
        self.payload[doc_id] = dict(payload or {})
        self.payload[doc_id].setdefault("added_at", time.time())
        for t, w in emb.sparse.items():
            self.postings.setdefault(t, {})[doc_id] = w
        self.doc_len[doc_id] = sum(emb.sparse.values())

    def remove(self, doc_id: str) -> bool:
        emb = self.docs.pop(doc_id, None)
        if emb is None:
            return False
        self.payload.pop(doc_id, None)
        self.doc_len.pop(doc_id, None)
        for t in emb.sparse:
            p = self.postings.get(t)
            if p:
                p.pop(doc_id, None)
                if not p:
                    del self.postings[t]
        return True

    def __len__(self) -> int:
        return len(self.docs)

    # ----------------------------------------------------------------- 점수
    def bm25(self, query: Mapping[str, float]) -> Dict[str, float]:
        n = len(self.docs)
        if n == 0:
            return {}
        avgdl = sum(self.doc_len.values()) / n
        scores: Dict[str, float] = {}
        for t, qw in query.items():
            p = self.postings.get(t)
            if not p:
                continue
            idf = math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for d, tf in p.items():
                dl = self.doc_len[d]
                s = idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avgdl))
                scores[d] = scores.get(d, 0.0) + qw * s
        return scores

    def dense(self, query: Sequence[float]) -> Dict[str, float]:
        return {d: cosine(query, e.dense) for d, e in self.docs.items()}

    @staticmethod
    def _rrf(rankings: Iterable[Dict[str, float]], k: int = 60, weights: Optional[Sequence[float]] = None) -> Dict[str, float]:
        fused: Dict[str, float] = {}
        for i, r in enumerate(rankings):
            w = weights[i] if weights else 1.0
            for rank, (d, _) in enumerate(sorted(r.items(), key=lambda kv: -kv[1]), 1):
                fused[d] = fused.get(d, 0.0) + w / (k + rank)
        return fused

    @staticmethod
    def _minmax(s: Dict[str, float]) -> Dict[str, float]:
        if not s:
            return {}
        lo, hi = min(s.values()), max(s.values())
        return {d: (v - lo) / (hi - lo) if hi > lo else 1.0 for d, v in s.items()}

    def search(self, query: HybridEmbedding, k: int = 10, fusion: str = "rrf", alpha: float = 0.5,
               rrf_k: int = 60, exclude: Iterable[str] = ()) -> List[Hit]:
        sp = self.bm25(query.sparse)
        de = self.dense(query.dense)
        excl = set(exclude)
        if fusion == "rrf":
            fused = self._rrf([sp, de], rrf_k, [alpha, 1 - alpha])
        else:
            nsp, nde = self._minmax(sp), self._minmax(de)
            fused = {d: alpha * nsp.get(d, 0.0) + (1 - alpha) * nde.get(d, 0.0) for d in set(nsp) | set(nde)}
        hits = [Hit(d, round(s, 6), round(sp.get(d, 0.0), 4), round(de.get(d, 0.0), 4), payload=self.payload.get(d, {}))
                for d, s in fused.items() if d not in excl]
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    # ----------------------------------------------------------------- 재순위화
    @staticmethod
    def _jaccard(a: Set[str], b: Set[str]) -> float:
        return len(a & b) / len(a | b) if a or b else 0.0

    def rerank(self, hits: List[Hit], query: HybridEmbedding, w_overlap: float = 0.3, w_recency: float = 0.1,
               half_life_days: float = 90.0, now: Optional[float] = None) -> List[Hit]:
        """검색 점수에 서비스·신호 겹침과 최신성을 더해 다시 정렬한다."""
        now = now or time.time()
        q_svc = set(query.meta.get("services", []))
        q_sig = {s.rsplit("|", 1)[0] for s in query.meta.get("top_signals", [])}
        base = self._minmax({h.doc_id: h.score for h in hits})
        for h in hits:
            m = self.docs[h.doc_id].meta if h.doc_id in self.docs else {}
            d_svc = set(m.get("services", []))
            d_sig = {s.rsplit("|", 1)[0] for s in m.get("top_signals", [])}
            overlap = 0.5 * self._jaccard(q_svc, d_svc) + 0.5 * self._jaccard(q_sig, d_sig)
            age_days = max(now - float(h.payload.get("added_at", now)), 0.0) / 86400.0
            recency = 0.5 ** (age_days / half_life_days)
            h.rerank = round((1 - w_overlap - w_recency) * base.get(h.doc_id, 0.0) + w_overlap * overlap + w_recency * recency, 6)
        hits.sort(key=lambda h: -h.rerank)
        return hits

    # ----------------------------------------------------------------- 저장
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"k1": self.k1, "b": self.b,
                       "docs": {d: {"emb": e.to_dict(), "payload": self.payload[d]} for d, e in self.docs.items()}},
                      f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "HybridIndex":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        idx = cls(d.get("k1", 1.2), d.get("b", 0.75))
        for doc_id, v in d["docs"].items():
            idx.add(doc_id, HybridEmbedding.from_dict(v["emb"]), v.get("payload"))
        return idx
