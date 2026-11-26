"""관측 데이터 유형별 Expert 리트리버 오케스트레이션 및 검색 결과 후처리 모듈.

메트릭·로그·트레이스·인시던트 티켓처럼 유형별로 따로 색인된 Expert 리트리버의 결과를 가중 역순위 융합으로
합치고, 관련성 필터링(상위 점수 대비 비율)·근사 중복 제거(문자 n-gram Jaccard)·동적 컨텍스트 윈도우
관리(토큰 예산 안에서 우선순위 순 적재와 머리 부분 절단)를 수행해 LLM 프롬프트에 넣을 컨텍스트를 만든다.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from .hybrid_embed import HybridEmbedding
from .hybrid_search import Hit, HybridIndex

_WORD = re.compile(r"[A-Za-z0-9_./:+-]+")
_CJK = re.compile(r"[ㄱ-ㆎ가-힣一-鿿]")


def estimate_tokens(text: str) -> int:
    return int(math.ceil(len(_WORD.findall(text)) * 1.3 + len(_CJK.findall(text)) + len(re.findall(r"[^\w\s]", text)) * 0.5))


class ExpertRetriever:
    """관측 데이터 유형 하나를 담당하는 리트리버 (자기 색인 + 가중치)."""

    def __init__(self, source: str, index: HybridIndex, weight: float = 1.0, fusion: str = "rrf", alpha: float = 0.5):
        self.source, self.index, self.weight = source, index, weight
        self.fusion, self.alpha = fusion, alpha

    def retrieve(self, query: HybridEmbedding, k: int = 10, exclude: Iterable[str] = ()) -> List[Hit]:
        hits = self.index.search(query, k, self.fusion, self.alpha, exclude=exclude)
        hits = self.index.rerank(hits, query)
        for h in hits:
            h.source = self.source
        return hits


class RetrievalOrchestrator:
    """Expert 리트리버들의 결과를 가중 RRF로 통합한다."""

    def __init__(self, experts: Sequence[ExpertRetriever], rrf_k: int = 60):
        self.experts = {e.source: e for e in experts}
        self.rrf_k = rrf_k

    def retrieve(self, queries: Mapping[str, HybridEmbedding], k: int = 10, per_expert_k: int = 20,
                 exclude: Iterable[str] = ()) -> List[Hit]:
        fused: Dict[str, Hit] = {}
        for source, q in queries.items():
            ex = self.experts.get(source)
            if ex is None:
                continue
            for rank, h in enumerate(ex.retrieve(q, per_expert_k, exclude), 1):
                key = f"{source}:{h.doc_id}"
                contrib = ex.weight / (self.rrf_k + rank)
                if key in fused:
                    fused[key].score += contrib
                else:
                    fused[key] = Hit(h.doc_id, contrib, h.sparse, h.dense, h.rerank, source, dict(h.payload))
        out = sorted(fused.values(), key=lambda h: -h.score)
        for h in out:
            h.score = round(h.score, 6)
        return out[:k]


# --------------------------------------------------------------------------- 후처리
def filter_relevance(hits: List[Hit], min_ratio: float = 0.35, min_abs: Optional[float] = None, key: str = "score") -> List[Hit]:
    """상위 점수 대비 비율(및 절대 하한) 미만의 결과를 버린다."""
    if not hits:
        return []
    top = max(getattr(h, key) for h in hits)
    out = [h for h in hits if getattr(h, key) >= top * min_ratio and (min_abs is None or getattr(h, key) >= min_abs)]
    return out


def shingles(text: str, n: int = 3) -> Set[str]:
    t = " ".join(str(text).lower().split())
    return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def deduplicate(hits: List[Hit], text_of: Optional[Callable[[Hit], str]] = None, threshold: float = 0.8) -> List[Hit]:
    """근사 중복(문자 3-gram Jaccard ≥ threshold) 결과 중 점수가 높은 것만 남긴다."""
    text_of = text_of or (lambda h: str(h.payload.get("text", h.doc_id)))
    kept: List[Hit] = []
    sigs: List[Set[str]] = []
    for h in sorted(hits, key=lambda x: -x.score):
        s = shingles(text_of(h))
        if any(jaccard(s, k) >= threshold for k in sigs):
            continue
        kept.append(h)
        sigs.append(s)
    return kept


# --------------------------------------------------------------------------- 컨텍스트 윈도우
@dataclass
class ContextItem:
    kind: str            # observation | candidate | similar_case | graph | guide ...
    text: str
    priority: int = 5    # 작을수록 먼저 적재
    ref: str = ""
    tokens: int = 0
    truncated: bool = False

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = estimate_tokens(self.text)


@dataclass
class ContextWindow:
    budget: int
    items: List[ContextItem] = field(default_factory=list)
    used: int = 0
    dropped: List[str] = field(default_factory=list)

    def render(self, sep: str = "\n\n") -> str:
        return sep.join(f"[{it.kind}{' ' + it.ref if it.ref else ''}]\n{it.text}" for it in self.items)


def _truncate(text: str, max_tokens: int) -> str:
    """토큰 추정치가 예산을 넘지 않도록 앞부분만 남긴다 (줄 단위)."""
    out, used = [], 0
    for line in text.split("\n"):
        t = estimate_tokens(line) + 1
        if used + t > max_tokens:
            break
        out.append(line)
        used += t
    return "\n".join(out) + ("\n…" if len(out) < len(text.split("\n")) else "")


def pack_context(items: Iterable[ContextItem], budget: int, reserve: int = 256, trim: bool = True,
                 min_item_tokens: int = 40) -> ContextWindow:
    """우선순위 순으로 토큰 예산 안에 적재한다. 넘치는 항목은 머리 부분만 남기거나(trim) 버린다."""
    win = ContextWindow(budget)
    avail = budget - reserve
    for it in sorted(items, key=lambda x: (x.priority, -x.tokens)):
        if win.used + it.tokens <= avail:
            win.items.append(it)
            win.used += it.tokens
            continue
        room = avail - win.used
        if trim and room >= min_item_tokens:
            cut = ContextItem(it.kind, _truncate(it.text, room), it.priority, it.ref, truncated=True)
            win.items.append(cut)
            win.used += cut.tokens
        else:
            win.dropped.append(it.ref or it.kind)
    return win


def hits_to_items(hits: Sequence[Hit], kind: str = "similar_case", priority: int = 4,
                  text_of: Optional[Callable[[Hit], str]] = None) -> List[ContextItem]:
    text_of = text_of or (lambda h: str(h.payload.get("text", h.doc_id)))
    return [ContextItem(kind, text_of(h), priority + i, f"{h.source}:{h.doc_id}" if h.source else h.doc_id) for i, h in enumerate(hits)]
