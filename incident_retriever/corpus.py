"""인시던트 사례 모음(JSONL) → 하이브리드 임베딩 → 색인.

레코드 한 줄 (모든 필드 선택, id 만 필수):

    {"id": "INC-101",
     "services": {"payment": {"cpu": 25.0, "trace_self": 12.0}},   # 서비스 → 특징 종류 → 이상 점수(z)
     "log_templates": ["payment cpu throttled"],
     "fault": "cpu",
     "text": "payment CPU 과부하로 결제 지연",                         # 제목·요약 등 자유 텍스트
     "terms": ["dc:main"],                                          # 추가 검색 항
     ...그 밖의 필드는 payload 로 저장 (예: root_cause, actions)}

이상 점수가 없는 티켓형 사례도 text 만으로 색인할 수 있다 (텍스트 항은 `txt:` 접두어).
"""
from __future__ import annotations

import json
import re
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from .hybrid_embed import HybridEmbedding, embed_incident
from .hybrid_search import HybridIndex

EMBED_FIELDS = ("id", "services", "log_templates", "fault", "text", "terms")
_TOKEN = re.compile(r"[0-9A-Za-z가-힣][0-9A-Za-z가-힣_.\-/]*")


def text_terms(text: str, min_len: int = 2) -> List[str]:
    """자유 텍스트 → `txt:` 항 목록 (소문자, 중복 제거, 순서 유지)."""
    seen, out = set(), []
    for tok in _TOKEN.findall(str(text or "").lower()):
        tok = tok.strip(".-/")
        if len(tok) >= min_len and tok not in seen:
            seen.add(tok)
            out.append("txt:" + tok)
    return out


def embed_record(rec: Mapping[str, object], drop: Iterable[str] = ()) -> Tuple[str, HybridEmbedding, Dict[str, object]]:
    """레코드 → (id, 임베딩, payload). drop 에 든 필드는 임베딩에 쓰지 않는다 (평가용 질의에서 레이블 제외)."""
    if drop:
        rec = {k: v for k, v in rec.items() if k not in set(drop) or k == "id"}
    if "id" not in rec:
        raise ValueError(f"id 가 없는 레코드: {dict(rec)!r}"[:200])
    services = {str(s): {str(k): float(z) for k, z in (kinds or {}).items()}
                for s, kinds in dict(rec.get("services") or {}).items()}
    extra = list(rec.get("terms") or []) + text_terms(str(rec.get("text") or ""))
    emb = embed_incident(services, rec.get("log_templates") or (), rec.get("fault") or None,
                         extra_terms=extra, meta={"id": str(rec["id"])})
    payload = {k: v for k, v in rec.items() if k not in ("services", "log_templates", "terms")}
    return str(rec["id"]), emb, payload


def read_jsonl(path: str) -> Iterator[Dict[str, object]]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: JSON 형식 오류 ({e})") from e


def build_index(records: Iterable[Mapping[str, object]], index: Optional[HybridIndex] = None) -> HybridIndex:
    """레코드를 색인에 넣는다 (같은 id 는 새 내용으로 교체)."""
    idx = index if index is not None else HybridIndex()   # 빈 색인은 len()==0 이라 'or' 로 고르면 안 된다
    for rec in records:
        doc_id, emb, payload = embed_record(rec)
        idx.add(doc_id, emb, payload)
    return idx
