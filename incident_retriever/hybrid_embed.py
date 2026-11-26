"""이종 관측 데이터 하이브리드 임베딩 생성 모듈.

메트릭·로그·트레이스에서 얻은 서비스별 이상 점수, 로그 템플릿, 서비스·장애 유형 정보를 하나의 인시던트
표현으로 합친다. 표현은 두 부분이다.
  - 희소 벡터: 필드 접두어가 붙은 항(svc:, kind:, log:, fault:)과 서브리니어 가중치 (키워드 검색용)
  - 밀집 벡터: 특징 종류별 이상 프로파일(고정 슬롯) + 항 집합의 해시 투영 (의미 유사도용)
외부 임베딩 모델 없이 결정적으로 계산되므로 사례가 추가될 때 재학습 없이 증분 색인이 가능하다.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

KIND_SLOTS: Sequence[str] = (
    "cpu", "mem", "diskio", "socket", "workload", "latency-50", "latency-90", "error",
    "log_error", "log_new_template", "trace_self", "trace_error", "trace_edge", "trace_edge_error", "edge_consensus",
)
_SLOT = {k: i for i, k in enumerate(KIND_SLOTS)}
Z_CAP = 50.0  # 이상 점수 상한 (ln(1+z) 정규화용)


@dataclass
class HybridEmbedding:
    sparse: Dict[str, float]
    dense: List[float]
    meta: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {"sparse": self.sparse, "dense": self.dense, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "HybridEmbedding":
        return cls(dict(d["sparse"]), list(d["dense"]), dict(d.get("meta", {})))


def _hash_slot(term: str, dim: int, seed: int) -> tuple:
    h = hashlib.blake2b(f"{seed}:{term}".encode("utf-8"), digest_size=8).digest()
    v = int.from_bytes(h, "little")
    return v % dim, 1.0 if (v >> 60) & 1 else -1.0


def _norm(v: List[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else v


def sparse_terms(services: Iterable[str], kinds_by_service: Mapping[str, Mapping[str, float]],
                 log_templates: Iterable[str] = (), fault: Optional[str] = None,
                 extra_terms: Iterable[str] = (), z_threshold: float = 3.0) -> Dict[str, float]:
    """필드 접두어 항 → 가중치. 이상 점수가 임계 이상인 (서비스, 종류)만 항으로 올린다."""
    terms: Dict[str, float] = {}

    def add(t: str, w: float = 1.0) -> None:
        terms[t] = terms.get(t, 0.0) + w

    for s in services:
        add(f"svc:{s}", 0.5)
    for s, kinds in kinds_by_service.items():
        for k, z in kinds.items():
            if z >= z_threshold:
                w = 1.0 + math.log1p(min(z, Z_CAP))
                add(f"kind:{k}", w)
                add(f"svc_kind:{s}|{k}", w)
    for t in log_templates:
        add("log:" + " ".join(str(t).lower().split()[:8]), 1.0)
    if fault:
        add(f"fault:{fault}", 2.0)
    for t in extra_terms:
        add(str(t), 1.0)
    return {t: 1.0 + math.log(w) if w > 1 else w for t, w in terms.items()}


def dense_vector(kinds_by_service: Mapping[str, Mapping[str, float]], terms: Mapping[str, float],
                 dim: int = 128, seed: int = 17) -> List[float]:
    """[종류별 최대 이상 프로파일 (len(KIND_SLOTS))] + [항 해시 투영 (dim)] 을 이어 붙여 L2 정규화."""
    profile = [0.0] * len(KIND_SLOTS)
    for kinds in kinds_by_service.values():
        for k, z in kinds.items():
            if k in _SLOT:
                profile[_SLOT[k]] = max(profile[_SLOT[k]], math.log1p(max(min(z, Z_CAP), 0.0)))
    proj = [0.0] * dim
    for t, w in terms.items():
        i, sgn = _hash_slot(t, dim, seed)
        proj[i] += sgn * w
    return _norm(_norm(profile) + _norm(proj))


def embed_incident(kinds_by_service: Mapping[str, Mapping[str, float]], log_templates: Iterable[str] = (),
                   fault: Optional[str] = None, services: Optional[Iterable[str]] = None,
                   extra_terms: Iterable[str] = (), dim: int = 128, seed: int = 17,
                   meta: Optional[Dict[str, object]] = None) -> HybridEmbedding:
    """인시던트(또는 질의) 하나의 하이브리드 임베딩."""
    services = list(services) if services is not None else list(kinds_by_service)
    sp = sparse_terms(services, kinds_by_service, log_templates, fault, extra_terms)
    de = dense_vector(kinds_by_service, sp, dim, seed)
    top = sorted(((s, k, z) for s, ks in kinds_by_service.items() for k, z in ks.items()), key=lambda x: -x[2])[:5]
    m = {"services": sorted(services), "top_signals": [f"{s}|{k}|{z:.1f}" for s, k, z in top]}
    if fault:
        m["fault"] = fault
    if meta:
        m.update(meta)
    return HybridEmbedding(sp, de, m)


def incident_from_rca(result, log_templates: Iterable[str] = (), fault: Optional[str] = None,
                      top_services: int = 5, **kw) -> HybridEmbedding:
    """근본원인 추론 결과(RCAResult: ranking, evidence)에서 임베딩을 만든다."""
    kinds: Dict[str, Dict[str, float]] = {}
    for svc, _ in result.ranking[:top_services]:
        kinds[svc] = {}
        for e in result.evidence.get(svc, []):
            kinds[svc][e.kind] = max(kinds[svc].get(e.kind, 0.0), float(e.z))
    meta = {"ranking": [s for s, _ in result.ranking[:top_services]]}
    return embed_incident(kinds, log_templates, fault, services=[s for s, _ in result.ranking], meta=meta, **kw)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(x * x for x in a[:n]))
    nb = math.sqrt(sum(x * x for x in b[:n]))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0
