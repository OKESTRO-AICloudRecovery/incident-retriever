from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from incident_retriever import KIND_SLOTS, cosine, embed_incident, incident_from_rca


def test_embedding_is_deterministic_and_normalized():
    a = embed_incident({"payment": {"cpu": 20.0}}, ["payment cpu throttled"], "cpu")
    b = embed_incident({"payment": {"cpu": 20.0}}, ["payment cpu throttled"], "cpu")
    assert a.sparse == b.sparse and a.dense == b.dense
    assert abs(cosine(a.dense, a.dense) - 1.0) < 1e-9
    assert any(t.startswith("svc:") for t in a.sparse) and any(t.startswith("fault:") for t in a.sparse)
    assert len(a.dense) >= len(KIND_SLOTS)


def test_similar_profiles_are_closer():
    cpu1 = embed_incident({"payment": {"cpu": 20.0, "trace_self": 8.0}})
    cpu2 = embed_incident({"payment": {"cpu": 18.0, "trace_self": 9.0}})
    mem = embed_incident({"redis": {"mem": 25.0, "log_new_template": 6.0}})
    assert cosine(cpu1.dense, cpu2.dense) > cosine(cpu1.dense, mem.dense)


@dataclass
class _Ev:
    kind: str
    z: float


@dataclass
class _Result:
    ranking: List[Tuple[str, float]]
    evidence: Dict[str, List[_Ev]] = field(default_factory=dict)


def test_incident_from_rca_result():
    res = _Result([("payment", 4.0), ("checkout", 1.0)], {"payment": [_Ev("cpu", 20.0), _Ev("cpu", 5.0)], "checkout": [_Ev("latency-90", 4.0)]})
    emb = incident_from_rca(res, ["payment cpu throttled"], "cpu")
    assert emb.meta["ranking"] == ["payment", "checkout"]
    assert "svc:payment" in emb.sparse
