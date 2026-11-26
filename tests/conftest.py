"""테스트용 합성 인시던트 사례 5건."""
from __future__ import annotations

import random

import pytest

from incident_retriever import HybridIndex, embed_incident

CASES = [("c1", "payment", "cpu", {"cpu": 25, "trace_self": 12}), ("c2", "payment", "mem", {"mem": 30, "log_new_template": 8}),
         ("c3", "redis", "socket", {"socket": 18, "error": 9}), ("c4", "catalog", "cpu", {"cpu": 20, "latency-90": 6}),
         ("c5", "shipping", "delay", {"trace_edge": 22, "edge_consensus": 11})]


def incident(seed, root, fault, kinds):
    """원인 서비스의 이상 특징 + 증상이 전파된 호출자 2곳."""
    rng = random.Random(seed)
    svcs = {root: dict(kinds)}
    for s in ("frontend", "checkout"):
        svcs[s] = {"latency-90": rng.uniform(3, 10), "trace_edge": rng.uniform(2, 8)}
    logs = [f"{root} connection timeout", "GC pause <*> ms"] if fault == "mem" else [f"{root} cpu throttled"]
    return embed_incident(svcs, logs, fault, meta={"root_cause": root})


@pytest.fixture
def index():
    idx = HybridIndex()
    for i, (cid, root, fault, kinds) in enumerate(CASES):
        idx.add(cid, incident(i, root, fault, kinds), {"text": f"{root} {fault} incident", "root_cause": root, "fault": fault})
    return idx


@pytest.fixture
def query():
    return incident(99, "payment", None, {"cpu": 22, "trace_self": 9})
