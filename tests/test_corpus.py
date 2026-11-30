import json
import os

import pytest

from incident_retriever.__main__ import main
from incident_retriever.corpus import build_index, embed_record, read_jsonl, text_terms

RECORDS = [
    {"id": "T1", "text": "결제 서비스 CPU 과부하로 응답 지연", "fault": "cpu", "services": {"payment": {"cpu": 22.0}}, "root_cause": "payment"},
    {"id": "T2", "text": "결제 서비스 CPU 사용률 급증", "fault": "cpu", "services": {"payment": {"cpu": 18.0, "trace_self": 7.0}}, "root_cause": "payment"},
    {"id": "T3", "text": "Redis 커넥션 고갈로 로그인 실패", "fault": "socket", "services": {"redis": {"socket": 15.0}}, "root_cause": "redis"},
    {"id": "T4", "text": "Redis 연결 수 한계 초과", "fault": "socket", "root_cause": "redis"},
    {"id": "T5", "text": "Ceph OSD down 으로 볼륨 생성 실패", "fault": "disk"},
]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_text_terms():
    assert text_terms("Ceph OSD down, Ceph!") == ["txt:ceph", "txt:osd", "txt:down"]
    assert text_terms("a b") == []


def test_embed_record_and_payload():
    doc_id, emb, payload = embed_record(RECORDS[0])
    assert doc_id == "T1" and "txt:결제" in emb.sparse and "fault:cpu" in emb.sparse
    assert payload["root_cause"] == "payment" and "services" not in payload
    with pytest.raises(ValueError):
        embed_record({"text": "no id"})


def test_text_only_records_are_searchable(tmp_path):
    p = os.path.join(tmp_path, "c.jsonl")
    write_jsonl(p, RECORDS)
    idx = build_index(read_jsonl(p))
    _, q, _ = embed_record({"id": "q", "text": "Redis 커넥션 한계", "fault": "socket"})
    hits = idx.search(q, k=2)
    assert {h.doc_id for h in hits} == {"T3", "T4"}


def test_cli_build_query_eval(tmp_path, capsys):
    corpus, index, query = (os.path.join(tmp_path, n) for n in ("c.jsonl", "i.json", "q.json"))
    write_jsonl(corpus, RECORDS)
    with open(query, "w", encoding="utf-8") as f:
        json.dump({"text": "결제 CPU 과부하", "services": {"payment": {"cpu": 20.0}}}, f, ensure_ascii=False)
    assert main(["build", corpus, "-o", index]) == 0
    assert main(["query", index, query, "-k", "2"]) == 0
    out = capsys.readouterr().out
    res = json.loads(out[out.index("["):])
    assert [r["id"] for r in res] == ["T1", "T2"] or [r["id"] for r in res] == ["T2", "T1"]
    assert main(["eval", corpus, "--label", "fault", "-k", "1", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 4 and all(r["queries"] == 4 for r in rows)


def test_build_index_fills_given_empty_index():
    from incident_retriever import HybridIndex
    idx = HybridIndex()
    out = build_index(RECORDS[:2], idx)
    assert out is idx and len(idx) == 2


def test_eval_query_excludes_label_field():
    # fault 는 임베딩에도 쓰이는 필드라, 질의에서 빼지 않으면 같은 fault 사례가 정답으로 쉽게 잡힌다
    from incident_retriever.evaluate import leave_one_out
    recs = [{"id": f"d{i}", "fault": "cpu" if i % 2 else "mem", "text": f"incident {i}"} for i in range(6)]
    idx = build_index(recs)
    leaky = leave_one_out(idx, "fault", k=1)
    queries = {r["id"]: embed_record(r, drop=["fault"])[1] for r in recs}
    fair = leave_one_out(idx, "fault", k=1, queries=queries)
    assert leaky.metrics["hit@1"] == 1.0          # 레이블이 질의에 새면 항상 맞힌다
    assert fair.metrics["hit@1"] < leaky.metrics["hit@1"]
    _, emb, _ = embed_record(recs[0], drop=["fault"])
    assert not any(t.startswith("fault:") for t in emb.sparse)
