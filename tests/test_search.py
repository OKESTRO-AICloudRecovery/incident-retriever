import os

from incident_retriever import HybridIndex


def test_search_finds_same_service_and_fault(index, query):
    hits = index.search(query, k=3)
    assert hits[0].doc_id in ("c1", "c4"), [(h.doc_id, h.score) for h in hits]


def test_linear_fusion(index, query):
    hits = index.search(query, k=3, fusion="linear", alpha=0.5)
    assert len(hits) == 3 and hits[0].score >= hits[-1].score


def test_rerank_prefers_overlapping_case(index, query):
    hits = index.rerank(index.search(query, k=3), query)
    assert hits[0].doc_id == "c1", [(h.doc_id, h.rerank) for h in hits]


def test_incremental_remove_and_persist(index, tmp_path):
    assert index.remove("c5") and len(index) == 4 and not index.remove("zz")
    p = os.path.join(tmp_path, "i.json")
    index.save(p)
    assert len(HybridIndex.load(p)) == 4
