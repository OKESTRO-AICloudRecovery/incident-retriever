from incident_retriever import (ContextItem, ExpertRetriever, RetrievalOrchestrator, deduplicate, filter_relevance,
                                hits_to_items, pack_context)


def test_weighted_fusion_of_expert_retrievers(index, query):
    orch = RetrievalOrchestrator([ExpertRetriever("metric", index, 1.0), ExpertRetriever("log", index, 0.5)])
    merged = orch.retrieve({"metric": query, "log": query}, k=5)
    assert merged and merged[0].doc_id == "c1", [(h.source, h.doc_id, h.score) for h in merged]
    assert len(filter_relevance(merged, min_ratio=0.5)) <= len(merged)
    assert len(deduplicate(merged + [merged[0]], threshold=0.8)) == len({h.doc_id for h in merged})


def test_context_window_respects_budget(index, query):
    merged = RetrievalOrchestrator([ExpertRetriever("metric", index, 1.0)]).retrieve({"metric": query}, k=5)
    items = hits_to_items(merged) + [ContextItem("observation", "payment cpu 95%\n" * 40, priority=1),
                                     ContextItem("guide", "x " * 3000, priority=9)]
    win = pack_context(items, budget=400, reserve=50)
    assert win.used <= 350 and (win.dropped or any(i.truncated for i in win.items)), (win.used, win.dropped)
    assert "[observation]" in win.render()
