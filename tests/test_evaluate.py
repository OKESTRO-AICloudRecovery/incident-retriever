import math

from incident_retriever.evaluate import evaluate_runs, hit_at_k, leave_one_out, ndcg_at_k, recall_at_k, reciprocal_rank


def test_rank_metrics():
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d", "z"}
    assert recall_at_k(ranked, rel, 2) == 1 / 3
    assert hit_at_k(ranked, rel, 1) == 0.0 and hit_at_k(ranked, rel, 2) == 1.0
    assert reciprocal_rank(ranked, rel) == 0.5
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(ranked, rel, 4), (1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert ndcg_at_k(["b", "d", "z"], rel, 3) == 1.0


def test_evaluate_runs_skips_queries_without_answers():
    r = evaluate_runs([("q1", ["a", "b"], {"a"}), ("q2", ["a"], set())], k=1)
    assert r.n_queries == 1 and r.metrics["mrr"] == 1.0 and r.metrics["hit@1"] == 1.0


def test_leave_one_out_on_index(index):
    r = leave_one_out(index, "fault", k=3)
    # c1·c4 는 둘 다 cpu 장애라 서로를 찾아야 한다. 나머지 레이블은 짝이 없어 건너뛴다.
    assert r.n_queries == 2 and r.metrics["hit@3"] == 1.0
    r2 = leave_one_out(index, lambda p: p.get("root_cause"), k=3, rerank=True)
    assert r2.n_queries == 2   # payment 원인 사례 2건 (c1, c2)
