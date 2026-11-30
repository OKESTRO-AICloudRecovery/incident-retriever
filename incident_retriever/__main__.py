"""명령행 도구.

  python -m incident_retriever build cases.jsonl -o index.json        사례 모음 색인 (기존 색인에 추가: --index)
  python -m incident_retriever query index.json query.json [-k 5]     질의 레코드(JSON 한 건)로 유사 사례 검색
  python -m incident_retriever eval cases.jsonl --label fault [-k 5]  레이블 기반 leave-one-out 검색 품질 평가
"""
from __future__ import annotations

import argparse
import json
import sys

from .corpus import build_index, embed_record, read_jsonl
from .evaluate import leave_one_out
from .hybrid_search import HybridIndex


def cmd_build(args) -> int:
    idx = HybridIndex.load(args.index) if args.index else HybridIndex()
    before = len(idx)
    build_index(read_jsonl(args.corpus), idx)
    idx.save(args.output)
    print(f"색인 {len(idx)}건 (추가·갱신 {len(idx) - before if len(idx) >= before else 0}건) → {args.output}")
    return 0


def cmd_query(args) -> int:
    idx = HybridIndex.load(args.index)
    with open(args.query, encoding="utf-8") as f:
        rec = json.load(f)
    rec.setdefault("id", "query")
    _, q, _ = embed_record(rec)
    hits = idx.search(q, k=max(args.k * 4, 20), fusion=args.fusion)
    if not args.no_rerank:
        hits = idx.rerank(hits, q)
    out = [{"rank": i, "id": h.doc_id, "score": h.rerank if not args.no_rerank else h.score,
            **{k: h.payload[k] for k in ("text", "fault", "root_cause") if k in h.payload}}
           for i, h in enumerate(hits[: args.k], 1)]
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_eval(args) -> int:
    records = list(read_jsonl(args.corpus))
    idx = build_index(records)
    # 질의는 레이블 필드를 뺀 레코드로 만든다 (fault 처럼 임베딩에도 쓰이는 레이블이 질의에 새지 않도록)
    queries = {str(r["id"]): embed_record(r, drop=[args.label])[1] for r in records}
    rows = []
    for fusion in ("rrf", "linear"):
        for rerank in (False, True):
            r = leave_one_out(idx, args.label, k=args.k, rerank=rerank, fusion=fusion, queries=queries)
            rows.append({"fusion": fusion, "rerank": rerank, "queries": r.n_queries, **r.metrics})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    keys = [k for k in rows[0] if k not in ("fusion", "rerank", "queries")]
    print(f"leave-one-out 평가 (레이블: {args.label}, 사례 {len(idx)}건, 질의 {rows[0]['queries']}건)")
    print("  " + " | ".join(["fusion", "rerank"] + keys))
    for r in rows:
        print("  " + " | ".join([r["fusion"], "on" if r["rerank"] else "off"] + [f"{r[k]:.3f}" for k in keys]))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="incident_retriever", description="유사 인시던트 하이브리드 검색")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build", help="JSONL 사례 모음 색인")
    s.add_argument("corpus")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--index", help="이어서 추가할 기존 색인")
    s.set_defaults(func=cmd_build)
    s = sub.add_parser("query", help="질의 레코드로 유사 사례 검색")
    s.add_argument("index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--fusion", choices=["rrf", "linear"], default="rrf")
    s.add_argument("--no-rerank", action="store_true")
    s.set_defaults(func=cmd_query)
    s = sub.add_parser("eval", help="레이블 기반 leave-one-out 평가")
    s.add_argument("corpus")
    s.add_argument("--label", required=True, help="payload 의 레이블 필드 (예: fault, root_cause, category)")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_eval)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
