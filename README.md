# incident-retriever

메트릭·로그·트레이스 이상 프로파일로 **과거 유사 인시던트를 찾는 하이브리드 리트리버**입니다. 찾은 사례는 토큰 예산에 맞춰 LLM 프롬프트 컨텍스트로 묶어 줍니다.

[![CI](https://github.com/OKESTRO-AICloudRecovery/incident-retriever/actions/workflows/ci.yml/badge.svg)](https://github.com/OKESTRO-AICloudRecovery/incident-retriever/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

장애 대응 RAG에서 "비슷한 장애가 전에 있었나"를 텍스트 검색만으로 찾으면, 같은 원인이라도 로그 문구가 다르면 놓칩니다.
이 패키지는 인시던트를 **희소 벡터**(서비스·특징 종류·로그 템플릿·장애 유형 필드 항)와 **밀집 벡터**(특징 종류별 이상 프로파일 + 항 해시 투영)로 함께 표현하고, 두 검색 결과를 융합한 뒤 재순위화합니다.
외부 임베딩 모델 없이 결정적으로 계산되므로 사례가 추가될 때 재학습 없이 증분 색인됩니다. 외부 의존 패키지가 없습니다.

## 기능

| 모듈 | 기능 |
|---|---|
| `hybrid_embed` | 서비스별 이상 점수·로그 템플릿·장애 유형 → `HybridEmbedding`(희소 항 가중치 + 정규화 밀집 벡터). 근본원인 분석 결과(`ranking`, `evidence`)에서 바로 생성 |
| `hybrid_search` | BM25(k1·b 조정) + 코사인 유사도, 역순위 융합(RRF) 또는 정규화 선형 결합, 서비스·신호 겹침(Jaccard)과 최신성 재순위화, 문서 단위 추가·삭제, JSON 저장·복원 |
| `evaluate` | 검색 품질 지표 recall@k · hit@k · MRR · nDCG@k, 레이블(장애 유형·원인 분류)이 있는 사례 모음에서 각 사례를 질의로 삼는 leave-one-out 평가로 융합 방식·재순위화 설정 비교 |
| `orchestrator` | 메트릭·로그·트레이스·티켓 등 유형별 Expert 리트리버 결과의 가중 역순위 융합, 상위 점수 대비 관련성 필터, 문자 3-gram Jaccard 근사 중복 제거, 우선순위·토큰 예산 기반 컨텍스트 적재(넘치면 머리 부분만 남기고 절단·제외 기록) |

## 설치

```bash
pip install git+https://github.com/OKESTRO-AICloudRecovery/incident-retriever.git
```

## 사용 예

```python
from incident_retriever import (ContextItem, ExpertRetriever, HybridIndex, RetrievalOrchestrator, deduplicate,
                                embed_incident, hits_to_items, pack_context)

idx = HybridIndex()
idx.add("INC-101", embed_incident({"payment": {"cpu": 25, "trace_self": 12}}, ["payment cpu throttled"], "cpu"),
        {"text": "payment CPU 과부하 → 레플리카 2배 확장으로 해소", "root_cause": "payment"})
idx.add("INC-102", embed_incident({"redis": {"socket": 18, "error": 9}}, ["redis connection refused"], "socket"),
        {"text": "redis 커넥션 고갈 → 풀 크기 조정", "root_cause": "redis"})

query = embed_incident({"payment": {"cpu": 22, "trace_self": 9}}, ["payment cpu throttled"])
hits = idx.rerank(idx.search(query, k=5), query)
print([(h.doc_id, round(h.rerank, 3)) for h in hits])

# 데이터 유형별 리트리버를 가중 융합하고 프롬프트 컨텍스트로 묶기
orch = RetrievalOrchestrator([ExpertRetriever("metric", idx, 1.0), ExpertRetriever("log", idx, 0.5)])
merged = deduplicate(orch.retrieve({"metric": query, "log": query}, k=5))   # 같은 사례는 한 번만
window = pack_context(hits_to_items(merged) + [ContextItem("observation", "payment cpu 95% (z=22)", priority=1)],
                      budget=800)
print(window.render())
```

### 사례 모음 색인과 명령행 도구

과거 인시던트를 JSONL 한 줄씩 모아 두면 한 번에 색인하고, 질의하고, 검색 품질을 평가할 수 있습니다.
이상 점수가 없는 티켓형 사례도 제목·요약 텍스트(`text`)만으로 색인됩니다.

```json
{"id": "INC-101", "text": "payment CPU 과부하로 결제 지연", "fault": "cpu",
 "services": {"payment": {"cpu": 25.0, "trace_self": 12.0}}, "log_templates": ["payment cpu throttled"],
 "root_cause": "payment", "actions": ["레플리카 확장"]}
```

```bash
python -m incident_retriever build cases.jsonl -o index.json          # 색인 (기존 색인에 추가: --index index.json)
python -m incident_retriever query index.json query.json -k 5         # 질의 레코드 한 건으로 유사 사례 검색
python -m incident_retriever eval cases.jsonl --label fault -k 5      # 레이블 기반 leave-one-out 평가
```

예: 공개 데이터셋 [cloud-incident-taxonomy](https://github.com/OKESTRO-AICloudRecovery/cloud-incident-taxonomy)의
실제 장애 231건을 **접수 제목만으로** 색인해, 같은 원인 분류의 다른 사건을 상위 5건 안에서 찾는 비율(hit@5)을 재면 다음과 같습니다.

| 레이블 | 분류 수 | hit@5 | MRR | 무작위 hit@5 |
|---|---:|---:|---:|---:|
| domain | 14 | 0.606 | 0.418 | 0.352 |
| subcategory | 73 | 0.312 | 0.232 | 0.084 |

제목 텍스트만 쓴 값이며, 메트릭·로그·트레이스 이상 점수를 함께 넣으면 서비스·신호 겹침 재순위화가 더해집니다.

`eval`은 질의를 만들 때 평가 레이블 필드를 뺍니다. `fault`처럼 임베딩에도 쓰이는 필드를 레이블로 평가할 때 정답이 질의에 새지 않게 하려는 것입니다.

[MSO-RCA](https://github.com/OKESTRO-AICloudRecovery/MSO-RCA)의 분석 결과는 `incident_from_rca(result, log_templates, fault)`로 바로 질의 임베딩이 됩니다.

## 테스트

```bash
pip install -e ".[dev]"
pytest -q
```

## 관련 저장소

- [MSO-RCA](https://github.com/OKESTRO-AICloudRecovery/MSO-RCA) — 메트릭·로그·트레이스 융합 근본원인 분석
- [trace-knowledge-graph](https://github.com/OKESTRO-AICloudRecovery/trace-knowledge-graph) — 트레이스 기반 서비스 의존 지식 그래프
- [rca-reasoning](https://github.com/OKESTRO-AICloudRecovery/rca-reasoning) — 검색한 사례를 넣는 근본원인 추론 프롬프트
- [universal-rag](https://github.com/OKESTRO-AICloudRecovery/universal-rag) — 1차년도 Multimodal RAG

## 라이선스

[Apache License 2.0](LICENSE)

## 사사

이 소프트웨어는 2025년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구의 결과물입니다.
(RS-2025-25441560, 클라우드 장애극복을 위한 AI 어시스턴트 기반 운영·관리 자동화 기술개발)

---

**English.** Hybrid sparse–dense retrieval of similar past incidents from multi-source observability signals. Incidents are embedded deterministically (field-prefixed sparse terms + per-feature anomaly profile with hashed projection), searched with BM25 and cosine similarity fused by RRF, reranked by service/signal overlap and recency, and packed into token-budgeted LLM context with relevance filtering and near-duplicate removal. Pure Python, incremental indexing, no embedding model required.
