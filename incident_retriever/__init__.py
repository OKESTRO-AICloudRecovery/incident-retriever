"""incident_retriever: 이종 관측 데이터 기반 유사 인시던트 검색.

  hybrid_embed   메트릭·로그·트레이스 이상 프로파일 → 희소(필드 항)·밀집(고정 슬롯+해시 투영) 하이브리드 임베딩
  hybrid_search  BM25 + 코사인 결합 검색(RRF/선형), 서비스·신호 겹침·최신성 재순위화, 증분 색인·JSON 저장
  orchestrator   데이터 유형별 Expert 리트리버 가중 융합, 관련성 필터·근사 중복 제거, 토큰 예산 컨텍스트 적재
  evaluate       검색 품질 지표(recall@k, hit@k, MRR, nDCG@k)와 레이블 기반 leave-one-out 평가
  corpus         JSONL 사례 모음 → 임베딩 → 색인 (이상 점수 없는 티켓형 사례는 텍스트로 색인)
명령행: python -m incident_retriever build | query | eval
"""
from .hybrid_embed import KIND_SLOTS, HybridEmbedding, cosine, embed_incident, incident_from_rca
from .hybrid_search import Hit, HybridIndex
from .orchestrator import (ContextItem, ContextWindow, ExpertRetriever, RetrievalOrchestrator, deduplicate,
                           filter_relevance, hits_to_items, pack_context)
from .corpus import build_index, embed_record, read_jsonl, text_terms
from .evaluate import EvalReport, evaluate_runs, hit_at_k, leave_one_out, ndcg_at_k, recall_at_k, reciprocal_rank

__version__ = "2.0.0"
